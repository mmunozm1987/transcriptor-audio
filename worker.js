// Procesamiento 100 % en el navegador: Whisper (palabras con tiempo) + pyannote-segmentation (interlocutores).
// El audio llega desde la página, se procesa en memoria y no se envía a ningún servidor.
import { pipeline, AutoProcessor, AutoModelForAudioFrameClassification, env }
  from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1';

env.allowLocalModels = false;

const SR = 16000;
const MODELS = {
  tiny: 'onnx-community/whisper-tiny_timestamped',
  base: 'onnx-community/whisper-base_timestamped',
  small: 'onnx-community/whisper-small_timestamped',
  turbo: 'onnx-community/whisper-large-v3-turbo_timestamped',
};
const LANG = { es: 'spanish', en: 'english', pt: 'portuguese', fr: 'french', de: 'german', it: 'italian' };
const SEG_MODEL = 'onnx-community/pyannote-segmentation-3.0';

const post = (m) => self.postMessage(m);

// ---------- descarga de modelos (solo la primera vez; luego quedan en la caché del navegador) ----------
const files = {};
function onDownload(p) {
  if (p.status === 'progress' && p.total) {
    files[p.file] = { loaded: p.loaded, total: p.total };
    let L = 0, T = 0;
    for (const f of Object.values(files)) { L += f.loaded; T += f.total; }
    post({ type: 'download', loaded: L, total: T });
  }
}

function pickRuntime(key, caps) {
  if (caps.webgpu) {
    if (key === 'turbo') return { device: 'webgpu', dtype: { encoder_model: 'q4f16', decoder_model_merged: 'q4f16' } };
    // Modelos pequeños: fp16 en el codificador + q4f16 en el decodificador producía texto basura (">> >>"); fp32 + q4 es la combinación fiable.
    return { device: 'webgpu', dtype: { encoder_model: 'fp32', decoder_model_merged: 'q4' } };
  }
  return { device: 'wasm', dtype: 'q8' };
}

const isNetErr = (e) => /network|fetch|failed to load|timeout|abort/i.test(String(e && e.message));

// Las descargas pueden cortarse (red inestable): se reintenta; lo ya bajado queda en la caché del navegador.
async function withRetry(fn, what) {
  for (let i = 1; ; i++) {
    try { return await fn(); }
    catch (e) {
      if (!isNetErr(e)) throw e;
      if (i >= 4) throw new Error(`No se pudo descargar ${what}: la conexión se interrumpió varias veces. Revisa tu internet y vuelve a intentar (lo ya descargado no se pierde).`);
      post({ type: 'status', msg: `Conexión interrumpida al descargar ${what}. Reintentando (${i}/3)…` });
      await new Promise((r) => setTimeout(r, 1500 * i));
    }
  }
}

let asrCache = { key: null, asr: null, device: null };
async function loadAsr(key, caps) {
  if (asrCache.key === key && asrCache.asr) return asrCache;
  asrCache = { key: null, asr: null, device: null };
  const id = MODELS[key];
  let rt = pickRuntime(key, caps);
  const load = (r) => withRetry(() => pipeline('automatic-speech-recognition', id, { ...r, progress_callback: onDownload }), 'el modelo de transcripción');
  try {
    asrCache = { key, device: rt.device, asr: await load(rt) };
  } catch (e) {
    if (rt.device === 'webgpu' && key !== 'turbo' && !isNetErr(e) && !/No se pudo descargar/.test(e.message)) {
      post({ type: 'status', msg: 'WebGPU no pudo iniciarse; se usa el procesador (más lento)…' });
      rt = { device: 'wasm', dtype: 'q8' };
      asrCache = { key, device: 'wasm', asr: await load(rt) };
    } else {
      throw e;
    }
  }
  return asrCache;
}

// ---------- transcripción por bloques (permite mostrar progreso y evita saturar la memoria) ----------
const BLOCK = 90, LEAD = 2, TAIL = 4;

async function transcribe(asr, audio, lang, dur) {
  const words = [];
  for (let s = 0; s < dur; s += BLOCK) {
    const e = Math.min(s + BLOCK, dur);
    const a = Math.max(0, s - LEAD), b = Math.min(dur, e + TAIL);
    const seg = audio.subarray(Math.floor(a * SR), Math.min(audio.length, Math.floor(b * SR)));
    post({ type: 'progress', stage: 'asr', frac: s / dur, msg: `Transcribiendo… ${fmt(s)} de ${fmt(dur)}` });
    if (seg.length < 0.3 * SR) continue;
    let sum = 0; for (let i = 0; i < seg.length; i += 16) sum += seg[i] * seg[i];
    if (Math.sqrt(sum / (seg.length / 16)) < 0.0015) continue; // bloque en silencio: evita alucinaciones
    const out = await asr(seg, {
      language: lang === 'auto' ? null : LANG[lang], task: 'transcribe',
      chunk_length_s: 30, stride_length_s: 5, return_timestamps: 'word',
    });
    for (const c of out.chunks || []) {
      const txt = (c.text || '').trim();
      if (!txt || !c.timestamp) continue;
      const ws = c.timestamp[0] + a;
      const we = (c.timestamp[1] ?? c.timestamp[0] + 0.3) + a;
      if (ws >= s && (ws < e || e >= dur)) words.push({ w: txt, s: +ws.toFixed(2), e: +Math.max(we, ws + 0.05).toFixed(2) });
    }
  }
  post({ type: 'progress', stage: 'asr', frac: 1, msg: 'Transcripción lista' });
  return words;
}

// ---------- interlocutores: ventanas de 10 s con salto de 5 s, unidas por coincidencia en el solape ----------
let seg = { model: null, processor: null, classes: null };
const DT = 0.02, W = 10, HOP = 5, NSPK = 3;

async function loadSeg() {
  if (seg.model) return;
  seg.processor = await withRetry(() => AutoProcessor.from_pretrained(SEG_MODEL, { progress_callback: onDownload }), 'el modelo de interlocutores');
  seg.model = await withRetry(() => AutoModelForAudioFrameClassification.from_pretrained(SEG_MODEL, { device: 'wasm', dtype: 'fp32', progress_callback: onDownload }), 'el modelo de interlocutores');
  const id2 = seg.model.config.id2label;
  // Etiquetas del modelo: NO_SPEAKER, SPEAKER_1..3, SPEAKERS_1_AND_2... (numeradas desde 1) -> índices 0..2
  seg.classes = Object.keys(id2).sort((x, y) => x - y).map((k) => [...String(id2[k]).matchAll(/(\d+)/g)].map((m) => +m[1] - 1));
}

function* perms(n) { // asignaciones inyectivas local->global, n = 3
  const a = [0, 1, 2];
  const rec = function* (i) { if (i === a.length) { yield a.slice(); return; } for (let j = i; j < a.length; j++) { [a[i], a[j]] = [a[j], a[i]]; yield* rec(i + 1); [a[i], a[j]] = [a[j], a[i]]; } };
  yield* rec(0);
}

async function diarize(audio, dur, nMax) {
  await loadSeg();
  const N = Math.ceil(dur / DT) + 2, cells = Math.round(W / DT);
  const votes = [0, 1, 2].map(() => new Float32Array(N));
  const cover = new Float32Array(N);
  const starts = [];
  if (dur <= W) starts.push(0); else { for (let s = 0; s + W <= dur; s += HOP) starts.push(s); if (starts[starts.length - 1] + W < dur) starts.push(dur - W); }

  for (let w = 0; w < starts.length; w++) {
    const s0 = starts[w];
    const len = Math.min(W, dur - s0);
    if (len < 0.5) continue;
    const chunk = audio.subarray(Math.floor(s0 * SR), Math.floor((s0 + len) * SR));
    const { logits } = await seg.model(await seg.processor(chunk));
    const F = logits.dims[1], C = logits.dims[2], d = logits.data;
    const i0 = Math.round(s0 / DT), n = Math.min(cells, N - i0, Math.round(len / DT));
    const local = [0, 1, 2].map(() => new Uint8Array(n));
    for (let j = 0; j < n; j++) {
      const f = Math.min(F - 1, Math.floor((j * DT) / len * F));
      let best = 0, bv = -Infinity;
      for (let c = 0; c < C; c++) { const v = d[f * C + c]; if (v > bv) { bv = v; best = c; } }
      for (const sp of seg.classes[best] || []) if (sp < 3) local[sp][j] = 1;
    }
    // coincidencia con lo ya asignado en el solape
    const score = [0, 1, 2].map(() => [0, 0, 0]);
    let any = false;
    for (let j = 0; j < n; j++) {
      const cv = cover[i0 + j]; if (!cv) continue; any = true;
      for (let g = 0; g < 3; g++) { if (votes[g][i0 + j] / cv > 0.5) for (let l = 0; l < 3; l++) if (local[l][j]) score[l][g]++; }
    }
    let map = [0, 1, 2];
    if (any) {
      if (nMax >= 3) {
        let bs = -1; for (const p of perms()) { const sc = score[0][p[0]] + score[1][p[1]] + score[2][p[2]]; if (sc > bs) { bs = sc; map = p; } }
      } else {
        map = [0, 1, 2].map((l) => { let g = 0, bs = -1; for (let k = 0; k < nMax; k++) if (score[l][k] > bs) { bs = score[l][k]; g = k; } return g; });
      }
    } else if (nMax < 3) map = [0, 1, 2].map((l) => Math.min(l, nMax - 1));
    for (let j = 0; j < n; j++) { cover[i0 + j] += 1; for (let l = 0; l < 3; l++) if (local[l][j]) votes[map[l]][i0 + j] += 1; }
    if (w % 5 === 0) post({ type: 'progress', stage: 'diar', frac: w / starts.length, msg: `Identificando interlocutores… ${Math.round((w / starts.length) * 100)} %` });
  }

  // actividad final por interlocutor
  const act = [0, 1, 2].map((g) => { const a = new Uint8Array(N); for (let j = 0; j < N; j++) a[j] = cover[j] && votes[g][j] / cover[j] >= 0.5 ? 1 : 0; return a; });
  // descartar interlocutores "fantasma" (muy poca voz)
  const tot = act.map((a) => a.reduce((x, y) => x + y, 0));
  const all = tot.reduce((x, y) => x + y, 0);
  for (let g = 0; g < 3; g++) if (tot[g] * DT < 3 || tot[g] < 0.03 * all) act[g].fill(0);
  return act;
}

// El interlocutor se decide por FRASE (mayoría de voz activa dentro de la frase): casi siempre se cambia de turno al
// terminar una frase, y así se evitan los errores en los bordes de cada cambio de voz.
function assignSpeakers(words, act) {
  const N = act[0].length;
  const cnts = words.map((w) => {
    const a = Math.max(0, Math.floor(w.s / DT)), b = Math.min(N - 1, Math.max(a, Math.ceil(w.e / DT)));
    const c = [0, 0, 0];
    for (let j = a; j <= b; j++) for (let g = 0; g < 3; g++) c[g] += act[g][j];
    return c;
  });
  const endsSentence = (t) => /[.?!…]["')\]»]?$/.test(t);
  let prev = 0, i = 0;
  while (i < words.length) {
    let j = i;
    while (j < words.length - 1 && !endsSentence(words[j].w) && words[j + 1].s - words[j].e <= 1.2 && j - i < 40) j++;
    const tot = [0, 0, 0];
    for (let k = i; k <= j; k++) for (let g = 0; g < 3; g++) tot[g] += cnts[k][g];
    let best = -1, bv = 0;
    for (let g = 0; g < 3; g++) if (tot[g] > bv) { bv = tot[g]; best = g; }
    if (best < 0) { // sin voz detectada en la frase: el interlocutor activo más cercano (hasta 1,5 s)
      const a = Math.max(0, Math.floor(words[i].s / DT)), b = Math.min(N - 1, Math.ceil(words[j].e / DT));
      for (let r = 1; r <= 75 && best < 0; r++) for (const x of [a - r, b + r]) { if (x < 0 || x >= N) continue; for (let g = 0; g < 3; g++) if (act[g][x]) { best = g; break; } if (best >= 0) break; }
    }
    if (best < 0) best = prev;
    for (let k = i; k <= j; k++) words[k].spk = best;
    prev = best; i = j + 1;
  }
}

const fmt = (t) => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

// ---------- entrada de mensajes ----------
self.onmessage = async (ev) => {
  const m = ev.data;
  if (m.type !== 'run') return;
  try {
    const { audio, model, language, diarize: doDiar, speakers, caps } = m;
    const dur = audio.length / SR;

    post({ type: 'status', msg: 'Preparando el modelo de transcripción…' });
    const { asr, device } = await loadAsr(model, caps);
    post({ type: 'status', msg: 'Modelo listo', device });
    const words = await transcribe(asr, audio, language, dur);
    if (!words.length) throw new Error('No se detectó voz en el audio.');

    let nSpk = 1;
    if (doDiar && speakers !== '1') {
      post({ type: 'status', msg: 'Cargando el modelo de interlocutores…' });
      const nMax = speakers === '2' ? 2 : 3;
      const act = await diarize(audio, dur, nMax);
      assignSpeakers(words, act);
      nSpk = new Set(words.map((w) => w.spk)).size;
    } else {
      for (const w of words) w.spk = 0;
    }
    post({ type: 'result', words, duration: dur, device });
  } catch (e) {
    post({ type: 'error', msg: (e && e.message) ? e.message : String(e) });
  }
};
post({ type: 'ready' });
