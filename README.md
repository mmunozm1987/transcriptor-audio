# Transcriptor de audio — versión web (sin servidor)

Página estática: **el audio se procesa dentro del navegador de cada persona** (Whisper + pyannote-segmentation
mediante transformers.js). No hay servidor que reciba, procese ni guarde audios; tampoco hay login.

## Qué hace
- Adjuntar un audio (MP3, WAV, M4A, OGG, FLAC, MP4…) y transcribirlo con tiempo por frase y por palabra.
- Identifica de 1 a 3 interlocutores y los muestra con colores; se renombran con un clic.
- Marca cada minuto en la transcripción.
- Separa el texto en **bloques de 5 a 10 segundos** (cortando en finales de oración o pausas; un cambio de interlocutor siempre abre un bloque nuevo, por lo que ese bloque puede ser más corto). También puede mostrarse «una intervención por bloque». El PDF/TXT sigue la opción elegida.
- **Buscador de frases** dentro de la transcripción (ignora mayúsculas y tildes, encuentra frases que cruzan bloques; Enter / Mayús+Enter para avanzar o retroceder).
- Exporta a **PDF** (con colores), **TXT**, o copia el texto. La transcripción vive solo en la pestaña: no se guarda en ningún lugar.

## Qué se descarga y desde dónde
Solo archivos de modelos (una vez por navegador; luego quedan en su caché):

| Opción | Descarga aprox. | Requisito |
|---|---|---|
| Borrador (tiny) | ~40 MB | cualquiera |
| Rápida (base) | ~75 MB (CPU) / ~200 MB (WebGPU) | cualquiera |
| Equilibrada (small) | ~240 MB (CPU) / ~560 MB (WebGPU) | cualquiera |
| Máxima precisión (large-v3-turbo) | ~540–740 MB | **WebGPU** (Chrome/Edge recientes) |

Los modelos vienen de Hugging Face; las librerías de cdn.jsdelivr.net y cdnjs.cloudflare.com. Esos servicios ven la
IP del visitante y qué archivos pide, **nunca el audio**.

## Publicarla gratis (sin depender de tu PC)
Es una carpeta con 2 archivos (`index.html`, `worker.js`). Cualquier hosting estático gratuito sirve; las cuentas las
crea quien publica:
- **Hugging Face → Static Space** (gratis), **GitHub Pages** (repositorio público), **Cloudflare Pages** o **Netlify**.
- Hay que servir por **HTTPS** (todos lo hacen). Sube solo `index.html` y `worker.js`; **no** subas la carpeta `_test`.
- Verifica en cada servicio los límites vigentes de su plan gratuito.

## Limitaciones conocidas
- La separación de interlocutores es **aproximada** (solo usa el modelo de segmentación, sin el agrupamiento por voz
  del pipeline completo de escritorio): puede confundir voces en audios largos. Máximo 3 interlocutores.
- La velocidad depende del equipo de cada visitante. Sin WebGPU funciona, pero es lento.
- Equipos con poca memoria pueden fallar con audios muy largos (límite: 400 MB de archivo y 3 h de duración).
- **Enlaces (URL):** se pueden pegar enlaces *directos* a un archivo de audio (.mp3, .m4a, .wav…). El navegador los descarga solo si el sitio de origen lo permite (CORS); si no, la página avisa y hay que descargar el audio y adjuntarlo. No sirven páginas como YouTube o SoundCloud (necesitan yt-dlp, que solo existe en la versión de escritorio). El audio va directo del sitio de origen a tu navegador, sin intermediarios.
- Música o silencios largos pueden generar texto inventado por Whisper.

## Probar en tu PC
```powershell
cd C:\ClaudeIA\Proyectos\Transcriptor_Audio\web
..\.venv\Scripts\python.exe -m http.server 8800 --bind 127.0.0.1
```
Abre http://127.0.0.1:8800 (`?cpu=1` fuerza el procesador, para diagnóstico).
