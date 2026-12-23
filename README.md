# video-gen-sub

Generate `.srt` subtitles from video files. Local transcription with
[whisper.cpp](https://github.com/ggml-org/whisper.cpp) — no API key. Audio
extraction is handled by PyAV (no system ffmpeg dependency). Runs on CPU or
GPU via the Vulkan backend (`radv`): `auto` probes the built `whisper-cli`
for a usable GPU and uses it first, falling back to CPU (with a log line)
when none is found.

Non-English speech is automatically translated to English in the same pass
(Whisper `translate` task).

## Setup

```bash
make venv      # python3 -m venv .venv
make install   # pip install -r requirements.txt
make whisper   # build whisper.cpp with -DGGML_VULKAN=ON (~few minutes, one-time)
```

`make whisper` clones `whisper.cpp` into `.whisper-cpp/` and builds
`whisper-cli` with the Vulkan backend. Rebuilds are skipped if the binary
already exists.

## CLI

```bash
make run VIDEO=video.mp4
# equivalent:
.venv/bin/python app.py video.mp4 [-o out.srt] [-m tiny|base|small|medium|large-v3]
                                  [-l th] [--device auto|cpu|vulkan] [--no-translate]
```

| Flag | Default | Meaning |
|------|---------|---------|
| `-o` | `<video>.srt` | Output path |
| `-m` | `large-v3` | Whisper model size (bigger = more accurate) |
| `-l` | auto-detect | Source language code, e.g. `ja`, `th`, `en` |
| `--device` | `auto` | `cpu` / `vulkan` / `auto` (GPU if the built binary finds one, else CPU) |
| `--no-translate` | off | Keep original language instead of English output |

Models (ggml format) download on first use into `./models/`
(~74 MB `tiny`, ~148 MB `base`, ~466 MB `small`, ~1.5 GB `medium`,
~3.1 GB `large-v3`) plus the ~0.9 MB silero VAD model.

## Web UI

```bash
make serve     # streamlit run ui.py → http://localhost:8501
```

Upload a video, pick model / language / device / translate, download the `.srt`.

## Output format

Standard SRT — sequential index, `HH:MM:SS,mmm --> HH:MM:SS,mmm` timestamps,
UTF-8 text.

## Notes

- Device auto-detection: `auto` first probes the built `whisper-cli` itself
  (its backend init reports the Vulkan devices it found), falls back to
  `vulkaninfo --summary` when that output is unparseable, and otherwise uses
  CPU with a visible log line. The probe has a 30 s timeout, so a wedged
  driver cannot hang startup.
- Silero VAD is enabled, so silent gaps produce no segments. On top of
  that, gated models (`tiny`/`base`/`small`/`medium`) only yield
  *candidate* cues: a gate re-decodes each candidate window with the
  `medium` model and a cue survives only where the gate decodes actual
  speech — whisper otherwise invents subtitles over music, room ambience,
  and foreign speech. First use downloads the `medium` model (~1.5 GB);
  gated runs take extra time but not double (the gate re-decodes only the
  candidate windows, not the whole video).
- The gate runs twice: a no-translate, no-VAD *detect* pass, then (for
  translating runs) a *text* pass. Both details matter: a translating
  model hallucinates fluent sentences in the target language over music,
  and even a no-translate decode hallucinates when VAD feeds it short
  chunks — run over the full window instead, the model writes markers
  such as `(music)` or `[silence]` where there is no voice, and those
  are dropped. The text pass only keeps segments that overlap a detected
  speech segment, and the cues (text and timestamps) come from it,
  remapped from gate time back to the video. Non-translating runs need
  only the detect pass, whose text is the output itself.
- Only `large-v3` skips the gate and runs a single pass, but is still
  filtered to drop marker-only segments. (`medium` is gated: its
  translate+VAD pass hallucinates over music just like the weak models.)
- whisper-cli reloads the model on each run (~1 s); fine for one-shot
  subtitle generation.
- Progress: the CLI prints a percentage, the web UI shows a progress bar
  (updates per completed segment; each pass reports completion, so a
  trailing silent stretch still reaches the pass end). Gated runs:
  main 0–70 %, gate detect 70–85 %, gate text 85–100 %. Ungated
  (`large-v3`): single pass 0–100 %.

## Layout

- `transcriber.py` — PyAV decode + whisper-cli subprocess + SRT writer
- `app.py` — CLI entry point
- `ui.py` — Streamlit web UI
- `check.py` — unit checks for the SRT writer, the transcriber (fake whisper-cli), decoding, model downloads, and the UI result-cache keying (`make check`, no model needed)
- `upload_state.py` — pure helper that decides when a stored SRT result belongs to the current upload (name + content digest)
- `STATE.md` — the app's state machines: states, invariants, transition tables, and the fixed bugs with regression tests
- `models/` — downloaded ggml models (gitignored)
- `.whisper-cpp/` — whisper.cpp build (gitignored)
