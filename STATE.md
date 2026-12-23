# State machines of video-gen-sub

Explicit and implicit state machines, their invariants, transition tables,
and the invalid states/transitions that were reachable (with the fixes and
the regression tests in `check.py` that lock them in).

---

## 1. Model download (`transcriber._ensure_model`, `_ensure_vad_model`, `_download`)

Shared, mutable, process- and machine-local state: `models/ggml-*.bin`.

| State | Meaning |
|---|---|
| `ABSENT` | No `ggml-<name>.bin` in `MODELS_DIR` |
| `DOWNLOADING` | Private temp file `ggml-<name>.bin.<random>.part` being written |
| `INSTALLED` | `ggml-<<name>.bin` present, fully written |
| `ERROR` | Download failed; no complete file created, no leftover part file |

Transitions:

```
ABSENT ──_ensure_model──▶ DOWNLOADING ──full write──▶ INSTALLED
                             │  (exception / truncation / Ctrl-C / BaseException)
                             ▼
                           ERROR  (part file unlinked, dest untouched)
INSTALLED ──path.exists()──▶ INSTALLED (short-circuit, no download)
```

Invariants:

- The destination path is **never observed half-written**: writes go to a
  private `mkstemp` part file and move into place with atomic
  `os.replace` (POSIX rename atomicity).
- On **any** failure the part file is removed (`except BaseException`
  cleanup), so a crash mid-download cannot leave a fake complete model.
- Concurrent `_ensure_model`/`_download` calls converge: each uses its own
  part file, every replace is atomic, all produce a complete file.

Covered by: truncation test (`Content-Length` mismatch → `RuntimeError`, no
`ggml-short.bin` left) and the 4-thread race test (no errors, no leftover
part files, complete output).

## 2. Transcribe job (`transcriber.transcribe`)

One generator run = up to three whisper-cli child processes (the main
decode, and — for gated models (tiny/base/small/medium) — a medium-model
gate: a no-translate detect decode of the candidate windows plus,
for translating runs, a text decode) plus one temp dir. Ungated
(`large-v3`) runs one pass covering progress 0.0-1.0.

| State | Meaning |
|---|---|
| `RESOLVE` | Locate `whisper-cli`, ensure model + VAD model, resolve device |
| `DECODE` | PyAV decodes audio to 16 kHz mono WAV in temp dir |
| `RUN` | whisper-cli alive; stdout streamed line-by-line; gated runs emit progress over 0.0-0.7 (main), 0.7-0.85 (gate detect), 0.85-1.0 (gate text); ungated runs emit over 0.0-1.0. Every pass reports 1.0 on completion, so a trailing silent stretch still reaches the pass end (previously ungated runs capped at 0.7 and appeared stuck) |
| `EXITED` | Child terminated normally (code 0 or error) |
| `KILLED` | Child killed because the consumer stopped early (callback exception, `break`, Ctrl-C) |
| `YIELDING` | Segments yielded from parsed JSON (child is already done here) |
| `DONE` | Generator frame exited; temp dir removed |
| `ERROR` | A documented exception propagated (`OSError`/`RuntimeError`/`ValueError`) |

Transitions:

```
RESOLVE ──▶ DECODE ──▶ RUN ──▶ EXITED ──▶ YIELDING ──▶ DONE
   │           │         │  └──────▶ ERROR (nonzero rc / missing JSON /
   │           │         │              malformed JSON / segment schema error)
   │           │         └─(consumer stops: exception, break, KeyboardInterrupt)─▶ KILLED ──▶ ERROR or DONE
   └───────────┴───────────┘ any failure ──▶ ERROR
```

Invariants:

- **After any frame exit (return, exception, `close()`/GeneratorExit) the
  child process is dead and the temp dir is removed** — enforced by
  `finally: if proc.poll() is None: proc.kill(); proc.wait()` and by the
  `TemporaryDirectory` context.
- **Error contract**: any failure of the child or its output surfaces as
  `RuntimeError` (input problems as `OSError`/`ValueError`), never a
  schema leak such as `KeyError`/`TypeError`/`JSONDecodeError`. Both CLI
  (`app.py`) and UI (`ui.py`) rely on exactly this tuple.
- The child's stdout is decoded as **UTF-8** (whisper.cpp prints UTF-8
  transcripts); the parent's locale is irrelevant.
- Segment text is normalized to a single line, so SRT cues stay intact.
- Progress fractions are clamped to `[0, 1]`; no progress is emitted when
  the decoded duration is 0 (no division by zero).
- **Yielded cue times are on the container/video timeline, not the audio
  track's own clock.** `_decode_to_wav` returns `(duration, offset)` with
  `offset = audio_start - video_start` (first audio frame presentation time
  minus first video frame presentation time, `0.0` for audio-only input);
  `transcribe` adds it to whisper's WAV-relative timestamps (clamping
  `start` at 0, keeping `end > start`). Without it, an audio track
  delayed by seconds in the container put every cue that many seconds
  before the sound it describes.
- **Every yielded cue is backed by actual speech.** For gated models the
  main pass yields only candidates. The gate re-decodes each candidate
  window (0.5 s padding, gaps ≤ 1.0 s merged) with the medium model in
  two steps, because a *translating* decode hallucinates fluent
  target-language sentences over music and even a no-translate decode
  hallucinates over VAD-chunked audio: a no-translate, **no-VAD**
  detect pass, where no-voice audio comes out as markers such as
  `'(music)'` or `'[silence]'`, then (translating runs only) a **text**
  pass, whose
  segments survive only where they overlap a detected speech segment.
  The cues — text and timestamps — come from the text pass for
  translating runs and from the detect pass otherwise, remapped from
  gate time back to video time. Marker-only segments (`'(...)'`,
  `'[...]'`, bare ♪/♫) are dropped — also on the single strong-model
  pass — so whisper's hallucinations over music/ambience/foreign speech
  never become cues.

Covered by: `ok` (gate-mapped segments + main/detect/text progress),
`unknown_lang` /
`fail` (nonzero exit → `RuntimeError` with whisper's `error:` line),
`hang` (consumer callback raises after the first segment → child must be
dead afterwards), `newline` (JSON text with newlines → one-line SRT text),
`utf8` under `LC_CTYPE=C` (UTF-8 must survive a C locale parent),
`badfields` / `badjson` (exit 0 with unusable JSON → `RuntimeError`, not
`KeyError`/`JSONDecodeError`), `gate` (main pass emits a cue over a
non-speech stretch; the text pass also emits a hallucinated segment there
→ both dropped by the detect pass; the real cue's text and timestamps
come from the text pass, remapped to video time; a `language="en"` run
uses the single no-translate detect pass for text as well),
`gate_notranslate` (non-translating run → one detect pass, source text
in the cues), `gate_marker` (detect pass decodes only markers → no cues
even though the text pass would hallucinate one), `gate` with `medium` (medium is gated too), `medium_pass`
(large-v3 → single pass, markers still dropped, progress reaches
1.0), plus `_is_speech_text`
unit asserts.

## 3. SRT writer (`format_timestamp`, `segments_to_srt`)

| Invariant | Rule |
|---|---|
| Cue shape | Exactly `index` / `HH:MM:SS,mmm --> HH:MM:SS,mmm` / text / blank line |
| Text line | Single line — `transcribe` collapses newlines from whisper's JSON, so the writer never emits a cue that a strict SRT parser would read as shifted index/timestamp lines |
| Timestamps | `HH:MM:SS,mmm`, millisecond-rounded, zero-padded |
| Empty input | `segments_to_srt([]) == ""` |

Covered by: the exact-output test for two segments, the empty test, and
the single-cue output asserted in the `newline` test.

## 4. Device resolution (`_probe_binary_gpu`, `_probe_vulkaninfo`,
`_gpu_available`, `_resolve_device`)

| State | Meaning |
|---|---|
| `UNPROBED` | Not probed yet (`_resolved_device is _UNPROBED`) |
| `GPU` | A usable GPU device found (cached: device index 0) |
| `NO_GPU` | No usable GPU (cached: `None` → `--no-gpu`) |

```
UNPROBED ──binary probe (30 s timeout)──▶ GPU ─▶ --device 0
   │        (built whisper-cli prints `ggml_vulkan: Found N
   │         Vulkan devices`, N ≥ 1, during backend init — which
   │         happens before model loading, so a missing model path is a
   │         cheap probe; the exit code carries no information)
   │
   └── inconclusive (missing binary / timeout / no device line)
            ──vulkaninfo --summary (30 s)──▶ GPU / NO_GPU

NO_GPU ─▶ --no-gpu (CPU) + visible log line (auto)
         ─▶ RuntimeError (explicit `--device vulkan`)
```

- **The built binary is the primary probe.** Detection used to depend on
  the `vulkaninfo` binary (vulkan-tools package), which is frequently
  absent even when the GPU driver is installed; relying on it made
  `auto` silently run on CPU with an unused GPU.
- `vulkaninfo` is a tie-breaker only, used when the binary probe is
  inconclusive; `nvidia-smi`/`/dev/dri` never decide, they only enrich
  the no-GPU log line.
- The resolved device is cached per process; `cpu` never probes.
- The probe has a 30 s timeout (injectable in tests) and treats a wedged
  probe as "no GPU", so startup cannot hang (finding #5).

Covered by: the device matrix in `check.py` (fake CLI reporting a GPU →
`--device 0` on every pass, exactly one probe; inconclusive fake + fake
`vulkaninfo` → GPU; inconclusive fake + no `vulkaninfo` → CPU + log line;
wedged fake past an injected 0.5 s timeout → no GPU, no hang; explicit
`vulkan` without GPU → `RuntimeError`; `cpu` → no probe).

## 5. UI session (`ui.py` + `upload_state.py`)

Per Streamlit session.

| State | Meaning |
|---|---|
| `NO_UPLOAD` | No file uploaded |
| `UPLOADED` | A file is uploaded (identity = name **and** content sha256) |
| `GENERATING` | A "Generate subtitles" run in progress |
| `RESULT` | A generated SRT stored in `session_state["result"]` |
| `ERROR` | Last run failed |

Transitions and display rule:

```
NO_UPLOAD ─▶ UPLOADED ─button─▶ GENERATING ─▶ RESULT ─┐
                     │                └────────▶ ERROR │  (RESULT shown only
                     └───────────────────────────────────   if stored name
                     (re-upload)                             and digest equal
                                                             the current upload)
```

Invalid state that was reachable and is now impossible:

- **Stale `RESULT` displayed for a different file with the same name.**
  The old code keyed the stored result only on `uploaded.file_id`, which
  Streamlit defines as the file *name* (documented to be non-unique for
  same-name uploads). Re-uploading a different video under an existing
  name satisfied `result["file_id"] == uploaded.file_id` and re-displayed
  — and offered for download — the **previous** file's SRT without
  re-transcribing. Now `upload_state.result_for_upload` matches the
  stored result against `(name, sha256(content))`, so any content change
  invalidates the cached result.

Covered by: the `upload_state` transition tests in `check.py` (same
name+content → shown; same name different content → not shown; different
name same content → not shown; no result → not shown).

## 6. Pipeline entry points (stable behavior, no state)

- `app.py` maps the transcribe error contract to `sys.exit("error: …")`;
  progress is a `\r`-updated percentage; default output is
  `<video>.srt`.
- `video_to_srt` materializes the generator once (no re-iteration),
  writes the SRT only when an output path is given.

## Findings (invalid states that were reachable) and fixes

| # | Machine | Invalid state/transition | Reachability evidence | Fix | Regression test in `check.py` |
|---|---|---|---|---|---|
| 1 | UI session | Same-name re-upload re-displayed and served the previous file's SRT (no re-transcribe) | `ui.py` keyed on `uploaded.file_id`; Streamlit docs: `file_id` is the filename and non-unique for same-name uploads; old code reached from the uploader directly | `upload_state.py` keys results on `(name, sha256)`; `ui.py` uses `result_for_upload` | `upload_state` transition asserts |
| 2 | SRT writer / transcribe | Segment text containing `\n` produced shifted/broken SRT cues | whisper.cpp `src/whisper.cpp` accumulates segment text from raw tokens with no newline stripping; its JSON writer (`examples/cli/cli.cpp`, `value_s("text", …)`) escapes only `"`/`\`; probe produced SRT cue `"hello\nworld"` | `transcriber.transcribe` collapses internal newlines to spaces when building `Segment` | `newline` fake-CLI mode; asserts one-line cue |
| 3 | Transcribe job | whisper-cli exit 0 + unusable JSON escaped as `KeyError`/`JSONDecodeError` — outside the `RuntimeError`/`OSError`/`ValueError` contract both callers catch (a bare `KeyError` crashed the UI and printed a traceback in the CLI) | Probe: `{"transcription": [{"text": "x"}]}` → `KeyError: 'offsets'`; truncated JSON → `JSONDecodeError` | `transcribe` validates the JSON shape and wraps schema errors in `RuntimeError` | `badfields`, `badjson` fake-CLI modes |
| 4 | Transcribe job (stdout) | Parent locale ≠ UTF-8 → `UnicodeDecodeError` mid-run, killing a valid transcription (child killed by `finally`) | Reproduced in-process: after `setlocale(LC_CTYPE, "C")`, `Popen(text=True)` decodes the pipe as `ANSI_X3.4-1968`; on stock CPython 3.9–3.12 any `LC_ALL=C` deployment does this at startup | `Popen(..., encoding="utf-8", errors="replace")` | `utf8` fake-CLI mode under in-process `LC_CTYPE=C` (kept last: it flips the process' default text encoding) |
| 5 | Device resolution | `vulkaninfo --summary` with no timeout could hang startup | `subprocess.run` without timeout on a user-supplied-by-the-driver external binary | 30 s timeout (injectable); `TimeoutExpired`/`OSError` → treated as no GPU | `check.py` device matrix (wedged fake past injected 0.5 s timeout) |
| 7 | Decode (`_decode_to_wav`) | Cues shifted by the audio track's container offset: decode concatenated audio frames ignoring presentation timestamps, so whisper's WAV-relative times were emitted as video times. Reproduced on an MP4 whose audio starts at 1.936 s (speech at 2.24 s in the player): base/gate and medium cues both landed at 0.0–0.39 s | `_decode_to_wav` returns `(duration, audio_start - video_start)`; `transcribe` shifts every yielded cue by it (clamped at 0) | `delayed` test in `check.py` (PyAV-encoded MP4, audio pts 2.0 s ahead → offset 1.936, fake-CLI cues shifted through the gate) |
| 6 | Transcribe job | Cues shown where no one speaks: the VAD passes ambient audio as speech and whisper hallucinates a phrase it then repeats — a single cue stretched over minutes of silence; the weak model also mis-decodes foreign speech as junk in its own language | Reproduced on the user's 2.5-h video: 111 of 132 cues were the same hallucinated phrase over BGM (all VAD-flagged "speech" windows are music — confirmed by a medium-model re-decode writing `(♪ BGM)`/`(music)`/`[silence]` markers instead); `--no-speech-thold`/`--vad-threshold` do not suppress it (whisper is confident) | `-vmsd 10` caps VAD speech chunks so one cue cannot stretch; gated models (tiny/base/small/medium) yield only candidates — the gate re-decodes each candidate window (0.5 s pad, gaps ≤ 1.0 s merged) with the medium model, no-translate and no-VAD, where no-voice audio comes out as markers such as `'(music)'`/`'[silence]'` (a *translating* decode hallucinates fluent target-language sentences over music, and even no-translate hallucinates when fed short VAD chunks — the full-window decode is what produces the markers); for translating runs a second, translate decode supplies the text and a segment survives only where it overlaps detected speech; cues are remapped back to video time; marker-only segments are dropped on every path | `gate` / `gate_notranslate` / `gate_marker` / `medium_pass` (large-v3 single pass) fake-CLI modes + `_is_speech_text` asserts |
| 8 | Progress (`_whisper_pass` / `transcribe`) | Progress appeared stuck at ~68 % on a 5 h `medium` run, then `Wrote` appeared: ungated runs mapped the main pass through `_MAIN_SHARE` (0.7), so progress could never exceed 70 %, and no completion report was emitted after the last segment print, so a trailing silent stretch left the bar short of the pass end | `_whisper_pass` reports `progress_callback(1.0)` on completion; `transcribe` uses share 1.0 for ungated models (gated runs keep 0.7/0.85/1.0) | `ok` progress expectations (final 0.7/0.85/1.0 reports) and `medium_pass` asserting `fractions == [1.0]` for large-v3 |

Known non-issues (checked, valid behavior):

- Consumer abandoning the generator after some segments is safe: the child
  has already exited by the first `yield`; `close()` removes the temp dir.
- Consumer stopping *during* `RUN` (callback exception / `break` /
  Ctrl-C) kills the child (`finally`) — asserted by the `hang` test.
- Two concurrent `transcribe` calls (two UI sessions) share only the
  models dir, where access is atomic (`os.replace`) — asserted by the
  race test.
- `duration == 0` (no audio frames) emits no progress, never divides by
  zero; audio-less containers raise `ValueError("input has no audio stream")`.
