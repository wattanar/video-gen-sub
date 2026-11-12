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

One generator run = one whisper-cli child process plus one temp dir.

| State | Meaning |
|---|---|
| `RESOLVE` | Locate `whisper-cli`, ensure model + VAD model, resolve device |
| `DECODE` | PyAV decodes audio to 16 kHz mono WAV in temp dir |
| `RUN` | whisper-cli alive; stdout streamed line-by-line, progress emitted per completed segment |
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

Covered by: `ok` (segments + progress `0.5, 1.0`), `unknown_lang` /
`fail` (nonzero exit → `RuntimeError` with whisper's `error:` line),
`hang` (consumer callback raises after the first segment → child must be
dead afterwards), `newline` (JSON text with newlines → one-line SRT text),
`utf8` under `LC_CTYPE=C` (UTF-8 must survive a C locale parent),
`badfields` / `badjson` (exit 0 with unusable JSON → `RuntimeError`, not
`KeyError`/`JSONDecodeError`).

## 3. SRT writer (`format_timestamp`, `segments_to_srt`)

| Invariant | Rule |
|---|---|
| Cue shape | Exactly `index` / `HH:MM:SS,mmm --> HH:MM:SS,mmm` / text / blank line |
| Text line | Single line — `transcribe` collapses newlines from whisper's JSON, so the writer never emits a cue that a strict SRT parser would read as shifted index/timestamp lines |
| Timestamps | `HH:MM:SS,mmm`, millisecond-rounded, zero-padded |
| Empty input | `segments_to_srt([]) == ""` |

Covered by: the exact-output test for two segments, the empty test, and
the single-cue output asserted in the `newline` test.

## 4. Device resolution (`_vulkan_available`, `_resolve_device`)

| State | Meaning |
|---|---|
| `UNKNOWN` | Not probed yet (`_vulkan_ok is None`) |
| `VULKAN_OK` | `vulkaninfo --summary` succeeded (cached) |
| `NO_VULKAN` | No `vulkaninfo`, nonzero exit, **timeout, or error** (cached) |

```
UNKNOWN ──probe (30 s timeout)──▶ VULKAN_OK ─▶ gpu_device 0
UNKNOWN ──probe failed/absent──▶ NO_VULKAN ─▶ --no-gpu (CPU)
```

`device="vulkan"` from `NO_VULKAN` → `RuntimeError`; `device="auto"`
falls back to CPU. The probe has a 30 s timeout and treats a wedged
`vulkaninfo` as "no Vulkan", so startup cannot hang.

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
| 5 | Device resolution | `vulkaninfo --summary` with no timeout could hang startup | `subprocess.run` without timeout on a user-supplied-by-the-driver external binary | 30 s timeout; `TimeoutExpired`/`OSError` → treated as no Vulkan | (driver-dependent hang; fix verified by code path) |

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
