"""Video -> SRT transcriber built on whisper.cpp (CPU / AMD Vulkan).

Runs `whisper-cli` as a subprocess: PyAV decodes the video to a 16 kHz
mono WAV, whisper.cpp runs silero VAD + (translate) transcription, and the
JSON output is parsed into segments. Gated models (tiny/base/small/
medium) run a second pass (a medium model re-decodes each candidate
window) so that only cues backed by actual speech survive: whisper
otherwise invents subtitles over music and foreign speech with high
confidence.
"""
from __future__ import annotations

import itertools
import json
import os
import pathlib
import re
import shutil
import struct
import subprocess
import tempfile
import urllib.request
import wave
from dataclasses import dataclass
from typing import BinaryIO, Callable, Iterator, Optional

PROJECT_ROOT = pathlib.Path(__file__).resolve().parent
MODELS_DIR = PROJECT_ROOT / "models"
SAMPLE_RATE = 16000
MODEL_SIZES = ["tiny", "base", "small", "medium", "large-v3"]

_GGML_MODEL_URL = "https://huggingface.co/ggerganov/whisper.cpp/resolve/main/ggml-{name}.bin"
VAD_MODEL_NAME = "ggml-silero-v6.2.0.bin"
_VAD_MODEL_URL = f"https://huggingface.co/ggml-org/whisper-vad/resolve/main/{VAD_MODEL_NAME}"

_SEG_LINE = re.compile(r"--> (\d+):(\d+):(\d+)\.(\d+)\]")

# Models that only yield candidates: a gate re-decodes each candidate
# window with the medium model (no-translate, no-VAD), where no-voice
# audio comes out as markers instead of hallucinated fluent text.
# This includes medium itself: its translate+VAD pass hallucinates
# over music just like the weak models do. Only large-v3 runs a
# single pass (the medium gate would be weaker than the main model).
GATE_MODEL = "medium"
_GATED_SIZES = ("tiny", "base", "small", "medium")
# Gate window padding (s) and the gap (s) at which separate candidate
# windows are merged into one.
_GATE_PAD = 0.5
_GATE_MERGE_GAP = 1.0
# Share of the progress bar the main pass covers; the gate pass gets
# the rest (there is no gate for a strong main model).
_MAIN_SHARE = 0.7

# A wedged probe must not hang startup (STATE.md finding #5); tests inject
# a shorter timeout.
_PROBE_TIMEOUT = 30.0
_UNPROBED = object()
_resolved_device: "int | None | object" = _UNPROBED  # per-process cache


@dataclass
class Segment:
    start: float
    end: float
    text: str


def _whisper_cli() -> str:
    cli = os.environ.get("WHISPER_CLI")
    if cli:
        return cli
    local = PROJECT_ROOT / ".whisper-cpp" / "build" / "bin" / "whisper-cli"
    if local.is_file():
        return str(local)
    found = shutil.which("whisper-cli")
    if found:
        return found
    raise RuntimeError("whisper-cli not found. Run `make whisper` first.")


def _download(url: str, dest: pathlib.Path) -> None:
    """Fetch url into dest through a private temp file, then rename it into place."""
    print(f"Downloading {dest.name} ...")
    fd, name = tempfile.mkstemp(dir=dest.parent, prefix=dest.name + ".", suffix=".part")
    part = pathlib.Path(name)
    try:
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=60) as resp:
            shutil.copyfileobj(resp, out)
            expected = resp.headers.get("Content-Length")
            written = out.tell()
        if expected is not None and written != int(expected):
            raise RuntimeError(f"download of {dest.name} truncated: {written} of {expected} bytes")
        os.replace(part, dest)
    except BaseException:
        part.unlink(missing_ok=True)
        raise


def _ensure_model(name: str) -> pathlib.Path:
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / f"ggml-{name}.bin"
    if not path.exists():
        _download(_GGML_MODEL_URL.format(name=name), path)
    return path


def _ensure_vad_model() -> pathlib.Path:
    MODELS_DIR.mkdir(exist_ok=True)
    path = MODELS_DIR / VAD_MODEL_NAME
    if not path.exists():
        _download(_VAD_MODEL_URL, path)
    return path


def _probe_binary_gpu(timeout: float = _PROBE_TIMEOUT) -> Optional[bool]:
    """Ask the built whisper-cli itself whether it found a GPU.

    Runs the resolved binary with a non-existent model: backend init
    happens before model loading and reports the devices it found to
    stderr (`ggml_vulkan: Found N Vulkan devices`). The model is
    deliberately missing, so the exit code carries no information — only
    the device line decides. Missing binary, timeout, or no device line
    => None (inconclusive), not "no GPU".
    """
    try:
        cli = _whisper_cli()
    except RuntimeError:
        return None
    try:
        proc = subprocess.run(
            [cli, "-m", "/nonexistent.bin", "-f", "/nonexistent.wav"],
            capture_output=True, text=True, encoding="utf-8",
            errors="replace", timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    m = re.search(r"ggml_vulkan:\s*Found (\d+) Vulkan devices", proc.stderr)
    if m:
        return int(m.group(1)) >= 1
    return None


def _probe_vulkaninfo(timeout: float = _PROBE_TIMEOUT) -> bool:
    """Fallback probe: the standard `vulkaninfo` tool (vulkan-tools
    package). Absent binary, nonzero exit, or timeout => no GPU."""
    info = shutil.which("vulkaninfo")
    if not info:
        return False
    try:
        return subprocess.run(
            [info, "--summary"], capture_output=True,
            timeout=timeout).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False  # treat a wedged/missing driver as no Vulkan


def _gpu_available(timeout: float = _PROBE_TIMEOUT) -> bool:
    """True if the resolved whisper-cli can use a GPU: the binary probe
    decides; `vulkaninfo` only breaks the tie when the binary probe is
    inconclusive."""
    probe = _probe_binary_gpu(timeout)
    if probe is not None:
        return probe
    return _probe_vulkaninfo(timeout)


def _no_gpu_hint() -> str:
    """Best-effort diagnostic for the no-GPU log line (never a decision)."""
    hints = []
    if any(pathlib.Path("/dev/dri").glob("renderD*")):
        hints.append("/dev/dri render nodes present")
    if shutil.which("nvidia-smi"):
        hints.append("nvidia-smi present")
    return f" ({', '.join(hints)})" if hints else ""


def _resolve_device(device: str,
                    timeout: float = _PROBE_TIMEOUT) -> Optional[int]:
    """whisper-cli gpu_device index: 0 = first GPU; None = CPU (pass --no-gpu).

    GPU detection is probed once per process and cached. `auto` prefers
    the GPU and falls back to CPU with a visible log line; `vulkan`
    requires a GPU (RuntimeError if none); `cpu` never probes.
    """
    global _resolved_device
    if device == "cpu":
        return None
    if _resolved_device is _UNPROBED:
        _resolved_device = 0 if _gpu_available(timeout) else None
    if device == "vulkan":
        if _resolved_device is None:
            raise RuntimeError(
                "--device vulkan requested but no Vulkan device found")
        return _resolved_device
    if device == "auto":
        if _resolved_device is None:
            print("No GPU found; using CPU" + _no_gpu_hint())
        return _resolved_device
    raise ValueError(f"unknown device: {device}")


def _decode_to_wav(video_path: "str | BinaryIO", wav_path: pathlib.Path) -> tuple[float, float]:
    """Decode video audio to 16 kHz mono s16le WAV.

    Returns (duration_seconds, timeline_offset_seconds). The WAV's first
    sample is the first decoded audio frame, but that frame is presented
    at `audio_start` on the container timeline, which need not equal the
    video's start: an audio track delayed by seconds (edit offset,
    encoder priming) would otherwise put every cue that many seconds
    before the sound it describes. `timeline_offset` is
    `audio_start - video_start` (0.0 for audio-only input), so callers
    must add it to whisper's WAV-relative timestamps to get video-
    timeline times.
    """
    import av
    samples = 0
    timeline_offset = 0.0
    with av.open(video_path) as container:
        audio = container.streams.audio
        if not audio:
            raise ValueError("input has no audio stream")
        stream = audio[0]
        video_start = None
        if container.streams.video:
            first_video = container.streams.video[0]
            video_start = float(first_video.start_time * first_video.time_base) \
                if first_video.start_time is not None else 0.0
        audio_start = float(stream.start_time * stream.time_base) \
            if stream.start_time is not None else None
        if video_start is not None and audio_start is not None:
            timeline_offset = audio_start - video_start
        resampler = av.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        with wave.open(str(wav_path), "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(SAMPLE_RATE)
            for frame in itertools.chain(container.decode(stream), [None]):
                if frame is not None and audio_start is None and video_start is not None \
                        and getattr(frame, "pts", None) is not None:
                    audio_start = float(frame.pts * frame.time_base)
                    timeline_offset = audio_start - video_start
                for resampled in resampler.resample(frame):
                    wf.writeframes(resampled.to_ndarray().tobytes())
                    samples += resampled.samples
    return samples / SAMPLE_RATE, timeline_offset


def _whisper_error(returncode: int, output: list[str]) -> str:
    errors = [line for line in output if line.lower().startswith("error")]
    detail = "\n".join(errors or output[-10:]) or "no output"
    return f"whisper-cli failed (exit {returncode}): {detail}"


def _whisper_pass(td: str, cli: str, model: str, vad: str, wav: pathlib.Path,
                  language: str, translate: bool, device_id: Optional[int],
                  duration: float,
                  progress_callback: Optional[Callable[[float], None]],
                  out_tag: str,
                  use_vad: bool = True) -> list[tuple[int, int, str]]:
    """Run whisper-cli once over the WAV. Returns [(from_ms, to_ms, text)]."""
    tag = out_tag
    cmd = [cli, "-m", str(model), "-f", str(wav),
           "-l", language,
           "-t", str(min(os.cpu_count() or 1, 8))]
    if device_id is None:
        cmd.append("--no-gpu")
    else:
        cmd += ["--device", str(device_id)]
    if use_vad:
        cmd += ["--vad", "-vm", str(vad), "-vmsd", "10"]
    cmd += ["-oj", "-of", str(pathlib.Path(td) / tag)]
    if translate:
        cmd.append("--translate")
    proc = subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace", bufsize=1)
    output: list[str] = []
    try:
        for line in proc.stdout:  # per-segment prints give progress
            output.append(line.rstrip())
            m = _SEG_LINE.search(line)
            if m and progress_callback and duration > 0:
                h, mm, s, frac = (int(x) for x in m.groups())
                pos = h * 3600 + mm * 60 + s + frac / 1000
                progress_callback(min(1.0, pos / duration))
        proc.wait()
        # Segment prints only fire when a cue is emitted, so a trailing
        # silent stretch leaves progress short of the pass end; report
        # completion explicitly so callers always reach the pass's share.
        if progress_callback and duration > 0:
            progress_callback(1.0)
    finally:
        if proc.poll() is None:
            proc.kill()
            proc.wait()
    out_json = pathlib.Path(td) / (tag + ".json")
    if proc.returncode != 0 or not out_json.exists():
        raise RuntimeError(_whisper_error(proc.returncode, output))
    try:
        result = json.loads(out_json.read_text(encoding="utf-8"))
        transcription = result.get("transcription")
    except (ValueError, AttributeError) as e:
        raise RuntimeError(
            f"whisper-cli wrote malformed JSON output: {e}") from e
    if not isinstance(transcription, list):
        raise RuntimeError("whisper-cli JSON output has no 'transcription' list")
    segments: list[tuple[int, int, str]] = []
    for seg in transcription:
        try:
            frm, to = seg["offsets"]["from"], seg["offsets"]["to"]
            text = seg["text"]
        except (KeyError, TypeError, AttributeError) as e:
            raise RuntimeError(
                f"whisper-cli JSON segment missing fields: {e!r}") from e
        segments.append((int(frm), int(to), str(text)))
    return segments


def _is_speech_text(text: str) -> bool:
    """True if text is actual speech, not a non-speech marker.

    whisper writes markers instead of speech for non-speech audio:
    '[...]' 
    (e.g. '[silence]'), '(…)' (e.g. '(music)', '(♪ BGM)'), or bare ♪/♫.
    Such segments must not become subtitles.
    """
    t = " ".join(text.split())
    if not t:
        return False
    if re.fullmatch(r"\[[^\]]*\]", t) or re.fullmatch(r"\([^)]*\)", t):
        return False
    if set(t) <= {"♪", "♫"}:
        return False
    return True


def _gate_windows(segments: list[tuple[int, int, str]]) -> list[tuple[float, float]]:
    """Merge candidate segments into (start_s, end_s) windows.

    Each side is padded so word boundaries survive the cut, and windows
    closer than _GATE_MERGE_GAP are merged so a re-decode sees context
    across cue boundaries.
    """
    windows: list[list[float]] = []
    for frm, to, _text in segments:
        a, b = frm / 1000 - _GATE_PAD, to / 1000 + _GATE_PAD
        if windows and a <= windows[-1][1] + _GATE_MERGE_GAP:
            windows[-1][1] = max(windows[-1][1], b)
        else:
            windows.append([a, b])
    return [(max(0.0, a), b) for a, b in windows]


def _remap(windows: list[tuple[float, float]],
           offsets: list[float], lens: list[float],
           segs: list[tuple[int, int, str]]) -> list[tuple[int, int, str]]:
    """Remap (from_ms, to_ms, text) from gate.wav time to video time,
    dropping segments that fall outside the windows."""
    out: list[tuple[int, int, str]] = []
    for frm, to, text in segs:
        t0, t1 = frm / 1000, to / 1000
        for i, (a, _b) in enumerate(windows):
            if offsets[i] <= t0 < offsets[i] + lens[i]:
                v0 = a + (t0 - offsets[i])
                v1 = v0 + (t1 - t0)
                out.append((int(round(v0 * 1000)), int(round(v1 * 1000)), text))
                break
    return out


def _gate_pass(td: str, cli: str, gate_model: pathlib.Path, vad: str,
               wav: pathlib.Path,
               windows: list[tuple[float, float]],
               language: str, translate: bool, device_id: Optional[int],
               progress: Optional[Callable[[float], None]]) -> list[tuple[int, int, str]]:
    """Re-decode the candidate windows with the gate model (medium) and return
    speech-only cues remapped to video time as (from_ms, to_ms, text).

    whisper in translate mode hallucinates fluent sentences over
    non-speech audio (music, ambience) with high confidence, so a
    translate decode alone cannot decide what is speech. The detector
    is therefore a no-translate, no-VAD decode: with VAD, the model sees
    short chunks that even a no-translate decode hallucinates over
    music, while over the full window it writes markers such as
    '(music)' or '[silence]' where there is no voice, and speech where
    there is. For translating runs the detector is the gate only — the
    cues come from a translate pass whose segments must overlap a
    detected speech segment; for non-translating runs the detector's
    text is the output itself.
    """
    with wave.open(str(wav)) as wf:
        sr = wf.getframerate()
        pcm = wf.readframes(wf.getnframes())
    offsets: list[float] = []
    lens: list[float] = []
    body = bytearray()
    for a, b in windows:
        lo = max(0, int(a * sr)) * 2
        hi = min(len(pcm), int(b * sr) * 2)
        seg = pcm[lo:hi]
        offsets.append(len(body) / (2 * sr))
        lens.append(len(seg) / (2 * sr))
        body += seg
    gate_wav = pathlib.Path(td) / "gate.wav"
    header = (b"RIFF" + struct.pack("<I", 36 + len(body)) + b"WAVEfmt "
              + struct.pack("<IHHIIHH", 16, 1, 1, sr, sr * 2, 2, 16)
              + b"data" + struct.pack("<I", len(body)))
    gate_wav.write_bytes(bytes(header + body))
    gate_dur = len(body) / (2 * sr)

    def split(a: float, b: float) -> Callable[[float], None]:
        def frac(fraction: float) -> None:
            if progress is not None:
                progress(a + (b - a) * fraction)
        return frac

    if translate:
        detect_progress, text_progress = split(0.0, 0.5), split(0.5, 1.0)
    else:
        detect_progress = split(0.0, 1.0)
    detect = _whisper_pass(td, cli, str(gate_model), str(vad), gate_wav,
                          language, False, device_id, gate_dur,
                          detect_progress, "detect", use_vad=False)
    speech = [(frm, to) for frm, to, text in detect
              if _is_speech_text(text)]
    if translate and speech:
        text_segs = _whisper_pass(td, cli, str(gate_model), str(vad), gate_wav,
                                 language, True, device_id, gate_dur,
                                 text_progress, "text")
        segs = [seg for seg in text_segs
                if any(seg[0] < to and seg[1] > frm for frm, to in speech)]
    else:
        segs = [] if translate else \
            [(frm, to, text) for frm, to, text in detect
             if _is_speech_text(text)]
    return _remap(windows, offsets, lens, segs)


def transcribe(video_path: "str | BinaryIO", model_size: str = "large-v3",
               language: Optional[str] = None,
               device: str = "auto",
               translate_to_english: bool = True,
               progress_callback: Optional[Callable[[float], None]] = None,
               ) -> Iterator[Segment]:
    """Transcribe a video file or stream, yielding (start, end, text) segments.

    device: 'auto' (GPU if the built binary finds one, else CPU), 'cpu',
    or 'vulkan'.
    Raises ValueError if the input has no audio, RuntimeError if whisper-cli
    fails or writes no transcript.

    progress_callback, if given, receives a fraction 0.0-1.0: for a
    gated model the main pass covers 0.0-_MAIN_SHARE and the gate pass
    the rest; for an ungated model (large-v3) the single pass covers
    0.0-1.0. Every pass reports 1.0 on completion, so progress always
    reaches the pass's end even when the trailing audio is silent.

    Cues must correspond to audible speech: whisper hallucinates fluent
    phrases over non-speech audio (music, ambience, room tone) with high
    confidence — even when translating, and even without translating when
    fed short VAD chunks. So gated models (tiny/base/small/medium) only
    yield candidates; a gate re-decodes each candidate window with the
    medium model, no-translate and no-VAD: over the full window that
    mode writes markers such as '(music)' or '[silence]' where there is
    no voice and speech where there is. A cue survives only where that
    detector decodes speech; for translating runs the cue text comes
    from a second, translate decode whose segments must overlap a
    detected speech segment. That gate downloads the medium model
    (~1.5 GB) on first use and takes extra time. large-v3 runs a single
    pass and is still filtered to drop marker-only segments.
    """
    cli = _whisper_cli()
    model = _ensure_model(model_size)
    vad = _ensure_vad_model()
    device_id = _resolve_device(device)
    translate = translate_to_english and (language is None or language.lower() != "en")
    gated = model_size in _GATED_SIZES
    main_share = _MAIN_SHARE if gated else 1.0

    def main_progress(fraction: float) -> None:
        if progress_callback is not None:
            progress_callback(main_share * fraction)

    def gate_progress(fraction: float) -> None:
        if progress_callback is not None:
            progress_callback(_MAIN_SHARE + (1.0 - _MAIN_SHARE) * fraction)

    with tempfile.TemporaryDirectory() as td:
        wav = pathlib.Path(td) / "audio.wav"
        duration, timeline_offset = _decode_to_wav(video_path, wav)
        segments = _whisper_pass(td, cli, str(model), str(vad), wav,
                                 language or "auto", translate, device_id,
                                 duration, main_progress, "main")
        if gated and segments:
            gate_model = _ensure_model(GATE_MODEL)
            segments = _gate_pass(td, cli, gate_model, vad, wav,
                                  _gate_windows(segments),
                                  language or "auto", translate, device_id,
                                  gate_progress)
        elif not gated:
            segments = [seg for seg in segments if _is_speech_text(seg[2])]
    for frm, to, raw_text in segments:
        # Segment text may contain newlines (the model emits them); collapse
        # them so each cue stays a single SRT text line.
        text = " ".join(part.strip() for part in str(raw_text).splitlines()
                        if part.strip())
        if text:
            # Whisper timestamps are relative to the decoded WAV, whose
            # first sample is presented at timeline_offset on the video
            # timeline; shift them so cues land on the sound, not on the
            # audio track's own clock.
            start = max(0.0, frm / 1000 + timeline_offset)
            end = to / 1000 + timeline_offset
            if end <= start:
                end = start + 0.01
            yield Segment(start, end, text)


def format_timestamp(seconds: float) -> str:
    """Seconds -> SRT timestamp `HH:MM:SS,mmm`."""
    ms = int(round(seconds * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def segments_to_srt(segments: list[Segment]) -> str:
    lines: list[str] = []
    for i, seg in enumerate(segments, 1):
        lines.append(str(i))
        lines.append(f"{format_timestamp(seg.start)} --> {format_timestamp(seg.end)}")
        lines.append(seg.text)
        lines.append("")
    return "\n".join(lines)


def video_to_srt(video_path: str, output_path: Optional[str] = None,
                 model_size: str = "large-v3", language: Optional[str] = None,
                 device: str = "auto",
                 translate_to_english: bool = True,
                 progress_callback: Optional[Callable[[float], None]] = None,
                 ) -> str:
    """Full pipeline. Returns the SRT text; writes to output_path if given."""
    segments = list(transcribe(video_path, model_size, language, device,
                               translate_to_english, progress_callback))
    srt = segments_to_srt(segments)
    if output_path:
        with open(output_path, "w", encoding="utf-8") as f:
            f.write(srt)
    return srt
