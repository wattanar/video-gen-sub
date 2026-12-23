"""Sanity checks for the SRT writer and the transcriber. Run: make check

The transcriber checks use a fake whisper-cli and fake model files, so they
need no model download and no GPU.
"""
import contextlib
import http.server
import io
import locale
import os
import pathlib
import signal
import sys
import tempfile
import threading
import time
import wave

import av
import numpy as np

import transcriber
import upload_state
from transcriber import Segment, format_timestamp, segments_to_srt, transcribe

SAMPLE_RATE = 16000

assert format_timestamp(3661.5) == "01:01:01,500"
assert format_timestamp(0) == "00:00:00,000"
assert format_timestamp(59.999) == "00:00:59,999"

srt = segments_to_srt([Segment(0, 1.234, "hello"), Segment(2, 3, "world")])
expected = (
    "1\n"
    "00:00:00,000 --> 00:00:01,234\n"
    "hello\n"
    "\n"
    "2\n"
    "00:00:02,000 --> 00:00:03,000\n"
    "world\n"
)
assert srt == expected, srt

assert segments_to_srt([]) == ""

FAKE_CLI = r'''#!{python}
import json, os, sys, time
open(os.environ.get("FAKE_CALLS", os.devnull), "a").write("1\n")
open(os.environ.get("FAKE_ARGV", os.devnull), "a").write(
    " ".join(sys.argv[1:]) + "\n")
mode = os.environ["FAKE_MODE"]
if "-of" not in sys.argv:
    # device-probe invocation (no -of): report devices per mode, exit 0
    if mode == "gpu_ok":
        print("ggml_vulkan: Found 1 Vulkan devices:", file=sys.stderr)
        print("ggml_vulkan: 0 = FAKE GPU (fake)", file=sys.stderr)
    sys.exit(0)
out = sys.argv[sys.argv.index("-of") + 1]
argv = sys.argv
gate = "gate.wav" in argv[argv.index("-f") + 1]
translate = "--translate" in argv
if mode == "gpu_ok":
    mode = "ok"
if mode == "probehang":
    time.sleep(120)
    sys.exit(0)
if mode == "ok":
    if gate:
        if translate:
            print("[00:00:01.050 --> 00:00:01.850]   hello", flush=True)
            print("[00:00:02.200 --> 00:00:02.850]   world", flush=True)
            segs = [{"offsets": {"from": 1050, "to": 1850}, "text": "hello"},
                    {"offsets": {"from": 2200, "to": 2850}, "text": "world"}]
        else:
            print("[00:00:01.100 --> 00:00:01.900]   hello", flush=True)
            print("[00:00:02.100 --> 00:00:02.900]   world", flush=True)
            segs = [{"offsets": {"from": 1000, "to": 1900}, "text": "\u3053\u3093\u306b\u3061\u3063"},
                    {"offsets": {"from": 2100, "to": 2900}, "text": "\u4e16\u754c"}]
    else:
        print("[00:00:01.000 --> 00:00:02.000]   hello", flush=True)
        print("[00:00:03.000 --> 00:00:04.000]   world", flush=True)
        segs = [{"offsets": {"from": 1000, "to": 2000}, "text": " hello "},
                {"offsets": {"from": 2500, "to": 3000}, "text": "   "},
                {"offsets": {"from": 3000, "to": 4000}, "text": "world"}]
    json.dump({"transcription": segs}, open(out + ".json", "w"))
elif mode == "unknown_lang":
    print("whisper_lang_id: unknown language 'zz'")
    print("error: unknown language 'zz'")
    print("usage: whisper-cli [options] file0 file1 ...")
elif mode == "fail":
    print("error: failed to load model", flush=True)
    sys.exit(3)
elif mode == "utf8":
    print("[00:00:01.000 --> 00:00:02.000]   สวัสดี โลก", flush=True)
    json.dump({"transcription": [
        {"offsets": {"from": 1000, "to": 2000}, "text": " สวัสดี โลก "},
    ]}, open(out + ".json", "w"))
elif mode == "newline":
    json.dump({"transcription": [
        {"offsets": {"from": 1000, "to": 2000}, "text": " hello\nworld  \n "},
    ]}, open(out + ".json", "w"))
elif mode == "gate":
    if gate:
        if translate:
            segs = [{"offsets": {"from": 1150, "to": 1850}, "text": " real_en "},
                    {"offsets": {"from": 2200, "to": 2800},
                     "text": " I'm not sure if it's true. "}]
        else:
            segs = [{"offsets": {"from": 1100, "to": 1900}, "text": " \u672c\u5f53 "}]
    else:
        segs = [{"offsets": {"from": 1000, "to": 2000}, "text": " keep "},
                {"offsets": {"from": 10000, "to": 20000}, "text": " drop "}]
    json.dump({"transcription": segs}, open(out + ".json", "w"))
elif mode == "gate_marker":
    if gate:
        if translate:
            segs = [{"offsets": {"from": 1100, "to": 1900},
                     "text": " I'm not sure if it's true. "}]
        else:
            segs = [{"offsets": {"from": 1100, "to": 1900}, "text": " (music) "},
                    {"offsets": {"from": 10100, "to": 10900}, "text": " [silence] "}]
    else:
        segs = [{"offsets": {"from": 1000, "to": 2000}, "text": " keep "},
                {"offsets": {"from": 10000, "to": 20000}, "text": " drop "}]
    json.dump({"transcription": segs}, open(out + ".json", "w"))
elif mode == "gate_notranslate":
    if gate:
        segs = [{"offsets": {"from": 1100, "to": 1900}, "text": " \u672c\u5f53 "}]
    else:
        segs = [{"offsets": {"from": 1000, "to": 2000}, "text": " keep "}]
    json.dump({"transcription": segs}, open(out + ".json", "w"))
elif mode == "medium_pass":
    segs = [{"offsets": {"from": 1000, "to": 2000}, "text": " keep "},
            {"offsets": {"from": 3000, "to": 4000}, "text": " (music) "}]
    json.dump({"transcription": segs}, open(out + ".json", "w"))
elif mode == "badfields":
    print("done", flush=True)
    json.dump({"transcription": [{"text": "x"}]}, open(out + ".json", "w"))
elif mode == "badjson":
    print("done", flush=True)
    open(out + ".json", "w").write('{"transcription": [')
elif mode == "hang":
    open(os.environ["FAKE_PID_FILE"], "w").write(str(os.getpid()))
    print("[00:00:01.000 --> 00:00:02.000]   hi", flush=True)
    time.sleep(600)
'''


class Stop(Exception):
    pass


def expect_raises(exc_type, needle, fn):
    try:
        fn()
    except exc_type as e:
        assert needle in str(e), f"expected {needle!r} in {str(e)!r}"
        return
    raise AssertionError(f"no {exc_type.__name__} raised")


def write_wav(path, rate, samples):
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(rate)
        w.writeframes(np.asarray(samples, dtype="<i2").tobytes())
    return path


def write_video_only(path):
    c = av.open(str(path), "w")
    s = c.add_stream("libx264", rate=10)
    s.width = s.height = 64
    s.pix_fmt = "yuv420p"
    for _ in range(10):
        frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")
        for p in s.encode(frame):
            c.mux(p)
    for p in s.encode():
        c.mux(p)
    c.close()


def write_delayed_video(path):
    """4 s MP4 whose audio track starts ~1.94 s after the video (first
    audio frame pts set 2.0 s ahead; the AAC encoder's priming shifts
    the stored start to 30976/16000 s)."""
    c = av.open(str(path), "w")
    v = c.add_stream("libx264", rate=10)
    v.width = v.height = 64
    v.pix_fmt = "yuv420p"
    a = c.add_stream("aac", rate=16000)
    a.layout = "mono"
    for _ in range(40):
        frame = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), dtype=np.uint8), format="rgb24")
        for p in v.encode(frame):
            c.mux(p)
    for p in v.encode():
        c.mux(p)
    for chunk in range(4):
        frame = av.AudioFrame.from_ndarray(np.zeros((1, 16000), dtype=np.int16), layout="mono")
        frame.sample_rate = 16000
        frame.pts = 32000 + chunk * 16000
        for p in a.encode(frame):
            c.mux(p)
    for p in a.encode():
        c.mux(p)
    c.close()
    return path


def setup_fake(tmp, mode):
    cli = tmp / "whisper-cli"
    cli.write_text(FAKE_CLI.replace("{python}", sys.executable))
    cli.chmod(0o755)
    models = tmp / "models"
    models.mkdir(exist_ok=True)
    for name in ("ggml-base.bin", "ggml-medium.bin", "ggml-large-v3.bin", transcriber.VAD_MODEL_NAME):
        (models / name).write_bytes(b"")
    transcriber.MODELS_DIR = models
    os.environ["WHISPER_CLI"] = str(cli)
    os.environ["FAKE_MODE"] = mode
    os.environ["FAKE_PID_FILE"] = str(tmp / "pid")


def process_alive(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    return True


class Serve(http.server.BaseHTTPRequestHandler):
    def do_GET(self):
        body = b"x" * 10 if "short" in self.path else b"x" * 1000
        self.send_response(200)
        self.send_header("Content-Length", "1000")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


with tempfile.TemporaryDirectory() as td:
    tmp = pathlib.Path(td)
    four_s = write_wav(tmp / "four_s.wav", SAMPLE_RATE, np.zeros(4 * SAMPLE_RATE))

    setup_fake(tmp, "ok")
    # base is a weak model: the main pass yields candidates, the gate
    # re-decodes their merged window [0.5, 4.5] (of the 4 s input) with
    # the medium model. The no-translate detect pass decides where there
    # is speech; the translate text pass provides the cue text (its
    # timestamps are what end up in the SRT) and is remapped to video
    # time.
    assert list(transcribe(str(four_s), "base", device="cpu")) == [
        Segment(1.55, 2.35, "hello"),
        Segment(2.7, 3.35, "world"),
    ]
    fractions = []
    list(transcribe(str(four_s), "base", device="cpu", progress_callback=fractions.append))
    # Each pass also reports its own completion (1.0 mapped through the
    # pass's share), so progress always reaches 0.7 / 0.85 / 1.0 even
    # when the trailing audio prints no segment.
    expected = [
        0.7 * 0.5, 0.7 * 1.0, 0.7,
        0.7 + 0.3 * 0.5 * 1.9 / 3.5, 0.7 + 0.3 * 0.5 * 2.9 / 3.5, 0.85,
        0.7 + 0.3 * (0.5 + 0.5 * 1.85 / 3.5),
        0.7 + 0.3 * (0.5 + 0.5 * 2.85 / 3.5), 1.0,
    ]
    assert len(fractions) == len(expected), fractions
    assert all(abs(a - b) < 1e-9 for a, b in zip(fractions, expected)), fractions

    setup_fake(tmp, "unknown_lang")
    expect_raises(RuntimeError, "unknown language 'zz'",
                  lambda: list(transcribe(str(four_s), "base", device="cpu")))

    setup_fake(tmp, "fail")
    expect_raises(RuntimeError, "failed to load model",
                  lambda: list(transcribe(str(four_s), "base", device="cpu")))

    def stop_at_first_segment(_progress):
        raise Stop()

    setup_fake(tmp, "hang")
    expect_raises(Stop, "", lambda: list(transcribe(
        str(four_s), "base", device="cpu",
        progress_callback=stop_at_first_segment)))
    pid = int((tmp / "pid").read_text())
    alive = process_alive(pid)
    if alive:
        os.kill(pid, signal.SIGKILL)
    assert not alive, "whisper-cli kept running after the caller stopped"

    # whisper.cpp can emit newlines inside a segment's text; the SRT cue
    # must stay a single line.
    setup_fake(tmp, "newline")
    segs = list(transcribe(str(four_s), "base", device="cpu"))
    assert segs == [Segment(1.5, 2.5, "hello world")], segs
    assert segments_to_srt(segs) == (
        "1\n"
        "00:00:01,500 --> 00:00:02,500\n"
        "hello world\n"
    )

    # Hallucination gate: the main (base) pass emits a cue over a
    # non-speech stretch ("drop", 10-20 s). The gate's no-translate detect
    # pass finds speech only in the first window, and the translate text
    # pass is kept only where it overlaps that detection — so the real
    # cue survives (remapped from gate time back to video time) and the
    # hallucinated text segment is dropped. The gate is independent of the
    # language setting.
    setup_fake(tmp, "gate")
    segs = list(transcribe(str(four_s), "base", device="cpu"))
    assert segs == [Segment(1.65, 2.35, "real_en")], segs
    # language="en" suppresses translating, so the single no-translate gate
    # pass provides both detection and text.
    segs = list(transcribe(str(four_s), "base", language="en", device="cpu"))
    assert segs == [Segment(1.6, 2.4, "\u672c\u5f53")], segs

    # Same, for an explicitly non-translating run: one gate pass, source
    # text in the cues.
    setup_fake(tmp, "gate_notranslate")
    segs = list(transcribe(str(four_s), "base", device="cpu",
                           translate_to_english=False))
    assert segs == [Segment(1.6, 2.4, "\u672c\u5f53")], segs

    # A gate window where the detect pass decodes only markers
    # ('(music)', '[silence]') yields no cue at all — even though the text
    # pass would happily hallucinate one.
    setup_fake(tmp, "gate_marker")
    assert list(transcribe(str(four_s), "base", device="cpu")) == []

    # medium is gated too: its main pass yields candidates and the
    # (same-model) no-translate/no-VAD gate decides what is speech.
    setup_fake(tmp, "gate")
    segs = list(transcribe(str(four_s), "medium", device="cpu"))
    assert segs == [Segment(1.65, 2.35, "real_en")], segs

    # Only large-v3 runs a single pass: no gate, but marker-only
    # segments are still dropped, and progress reaches 1.0 (the fake
    # prints no segment lines, so the only report is the final one).
    setup_fake(tmp, "medium_pass")
    fractions = []
    segs = list(transcribe(str(four_s), "large-v3", device="cpu",
                           progress_callback=fractions.append))
    assert segs == [Segment(1.0, 2.0, "keep")], segs
    assert fractions == [1.0], fractions

    # Marker detection: whole-segment markers are not speech.
    from transcriber import _is_speech_text
    assert _is_speech_text("(music)") is False
    assert _is_speech_text("(♪ BGM)") is False
    assert _is_speech_text("[silence]") is False
    assert _is_speech_text("♪") is False
    assert _is_speech_text("") is False
    assert _is_speech_text("   ") is False
    assert _is_speech_text("hello") is True
    assert _is_speech_text("สวัสดี") is True

    # whisper-cli exiting 0 with unusable JSON is a transcribe error
    # (RuntimeError), not a schema leak (KeyError/JSONDecodeError).
    setup_fake(tmp, "badfields")
    expect_raises(RuntimeError, "missing fields",
                  lambda: list(transcribe(str(four_s), "base", device="cpu")))
    setup_fake(tmp, "badjson")
    expect_raises(RuntimeError, "malformed JSON",
                  lambda: list(transcribe(str(four_s), "base", device="cpu")))

    tone = (8000 * np.sin(np.arange(44433) / 10)).astype("<i2")
    src = write_wav(tmp / "tone_44k.wav", 44100, tone)
    decoded = tmp / "tone_16k.wav"
    transcriber._decode_to_wav(str(src), decoded)
    with wave.open(str(decoded)) as r:
        assert r.getnframes() == 16121, r.getnframes()

    # Audio delayed on the container timeline: decode must report the
    # offset so cues shift onto the video timeline instead of the audio
    # track's own clock, and transcribe must apply it (through the gate).
    delayed = write_delayed_video(tmp / "delayed.mp4")
    duration, offset = transcriber._decode_to_wav(str(delayed), tmp / "delayed.wav")
    assert abs(duration - 4.096) < 0.01, duration
    assert abs(offset - 1.936) < 0.01, offset
    setup_fake(tmp, "ok")
    assert list(transcribe(str(delayed), "base", device="cpu")) == [
        Segment(1.55 + 1.936, 2.35 + 1.936, "hello"),
        Segment(2.7 + 1.936, 3.35 + 1.936, "world"),
    ]

    novid = tmp / "video_only.mp4"
    write_video_only(novid)
    expect_raises(ValueError, "no audio stream",
                  lambda: transcriber._decode_to_wav(str(novid), tmp / "x.wav"))

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Serve)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    transcriber._GGML_MODEL_URL = f"http://127.0.0.1:{server.server_address[1]}/ggml-{{name}}.bin"
    dl = tmp / "dl"
    dl.mkdir()
    transcriber.MODELS_DIR = dl
    transcriber._ensure_model("full")
    assert (dl / "ggml-full.bin").read_bytes() == b"x" * 1000
    expect_raises((OSError, RuntimeError), "",
                  lambda: transcriber._ensure_model("short"))
    assert not (dl / "ggml-short.bin").exists()
    assert sorted(p.name for p in dl.iterdir()) == ["ggml-full.bin"], list(dl.iterdir())

    errors = []

    def fetch():
        try:
            transcriber._download(transcriber._GGML_MODEL_URL.format(name="race"), dl / "ggml-race.bin")
        except Exception as e:
            errors.append(e)

    racers = [threading.Thread(target=fetch) for _ in range(4)]
    for t in racers:
        t.start()
    for t in racers:
        t.join()
    assert not errors, errors
    assert (dl / "ggml-race.bin").read_bytes() == b"x" * 1000
    server.shutdown()

    # Stored results are only shown for the exact upload (name + content):
    # a same-name re-upload of different content must not re-display the
    # previous file's SRT without re-transcribing.
    a_v1, a_v2, b_v1 = b"v1-clip-bytes", b"v2-clip-bytes", b"b-clip-bytes"
    res = upload_state.make_result("clip.mp4", a_v1, "SRT-v1")
    assert upload_state.result_for_upload(res, "clip.mp4", a_v1) is res
    assert upload_state.result_for_upload(res, "clip.mp4", a_v2) is None
    assert upload_state.result_for_upload(res, "clip2.mp4", a_v1) is None
    assert upload_state.result_for_upload(None, "clip.mp4", a_v1) is None
    assert upload_state.result_for_upload(
        upload_state.make_result("clip.mp4", b_v1, "SRT-b"), "clip.mp4", b_v1) is not None

    # --- Device resolution: auto prefers a usable GPU, then CPU ---
    # The probe resolves the binary via _whisper_cli(), so the fake CLI
    # stands in for the real one: it either prints the `ggml_vulkan:`
    # device line (GPU), prints nothing (inconclusive probe), or sleeps
    # past the injected timeout (wedged probe).
    calls_file, argv_file = tmp / "calls", tmp / "argv"
    os.environ["FAKE_CALLS"] = str(calls_file)
    os.environ["FAKE_ARGV"] = str(argv_file)
    empty_path = tmp / "empty_path"
    empty_path.mkdir(exist_ok=True)
    vi_dir = tmp / "vi"
    vi_dir.mkdir(exist_ok=True)
    vi = vi_dir / "vulkaninfo"
    vi.write_text("#!/bin/sh\nexit 0\n")
    vi.chmod(0o755)
    old_path = os.environ.get("PATH", "")

    def reset_device():
        transcriber._resolved_device = transcriber._UNPROBED

    try:
        # auto + the binary reports a GPU -> device 0: exactly one probe,
        # and every pass receives --device 0.
        setup_fake(tmp, "gpu_ok")
        reset_device()
        assert transcriber._resolve_device("auto") == 0
        assert sum(1 for _ in open(calls_file)) == 1
        calls_file.unlink()
        argv_file.unlink()
        assert list(transcribe(str(four_s), "base", device="auto")) == [
            Segment(1.55, 2.35, "hello"), Segment(2.7, 3.35, "world")]
        argv = argv_file.read_text().splitlines()
        assert len(argv) == 3, argv
        assert all("--device 0" in line and "--no-gpu" not in line
                   for line in argv), argv

        # auto + no GPU anywhere (binary inconclusive, no vulkaninfo)
        # -> CPU: --no-gpu on every pass, visible log line. The "ok" fake
        # reports no `ggml_vulkan:` device line, so the binary probe is
        # inconclusive and the missing vulkaninfo decides: CPU.
        setup_fake(tmp, "ok")
        reset_device()
        os.environ["PATH"] = str(empty_path)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            assert transcriber._resolve_device("auto") is None
        assert "No GPU" in buf.getvalue(), buf.getvalue()
        argv_file.unlink(missing_ok=True)  # drop the probe's argv line
        assert list(transcribe(str(four_s), "base", device="auto")) == [
            Segment(1.55, 2.35, "hello"), Segment(2.7, 3.35, "world")]
        argv = argv_file.read_text().splitlines()
        assert len(argv) == 3, argv
        assert all("--no-gpu" in line for line in argv), argv

        # auto + binary inconclusive but vulkaninfo present -> GPU
        # (the fallback probe decides).
        setup_fake(tmp, "ok")
        reset_device()
        os.environ["PATH"] = str(vi_dir)
        assert transcriber._resolve_device("auto") == 0

        # wedged probe (sleeps past the injected timeout) -> no GPU, no hang.
        setup_fake(tmp, "probehang")
        reset_device()
        os.environ["PATH"] = str(empty_path)
        t0 = time.monotonic()
        assert transcriber._resolve_device("auto", timeout=0.5) is None
        assert time.monotonic() - t0 < 10

        # explicit vulkan without a GPU -> RuntimeError (existing contract).
        setup_fake(tmp, "nogpu")
        reset_device()
        expect_raises(RuntimeError, "no Vulkan device found",
                      lambda: transcriber._resolve_device("vulkan"))

        # cpu never probes.
        setup_fake(tmp, "ok")
        reset_device()
        calls_file.unlink(missing_ok=True)
        assert transcriber._resolve_device("cpu") is None
        assert not calls_file.exists()
        list(transcribe(str(four_s), "base", device="cpu"))
        assert sum(1 for _ in open(calls_file)) == 3
    finally:
        os.environ["PATH"] = old_path
        os.environ.pop("FAKE_CALLS", None)
        os.environ.pop("FAKE_ARGV", None)

    # Last test: the parent's locale must not affect decoding of whisper's
    # UTF-8 output (LC_ALL=C deployments used to raise UnicodeDecodeError
    # and kill a valid transcription mid-run). Note: setting LC_CTYPE in
    # process also switches this process' default text encoding to ASCII,
    # so this must stay the final check.
    setup_fake(tmp, "utf8")
    old_ctype = locale.setlocale(locale.LC_CTYPE, "C")
    try:
        segs = list(transcribe(str(four_s), "base", device="cpu"))
        assert segs == [Segment(1.5, 2.5, "สวัสดี โลก")], segs
    finally:
        locale.setlocale(locale.LC_CTYPE, old_ctype)

print("check ok")
