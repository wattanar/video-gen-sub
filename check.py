"""Sanity checks for the SRT writer and the transcriber. Run: make check

The transcriber checks use a fake whisper-cli and fake model files, so they
need no model download and no GPU.
"""
import http.server
import locale
import os
import pathlib
import signal
import sys
import tempfile
import threading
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
out = sys.argv[sys.argv.index("-of") + 1]
mode = os.environ["FAKE_MODE"]
if mode == "ok":
    print("[00:00:01.000 --> 00:00:02.000]   hello", flush=True)
    print("[00:00:03.000 --> 00:00:04.000]   world", flush=True)
    json.dump({"transcription": [
        {"offsets": {"from": 1000, "to": 2000}, "text": " hello "},
        {"offsets": {"from": 2500, "to": 3000}, "text": "   "},
        {"offsets": {"from": 3000, "to": 4000}, "text": "world"},
    ]}, open(out + ".json", "w"))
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


def setup_fake(tmp, mode):
    cli = tmp / "whisper-cli"
    cli.write_text(FAKE_CLI.replace("{python}", sys.executable))
    cli.chmod(0o755)
    models = tmp / "models"
    models.mkdir(exist_ok=True)
    for name in ("ggml-base.bin", transcriber.VAD_MODEL_NAME):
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
    assert list(transcribe(str(four_s), "base", device="cpu")) == [
        Segment(1.0, 2.0, "hello"),
        Segment(3.0, 4.0, "world"),
    ]
    fractions = []
    list(transcribe(str(four_s), "base", device="cpu", progress_callback=fractions.append))
    assert fractions == [0.5, 1.0], fractions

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
    assert segs == [Segment(1.0, 2.0, "hello world")], segs
    assert segments_to_srt(segs) == (
        "1\n"
        "00:00:01,000 --> 00:00:02,000\n"
        "hello world\n"
    )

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

    # Last test: the parent's locale must not affect decoding of whisper's
    # UTF-8 output (LC_ALL=C deployments used to raise UnicodeDecodeError
    # and kill a valid transcription mid-run). Note: setting LC_CTYPE in
    # process also switches this process' default text encoding to ASCII,
    # so this must stay the final check.
    setup_fake(tmp, "utf8")
    old_ctype = locale.setlocale(locale.LC_CTYPE, "C")
    try:
        segs = list(transcribe(str(four_s), "base", device="cpu"))
        assert segs == [Segment(1.0, 2.0, "สวัสดี โลก")], segs
    finally:
        locale.setlocale(locale.LC_CTYPE, old_ctype)

print("check ok")
