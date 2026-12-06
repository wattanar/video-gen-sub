"""Streamlit UI: upload video -> download .srt.

Run:  streamlit run ui.py
"""
import io
import pathlib

import streamlit as st

from transcriber import MODEL_SIZES, segments_to_srt, transcribe
import upload_state

st.title("Video to SRT")

with st.sidebar:
    model_size = st.selectbox("Model", MODEL_SIZES, index=MODEL_SIZES.index("large-v3"))
    language = st.text_input("Language code (blank = auto-detect)", "")
    device = st.selectbox("Device", ["auto", "cpu", "vulkan"])
    translate = st.checkbox("Translate to English", value=True)

uploaded = st.file_uploader("Upload video",
                           type=["mp4", "mkv", "mov", "webm", "avi", "m4v"])

if uploaded is not None and st.button("Generate subtitles", type="primary"):
    buf = io.BytesIO(uploaded.getvalue())
    buf.name = uploaded.name
    bar = st.progress(0.0)

    def update(p):  # p: 0.0-1.0
        bar.progress(min(1.0, p), text=f"Transcribing {p * 100:.0f}%")

    try:
        with st.spinner("Transcribing ..."):
            segments = list(transcribe(buf, model_size=model_size,
                                       language=language or None,
                                       device=device,
                                       translate_to_english=translate,
                                       progress_callback=update))
    except (OSError, RuntimeError, ValueError) as e:
        st.session_state.pop("result", None)
        st.error(str(e))
    else:
        st.session_state["result"] = upload_state.make_result(
            uploaded.name, uploaded.getvalue(), segments_to_srt(segments))

result = (upload_state.result_for_upload(st.session_state.get("result"),
                                         uploaded.name, uploaded.getvalue())
          if uploaded is not None else None)
if result:
    if result["srt"]:
        st.code(result["srt"], language=None)
        st.download_button("Download .srt", result["srt"].encode("utf-8"),
                           file_name=f"{pathlib.Path(result['name']).stem}.srt",
                           mime="application/x-subrip")
    else:
        st.info("No speech found in this video.")
