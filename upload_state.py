"""Result-cache keying for the Streamlit UI (pure, no streamlit import).

A stored SRT result is only shown for the upload it was generated from.
Streamlit's `UploadedFile.file_id` is just the file *name*, so keying by
it alone meant a re-uploaded video with the same name silently re-displayed
(and could be downloaded as) the previous file's SRT without
re-transcribing. The identity here is (name, sha256 of the full content).
"""
import hashlib


def upload_digest(data: bytes) -> str:
    """Content identity of an uploaded file (full sha256)."""
    return hashlib.sha256(data).hexdigest()


def make_result(name: str, data: bytes, srt: str) -> dict:
    """Record a generated SRT for the given upload."""
    return {"name": name, "digest": upload_digest(data), "srt": srt}


def result_for_upload(result: dict | None, name: str, data: bytes) -> dict | None:
    """Return the stored result if it was generated from exactly this upload
    (same name and same content), else None."""
    if result is None:
        return None
    return result if result.get("name") == name \
        and result.get("digest") == upload_digest(data) else None
