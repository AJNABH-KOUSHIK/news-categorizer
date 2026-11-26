"""Text cleaning shared by training and inference."""
import html
import re

_URL = re.compile(r"https?://\S+|www\.\S+")
_TAG = re.compile(r"<[^>]+>")
_NON_TEXT = re.compile(r"[^a-z0-9$%&' ]+")
_ENTITY = re.compile(r"\b(?:quot|amp|lt|gt|nbsp)(?=;)")
_SPACES = re.compile(r"\s+")


def clean_text(text: str) -> str:
    """Lower-case, strip HTML/URLs/punctuation and collapse whitespace.

    AG News stores line breaks as a literal backslash, which we also remove.
    """
    if not isinstance(text, str):
        return ""
    text = html.unescape(text).replace("\\", " ")
    text = _ENTITY.sub(" ", text)  # AG News has broken entities like " quot;"
    text = _TAG.sub(" ", text)
    text = _URL.sub(" ", text)
    text = text.lower()
    text = _NON_TEXT.sub(" ", text)
    return _SPACES.sub(" ", text).strip()
