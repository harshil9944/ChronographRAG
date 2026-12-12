"""
Local image → text via Ollama vision models (llava, moondream, qwen2.5-vl, …).

Used by the layout parser to turn architecture diagrams into searchable text.
"""

from __future__ import annotations

import base64
import io
import os
import warnings
from functools import lru_cache

from PIL import Image

DEFAULT_VLM_MODEL = os.getenv("VLM_MODEL", "moondream")
DEFAULT_PROMPT = (
    "You are describing a figure from an enterprise architecture or compliance PDF. "
    "In 2-4 sentences, explain what the diagram shows: services, data flows, "
    "policies, databases, and any labels or arrows you can read. "
    "Be concrete. Do not invent details that are not visible."
)


def _image_to_png_bytes(image: Image.Image) -> bytes:
    rgb = image.convert("RGB")
    # Cap long edge so VLM calls stay fast/local
    max_side = int(os.getenv("VLM_MAX_SIDE", "1280"))
    w, h = rgb.size
    scale = min(1.0, max_side / max(w, h))
    if scale < 1.0:
        rgb = rgb.resize((max(1, int(w * scale)), max(1, int(h * scale))), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    rgb.save(buf, format="PNG")
    return buf.getvalue()


@lru_cache(maxsize=4)
def _client_for_host(host: str):
    import ollama

    return ollama.Client(host=host)


def _client():
    return _client_for_host(os.getenv("OLLAMA_HOST", "http://localhost:11434"))


def describe_image(
    image: Image.Image,
    *,
    model: str | None = None,
    prompt: str | None = None,
) -> str:
    """
    Run a local vision-language model and return a plain-text description.

    Requires Ollama running and a vision model pulled, e.g.:
        ollama pull moondream
        ollama pull llava
    """
    model_name = model or DEFAULT_VLM_MODEL
    user_prompt = prompt or DEFAULT_PROMPT
    png = _image_to_png_bytes(image)
    b64 = base64.b64encode(png).decode("ascii")

    client = _client()
    response = client.chat(
        model=model_name,
        messages=[
            {
                "role": "user",
                "content": user_prompt,
                "images": [b64],
            }
        ],
    )
    content = getattr(response, "message", None)
    if content is not None:
        text = getattr(content, "content", None) or ""
    elif isinstance(response, dict):
        text = (response.get("message") or {}).get("content") or ""
    else:
        text = str(response)

    text = " ".join(text.split()).strip()
    if not text:
        raise RuntimeError(f"VLM model {model_name!r} returned empty description")
    return text


def describe_image_safe(
    image: Image.Image,
    *,
    enable_vlm: bool,
    model: str | None = None,
) -> str:
    """Return a description, or empty text when vision is turned off."""
    if not enable_vlm:
        return ""
    w, h = image.size
    placeholder = f"Architectural/visual figure ({w}x{h}, mode={image.mode})"
    try:
        return describe_image(image, model=model)
    except Exception as exc:
        warnings.warn(
            f"VLM description failed ({type(exc).__name__}); storing a size placeholder",
            RuntimeWarning,
            stacklevel=2,
        )
        return placeholder
