"""Imagen -> (bytes, tipo MIME) para enviarla a Gemini."""
from __future__ import annotations

import io
from pathlib import Path

# Formatos de imagen que Gemini acepta tal cual.
_GEMINI_MIME = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
}
# Modos que PNG puede guardar sin convertir (CMYK, YCbCr... no).
_PNG_MODES = {"1", "L", "LA", "I", "P", "RGB", "RGBA"}


def gemini_image(image_path: str | Path) -> tuple[bytes, str]:
    """Bytes de la imagen y su tipo MIME real.

    Todo lo que no terminaba en .png se enviaba como image/jpeg: una captura
    pegada en la demo (Gradio la guarda como .webp) llegaba a Gemini etiquetada
    como JPEG, y un .gif, .bmp o .tiff, formatos que la API no admite, ni
    siquiera tenía arreglo. Los admitidos se envían con su tipo; el resto se
    convierte a PNG (el primer fotograma, si es animado).
    """
    path = Path(image_path)
    mime = _GEMINI_MIME.get(path.suffix.lower())
    if mime is not None:
        return path.read_bytes(), mime

    from PIL import Image

    with Image.open(path) as image:
        frame = image if image.mode in _PNG_MODES else image.convert("RGB")
        buffer = io.BytesIO()
        frame.save(buffer, format="PNG")
    return buffer.getvalue(), "image/png"
