import io
import sys
from types import ModuleType, SimpleNamespace

import pytest
from PIL import Image

from src import config
from src.images import gemini_image


@pytest.mark.parametrize(
    ("name", "mime"),
    [("captura.webp", "image/webp"), ("FOTO.JPG", "image/jpeg"), ("a.jpeg", "image/jpeg"),
     ("doc.png", "image/png"), ("iphone.heic", "image/heic")],
)
def test_supported_formats_keep_their_bytes_and_real_mime(tmp_path, name, mime):
    path = tmp_path / name
    path.write_bytes(b"datos de la imagen")
    assert gemini_image(path) == (b"datos de la imagen", mime)


@pytest.mark.parametrize(("name", "fmt", "mode"), [("grafico.gif", "GIF", "P"), ("escaneo.bmp", "BMP", "RGB"),
                                                  ("escaneo.tiff", "TIFF", "CMYK")])
def test_unsupported_formats_are_converted_to_png(tmp_path, name, fmt, mode):
    path = tmp_path / name
    Image.new(mode, (4, 3)).save(path, format=fmt)
    data, mime = gemini_image(str(path))
    assert mime == "image/png"
    with Image.open(io.BytesIO(data)) as converted:
        assert converted.format == "PNG" and converted.size == (4, 3)


def test_extract_image_sends_the_real_mime_type(tmp_path, monkeypatch):
    sent = {}

    class Part:
        @staticmethod
        def from_bytes(data, mime_type):
            sent["mime"] = mime_type
            return "parte"

    class Client:
        def __init__(self, api_key):
            self.models = SimpleNamespace(generate_content=lambda model, contents: SimpleNamespace(
                text='{"doc_type": "factura", "raw_summary": "ok"}'))

    google = ModuleType("google")
    genai = ModuleType("google.genai")
    genai.Client = Client
    genai.types = SimpleNamespace(Part=Part)
    google.genai = genai
    monkeypatch.setitem(sys.modules, "google", google)
    monkeypatch.setitem(sys.modules, "google.genai", genai)
    monkeypatch.setitem(sys.modules, "google.genai.types", genai.types)
    monkeypatch.setattr(config, "GEMINI_API_KEY", "clave-de-prueba")

    from src.extract_gemini import extract_image

    path = tmp_path / "pegada.webp"
    Image.new("RGB", (2, 2)).save(path, format="WEBP")
    assert extract_image(path).doc_type == "factura"
    assert sent["mime"] == "image/webp"
