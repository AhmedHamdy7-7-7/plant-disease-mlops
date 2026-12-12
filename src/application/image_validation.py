from io import BytesIO
from pathlib import Path
import warnings

from PIL import Image, ImageOps

MAX_BYTES = 10 * 1024**2
TYPES = {".jpg": "JPEG", ".jpeg": "JPEG", ".png": "PNG"}


def decode(data, name):
    expected = TYPES.get(Path(name).suffix.lower())
    if not expected or not 0 < len(data) <= MAX_BYTES:
        raise ValueError("Choose a nonempty JPG, JPEG or PNG up to 10 MiB.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as img:
                if img.format != expected or getattr(img, "n_frames", 1) != 1:
                    raise ValueError("Use a single image with the correct file extension.")
                if min(img.size) < 32 or max(img.size) > 8192 or img.width*img.height > 16_000_000:
                    raise ValueError("Use 32–8192 pixels per side and at most 16 megapixels.")
                if img.mode not in ("RGB", "RGBA", "L", "LA", "P"):
                    raise ValueError("Unsupported color mode. Export an 8-bit RGB image.")
                img.verify()
            with Image.open(BytesIO(data), formats=("PNG", "JPEG")) as img:
                rgb = ImageOps.exif_transpose(img)
                if "A" in rgb.mode or "transparency" in rgb.info:
                    layer = rgb.convert("RGBA")
                    rgb = Image.alpha_composite(Image.new("RGBA", layer.size, "white"), layer)
                return rgb.convert("RGB")
    except (Image.DecompressionBombError, Image.DecompressionBombWarning, OSError,
            SyntaxError, EOFError, OverflowError) as err:
        raise ValueError("Image is damaged, oversized or unreadable. Try another file.") from err
