"""Build static/hero-flower.webp, the still picture shown beside the animated photo on the home page.

One angled line cuts the flower in half. The left half is the flower after the app's own
enhancement (the same code the Remaster action uses). The right half is a dulled, softened copy
so the difference is easy to see. Run it again whenever assets/flower.jpg changes:

    python tools/make_flower.py
"""
import sys
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from app import remaster_photo          # the app's own enhancement

SIZE = 520                              # the finished picture is square
ANGLE_SPREAD = 0.125                    # how far the line leans: 12.5 percent of the width at the top and bottom


def square_crop(img: Image.Image) -> Image.Image:
    """Keep the middle-lower part of the tall flower photo, where the flowers are."""
    width, height = img.size
    top = int(height * 0.34)
    return img.crop((0, top, width, top + width)).resize((SIZE, SIZE), Image.Resampling.LANCZOS)


def dull(img: Image.Image) -> Image.Image:
    """A flat, hazy, slightly soft version of the picture."""
    img = ImageEnhance.Color(img).enhance(0.45)
    img = ImageEnhance.Contrast(img).enhance(0.78)
    img = ImageEnhance.Brightness(img).enhance(0.94)
    img = img.filter(ImageFilter.GaussianBlur(1.6))
    haze = Image.new("RGB", img.size, (150, 150, 150))
    return Image.blend(img, haze, 0.14)


def left_mask(size: int) -> Image.Image:
    """White on the left of the angled line. Drawn large, then shrunk, for a smooth edge."""
    big = size * 4
    lean = int(big * ANGLE_SPREAD)
    mask = Image.new("L", (big, big), 0)
    ImageDraw.Draw(mask).polygon([(0, 0), (big // 2 + lean, 0), (big // 2 - lean, big), (0, big)], fill=255)
    return mask.resize((size, size), Image.Resampling.LANCZOS)


def main() -> None:
    source = square_crop(Image.open(ROOT / "assets" / "flower.jpg").convert("RGB"))
    enhanced = remaster_photo(source, 1)
    merged = Image.composite(enhanced, dull(source), left_mask(SIZE))
    draw = ImageDraw.Draw(merged)
    lean = int(SIZE * ANGLE_SPREAD)
    draw.line([(SIZE // 2 + lean, -4), (SIZE // 2 - lean, SIZE + 4)], fill=(255, 255, 255), width=4)
    out = ROOT / "static" / "hero-flower.webp"
    out.parent.mkdir(exist_ok=True)
    merged.save(out, format="WEBP", quality=86, method=6)
    print("Saved:", out.name, out.stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
