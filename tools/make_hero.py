"""Build the small hero pictures in static/ from the larger originals in assets/.

The home page shows the example photo and its cutout at about 250 pixels wide, so 520 pixels
is plenty for sharp screens. Smaller files load faster. Run it again if assets/demo.jpg or
assets/demo_cutout.png change:

    python tools/make_hero.py
"""
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
SIZE = 520


def main() -> None:
    out = ROOT / "static"
    out.mkdir(exist_ok=True)
    photo = Image.open(ROOT / "assets" / "demo.jpg").convert("RGB").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    cutout = Image.open(ROOT / "assets" / "demo_cutout.png").convert("RGBA").resize((SIZE, SIZE), Image.Resampling.LANCZOS)
    photo.save(out / "hero-photo.jpg", quality=82, optimize=True, progressive=True)
    cutout.save(out / "hero-cutout.webp", format="WEBP", quality=88, method=6)
    for name in ("hero-photo.jpg", "hero-cutout.webp"):
        print("Saved:", name, (out / name).stat().st_size // 1024, "KB")


if __name__ == "__main__":
    main()
