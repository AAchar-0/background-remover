"""
A2A BG.Remove
=============
A single-file Streamlit app that removes the background from any photo, protects
what should stay (for example trousers), follows plain-language instructions such
as "remove the chair", enhances the result and exports a true transparent PNG.

Run it with:  streamlit run app.py

File layout (top to bottom):
    1. Imports and constants (links, models, palette, limits)
    2. Image helpers (open, normalize, resize, enhance, save)
    3. Smart cutout (keeps what should stay, follows the written instruction)
    4. Page styling (CSS) and small HTML builders
    5. The browser-side widgets (photo box, options, background picker, page script)
    6. The page itself: render_app() and main()

Streamlit re-runs this file from top to bottom on every interaction, so state that
must survive (the chosen photo, the result) is kept in st.session_state.
"""

# Lets us write type hints such as `bytes | None` on older Python versions.
from __future__ import annotations

import base64
import ctypes
import gc
import hashlib
import io
import json
import logging
import os
import re
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from concurrent.futures import TimeoutError as FutureTimeout
import urllib.error
import urllib.request
from datetime import datetime
from functools import lru_cache
from html import escape
from pathlib import Path
from urllib.parse import quote

import numpy as np
import streamlit as st
import streamlit.components.v1 as components
from PIL import (
    Image,
    ImageCms,
    ImageDraw,
    ImageEnhance,
    ImageFile,
    ImageFilter,
    ImageOps,
    UnidentifiedImageError,
)

# ---------------------------------------------------------------------------
# 1. Constants
# ---------------------------------------------------------------------------
OWNER_NAME = "Anade A\u2019Acharo"
PORTFOLIO_URL = "https://aachar-0.github.io/"
LINKEDIN_URL = "https://www.linkedin.com/in/anade-archyphilus-acharo-9b83a5324/"
SOURCE_CODE_URL = "https://github.com/AAchar-0/background-remover"
LIVE_URL = "https://anade-background-remover.streamlit.app"

# Colours for both themes. Everything on the page reads these, so changing a value
# here changes the whole app. Light is used by default; dark follows the device.
LIGHT = {"bg": "#f6f7f9", "surface": "#ffffff", "text": "#14181f", "muted": "#5b6472",
         "border": "#d3d8e0", "accent": "#0f766e", "accent-ink": "#ffffff",
         "tag-bg": "#d6e6ff", "tag-ink": "#1d4380"}
DARK = {"bg": "#0f1216", "surface": "#171b21", "text": "#e8ebf0", "muted": "#9aa4b2",
        "border": "#2a3039", "accent": "#2dd4bf", "accent-ink": "#06201d",
        "tag-bg": "#223a5e", "tag-ink": "#b9d4ff"}

# A dict maps a friendly label to the real rembg model name.
MODELS = {
    "Balanced detail (recommended)": "isnet-general-use",
    "Standard": "u2net",
    "People and portraits": "u2net_human_seg",
    "Fast and light": "u2netp",
    "Highest quality (slow, large download)": "birefnet-general",
}

# Instead of rejecting big pictures, the app quietly works at a safe size.
PREVIEW_SIDE = 1100        # longest side (pixels) of the on-screen previews
AI_SIDE = 1024             # longest side (pixels) of the copy sent for analysis
INSTRUCTION_MAX = 300      # longest accepted written instruction (characters)
ALPHA_FLOOR = 32           # opacity below this (out of 255) is treated as empty

APP_DIR = Path(__file__).resolve().parent
DEMO_PHOTO = APP_DIR / "assets" / "demo.jpg"
DEMO_CUTOUT = APP_DIR / "assets" / "demo_cutout.png"
STATIC_DIR = APP_DIR / "static"   # small hero pictures, served as files (made by tools/make_hero.py and tools/make_flower.py)
HERO_FILES = {"photo": "hero-photo.jpg", "cutout": "hero-cutout.webp", "flower": "hero-flower.webp"}
HERO_SIZE = (520, 520)
AI_TIME_LIMIT = 25   # seconds to wait for the online analysis before using the standard cutout
REMASTER_LABEL = "Remaster"   # one word for the enhance-and-upscale-only action; change it here


def detect_low_memory() -> bool:
    """True on small servers (such as Streamlit Community Cloud), where memory runs out quickly.

    Set the environment variable LOW_MEMORY to 0 or 1 to force the answer."""
    forced = os.environ.get("LOW_MEMORY")
    if forced in ("0", "1"):
        return forced == "1"
    if APP_DIR.as_posix().startswith("/mount/src"):          # where Community Cloud keeps the app
        return True
    for path in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
        try:
            raw = Path(path).read_text().strip()
            if raw.isdigit() and int(raw) < 3 * 1024 ** 3:    # a container limited to under 3 GB
                return True
        except OSError:
            pass
    return False


# Small servers get a lighter model and smaller working sizes so the app stays inside its limits.
LOW_MEMORY = detect_low_memory()
# silueta is u2net pruned to 43 MB: near-u2net quality, much faster to load and to run.
# isnet-general-use (170 MB, 1024 px input) is sharper but slower. It is no longer offered in the page.
DEFAULT_MODEL = os.environ.get("BG_MODEL") or "silueta"
DETAIL_MODEL = "isnet-general-use"
MAX_WORK_SIDE = 1600                              # longest side (pixels) the cutout is worked at
OUTPUT_MAX_SIDE = 3200 if LOW_MEMORY else 4096    # longest side (pixels) after upscaling

# A model file kept in the repository (anywhere under models/) is used instead of being downloaded,
# which removes the long wait the first time a cold server runs.
MODEL_DIR = APP_DIR / "models"
if MODEL_DIR.is_dir() and any(MODEL_DIR.rglob("*.onnx")):   # rglob: newer rembg stores models in sub-folders
    os.environ.setdefault("U2NET_HOME", str(MODEL_DIR))

# Pillow warns above 100 million pixels and refuses above 200 million. Normal photos
# are far below this. The limit stops a tiny crafted file from using all the memory.
Image.MAX_IMAGE_PIXELS = 100_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = True  # accept files that are cut off at the end

# iPhone HEIC (High Efficiency Image Container) support is optional.
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass  # the app still works, HEIC files will just show a readable error


class ImageReadError(Exception):
    """Raised when a file cannot be turned into a usable picture."""


LOG = logging.getLogger("a2a")   # details go to the server log, never to the page


class AIUnavailable(Exception):
    """Raised when the smart-cutout service cannot be used right now."""


# ---------------------------------------------------------------------------
# 2. Image helpers
# ---------------------------------------------------------------------------
def open_image(data: bytes) -> Image.Image:
    """Decode raw file bytes into a Pillow image, or raise ImageReadError."""
    if not data:
        raise ImageReadError("The file is empty. Please choose a different photo.")
    try:
        img = Image.open(io.BytesIO(data))
        if img.format == "JPEG":
            # Let the JPEG decoder shrink huge photos while reading, which saves memory.
            img.draft("RGB", (MAX_WORK_SIDE, MAX_WORK_SIDE))
        img.load()                           # force a full decode so damage shows up now
    except Image.DecompressionBombError as exc:
        raise ImageReadError(
            "This picture has more than 200 million pixels, which is too large to process safely. "
            "Please resize it and try again."
        ) from exc
    except (UnidentifiedImageError, OSError, SyntaxError, ValueError, EOFError) as exc:
        raise ImageReadError(
            "This file could not be read as a picture. It may be damaged or saved in an "
            "unsupported format. Try exporting it again as a JPG or PNG and upload it again."
        ) from exc
    return img


def _scale_to_8bit(img: Image.Image) -> Image.Image:
    """Turn 16-bit or floating-point grayscale into normal 8-bit grayscale."""
    arr = np.asarray(img, dtype="float64")
    peak = float(arr.max()) if arr.size else 1.0
    peak = peak if peak > 0 else 1.0
    if peak > 255.0 or peak <= 1.0:
        arr = arr * (255.0 / peak)
    return Image.fromarray(np.clip(arr, 0, 255).astype("uint8"))


def _to_srgb(img: Image.Image) -> Image.Image:
    """Convert RGB or CMYK to standard sRGB, honouring an embedded colour profile."""
    profile = img.info.get("icc_profile")
    if profile and img.mode in ("RGB", "CMYK"):
        try:
            source = ImageCms.ImageCmsProfile(io.BytesIO(profile))
            target = ImageCms.createProfile("sRGB")
            return ImageCms.profileToProfile(img, source, target, outputMode="RGB")
        except (ImageCms.PyCMSError, OSError, ValueError):
            pass
    return img.convert("RGB")


def normalize(img: Image.Image) -> Image.Image:
    """Return a plain 8-bit RGB picture that is upright and in a safe colour mode."""
    img = ImageOps.exif_transpose(img)   # rotate/flip according to the camera's tag
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        img = _scale_to_8bit(img)
    has_alpha = img.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        rgba = img.convert("RGBA")
        base = Image.new("RGB", rgba.size, (255, 255, 255))
        base.paste(rgba, mask=rgba.getchannel("A"))
        return base
    return _to_srgb(img)


def cap_long_side(img: Image.Image, max_side: int) -> Image.Image:
    """Shrink a picture only if its longest side is bigger than max_side."""
    width, height = img.size
    longest = max(width, height)
    if longest <= max_side:
        return img
    ratio = max_side / longest
    new_size = (max(1, round(width * ratio)), max(1, round(height * ratio)))
    return img.resize(new_size, Image.Resampling.LANCZOS)


def make_preview(img: Image.Image, max_side: int = PREVIEW_SIDE) -> Image.Image:
    """A smaller copy used for display so the page stays quick."""
    small = img.copy()
    small.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return small


def to_png_bytes(img: Image.Image) -> bytes:
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", compress_level=4)   # level 4 is much faster than 6, files are only slightly bigger
    return buffer.getvalue()


def image_uri(img: Image.Image) -> str:
    """A compact data URI for on-screen previews: WebP keeps transparency at a fraction of PNG's size."""
    try:
        buffer = io.BytesIO()
        img.save(buffer, format="WEBP", lossless=True, quality=70, method=2)
        return data_uri(buffer.getvalue(), "image/webp")
    except (OSError, ValueError, KeyError):
        return data_uri(to_png_bytes(img), "image/png")


def to_jpeg_bytes(img: Image.Image, quality: int = 90) -> bytes:
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=quality)
    return buffer.getvalue()


def data_uri(raw: bytes, mime: str) -> str:
    """Embed image bytes directly inside HTML so no temporary files are needed."""
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


def _box(values: np.ndarray, radius: int) -> np.ndarray:
    import cv2

    return cv2.boxFilter(values, -1, (2 * radius + 1, 2 * radius + 1), normalize=True,
                         borderType=cv2.BORDER_REPLICATE)


def guided_filter(guide: np.ndarray, source: np.ndarray, radius: int, eps: float, step: int = 1) -> np.ndarray:
    """Make `source` follow the edges of `guide` (He, Sun and Tang's guided filter).

    Used to snap a soft, low-resolution mask onto the real edges of the picture. With step above 1 the
    heavy part runs on a reduced grid (the "fast guided filter"), which is several times quicker."""
    import cv2

    height, width = guide.shape
    if step > 1:
        small = (max(2, width // step), max(2, height // step))
        g = cv2.resize(guide, small, interpolation=cv2.INTER_AREA)
        p = cv2.resize(source, small, interpolation=cv2.INTER_AREA)
        radius = max(1, radius // step)
    else:
        g, p = guide, source
    mean_g, mean_p = _box(g, radius), _box(p, radius)
    cov = _box(g * p, radius) - mean_g * mean_p
    var = _box(g * g, radius) - mean_g * mean_g
    a = cov / (var + eps)
    b = mean_p - a * mean_g
    mean_a, mean_b = _box(a, radius), _box(b, radius)
    if step > 1:
        mean_a = cv2.resize(mean_a, (width, height), interpolation=cv2.INTER_LINEAR)
        mean_b = cv2.resize(mean_b, (width, height), interpolation=cv2.INTER_LINEAR)
    return mean_a * guide + mean_b


def refine_alpha(rgb: Image.Image, alpha: Image.Image, fine: bool = False) -> Image.Image:
    """Sharpen the edge of the mask so it follows the true outline, with no haze.

    Only a narrow band around the edge is changed. Everything clearly inside or outside keeps
    its value, so nothing can leak into the rest of the picture. The guide is stretched first, so a
    dim or low-contrast photo still gives clear edges."""
    try:
        import cv2

        a = np.asarray(alpha, np.float32) / 255.0
        if min(a.shape) < 12:
            return alpha
        img = np.asarray(rgb, np.float32) / 255.0
        radius = max(2, int(max(rgb.size) * (0.002 if fine else 0.005)))
        eps = 2e-5 if fine else 3e-4
        step = max(1, min(4, max(rgb.size) // 500))          # reduced grid for big pictures
        step = max(1, step // 2) if fine else step           # the fine pass keeps more resolution
        refined = np.zeros_like(a)
        for c in range(3):
            low, high = np.percentile(img[..., c][::2, ::2], (1, 99))
            guide = np.clip((img[..., c] - low) / max(float(high - low), 0.08), 0.0, 1.0)
            refined += guided_filter(guide, a, radius, eps, step) / 3.0
        refined = np.clip(refined, 0.0, 1.0)
        refined = refined * refined * (3.0 - 2.0 * refined)       # S-curve: haze snaps to 0 or 1
        solid = (a > 0.5).astype(np.uint8)
        grow = 2 * radius + 2
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow + 1, 2 * grow + 1))
        band = (cv2.dilate(solid, kernel) - cv2.erode(solid, kernel)) > 0
        out = np.where(band, refined, a)
        return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
    except Exception:
        return alpha          # refining is a bonus, never a reason to fail


def condition_alpha(alpha: Image.Image) -> Image.Image:
    """Remove haze and smudges from a soft model mask.

    Models leave faint values in the background and semi-transparent patches inside the subject.
    Faint values are cleared, soft areas wider than a strand of hair far from the subject are cleared,
    and the deep inside of the subject is made fully solid. Soft values right at the edge are kept for
    the refinement. The shape tests run on a reduced grid because they only decide where haze is."""
    try:
        import cv2

        a = np.asarray(alpha, np.float32) / 255.0
        a[a < 0.06] = 0.0
        height, width = a.shape
        radius = max(2, int(max(width, height) * 0.01))
        f = max(1, radius // 2)                                      # reduction factor for the shape tests
        small = (max(2, width // f), max(2, height // f))
        r = max(1, radius // f)
        ring = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))

        def shrink(mask: np.ndarray) -> np.ndarray:                   # a coarse copy of a yes/no mask
            return (cv2.resize(mask.astype(np.float32), small, interpolation=cv2.INTER_AREA) > 0.5).astype(np.uint8)

        def grow(mask: np.ndarray) -> np.ndarray:                     # back to full size
            return cv2.resize(mask, (width, height), interpolation=cv2.INTER_NEAREST) > 0

        solid = shrink(a > 0.5)
        if solid.any():
            near = grow(cv2.dilate(solid, ring))
            # Haze is a soft area wider than a strand of hair. Thin faint structures are kept.
            faint = (cv2.resize((a > 0).astype(np.float32), small, interpolation=cv2.INTER_AREA) > 0.25).astype(np.uint8)
            wide = grow(cv2.morphologyEx(faint, cv2.MORPH_OPEN, ring))
            a[wide & ~near] = 0.0
            inner = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * 3 * r + 1,) * 2)
            a[grow(cv2.erode(solid, inner)) & (a > 0.5)] = 1.0       # the deep inside is fully opaque
        return Image.fromarray((np.clip(a, 0, 1) * 255 + 0.5).astype(np.uint8))
    except Exception:
        return alpha


def auto_exposure(rgb: Image.Image, alpha: Image.Image) -> tuple[Image.Image, bool]:
    """Lift a clearly dim subject towards normal brightness. Returns the picture and whether it was dim."""
    luminance = np.asarray(rgb.convert("L"), np.float32) / 255.0
    subject = luminance[np.asarray(alpha) > 230]
    if subject.size < 100:
        return rgb, False
    median = float(np.median(subject))
    if median >= 0.30:
        return rgb, False
    gamma = max(0.62, float(np.log(0.38) / np.log(max(median, 0.02))))
    table = [int(255 * (i / 255.0) ** gamma + 0.5) for i in range(256)]
    return rgb.point(table * 3), True


def estimate_foreground(rgb: Image.Image, alpha: Image.Image) -> Image.Image:
    """Work out the true colour of the subject right up to its edge (Blur-Fusion, Forte and Pitie).

    Edge pixels of a photo are a mix of subject and old background. This replaces the mix with the
    subject's own colour, which is what removes the light or coloured outline seen on dark backgrounds."""
    try:
        import cv2

        img = np.asarray(rgb, np.float32) / 255.0
        a2 = np.asarray(alpha, np.float32) / 255.0
        a3 = a2[..., None]

        def fuse(fore: np.ndarray, back: np.ndarray, size: int):
            kernel = (size, size)
            blur_a = cv2.blur(a2, kernel)[..., None]
            blur_f = cv2.blur(fore * a3, kernel) / (blur_a + 1e-5)
            blur_b = cv2.blur(back * (1.0 - a3), kernel) / ((1.0 - blur_a) + 1e-5)
            result = blur_f + a3 * (img - a3 * blur_f - (1.0 - a3) * blur_b)
            return np.clip(result, 0.0, 1.0), blur_b

        longest = max(rgb.size)
        fore, back = fuse(img, img, max(15, int(longest * 0.056)))
        fore, _ = fuse(fore, back, max(3, int(longest * 0.005)))
        return Image.fromarray((fore * 255 + 0.5).astype(np.uint8))
    except Exception:
        return rgb


def carve_gaps(rgb: Image.Image, alpha: Image.Image) -> Image.Image:
    """Clear the background that shows through gaps inside the subject (between leaves, hair, wires).

    A model works at low resolution, so gaps smaller than a few pixels are filled in. This looks at the
    colours: a pixel inside the mask that matches the colours of the real background, and not the
    colours of the subject, is made transparent. If the subject and the background share colours,
    nothing is changed, so a blue shirt in front of a blue sky is never carved away."""
    try:
        import cv2

        img = np.asarray(rgb, np.float32)
        a = np.asarray(alpha, np.float32) / 255.0
        height, width = a.shape
        sure_bg = cv2.erode((a < 0.05).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        sure_fg = cv2.erode((a > 0.95).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        if sure_bg.sum() < 800 or sure_fg.sum() < 800:
            return alpha
        rng = np.random.RandomState(1)

        def palette(mask: np.ndarray, clusters: int) -> np.ndarray:
            ys, xs = np.nonzero(mask)
            pick = rng.choice(len(ys), size=min(6000, len(ys)), replace=False)
            samples = img[ys[pick], xs[pick]].astype(np.float32)
            criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 12, 1.0)
            _, labels, centres = cv2.kmeans(samples, clusters, None, criteria, 2, cv2.KMEANS_PP_CENTERS)
            counts = np.bincount(labels.ravel(), minlength=clusters)
            return centres[counts >= 0.01 * len(samples)]          # ignore tiny clusters

        back, fore = palette(sure_bg, 8), palette(sure_fg, 10)
        gap = np.sqrt(((back[:, None, :] - fore[None, :, :]) ** 2).sum(axis=2)).min()
        if gap < 45.0:
            return alpha                                            # colours overlap: too risky to carve
        inside = cv2.dilate((a > 0.5).astype(np.uint8), np.ones((3, 3), np.uint8)) > 0
        ys, xs = np.nonzero(inside & (a > 0.02))
        pixels = img[ys, xs]
        d_bg = np.sqrt(((pixels[:, None, :] - back[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        d_fg = np.sqrt(((pixels[:, None, :] - fore[None, :, :]) ** 2).sum(axis=2)).min(axis=1)
        # Carve a pixel only if it is clearly closer to the background colours than to the subject's.
        weight = np.clip((d_fg / (d_bg + 1e-3) - 1.8) / 1.0, 0.0, 1.0) * (d_bg < 50.0)
        out = a.copy()
        out[ys, xs] = a[ys, xs] * (1.0 - weight)
        return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))
    except Exception:
        return alpha


def existing_alpha(img: Image.Image) -> Image.Image | None:
    """The picture's own transparency (as an RGBA image), if it really has some."""
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    if not has_alpha:
        return None
    rgba = ImageOps.exif_transpose(img).convert("RGBA")
    if float((np.asarray(rgba.getchannel("A")) < 250).mean()) < 0.005:
        return None           # an alpha channel that is fully opaque is not real transparency
    return rgba


def detect_flat_background(rgb: Image.Image) -> tuple[int, int, int] | None:
    """Return the background colour if this is a flat graphic (logo, icon, screenshot), else None.

    A flat graphic has an even border and only a handful of colours. A photo never does, so photos
    are left to the model."""
    import cv2

    small = make_preview(rgb, 400)
    arr = np.asarray(small)
    edge = max(2, int(min(arr.shape[:2]) * 0.02))
    border = np.concatenate([arr[:edge].reshape(-1, 3), arr[-edge:].reshape(-1, 3),
                             arr[:, :edge].reshape(-1, 3), arr[:, -edge:].reshape(-1, 3)]).astype(np.int32)
    colour = np.median(border, axis=0)
    if float((np.abs(border - colour).max(axis=1) < 18).mean()) < 0.93:
        return None
    quantised = (arr >> 4).astype(np.int32)
    codes = quantised[..., 0] * 256 + quantised[..., 1] * 16 + quantised[..., 2]
    counts = np.bincount(codes.ravel(), minlength=4096)
    busy_bins = int((counts >= 0.0002 * codes.size).sum())          # colours that matter
    if busy_bins > 70 or float(np.sort(counts)[-14:].sum()) / codes.size < 0.82:
        return None
    # A real graphic has a subject that clearly differs from its background. A dim or low-contrast
    # photo also has few colours, but its subject is close to the background colour, so it is left to the model.
    distance = np.sqrt(((arr.astype(np.float32) - colour.astype(np.float32)) ** 2).sum(axis=2))
    subject = distance > 40
    if float(subject.mean()) < 0.03 or float(np.median(distance[subject])) < 80:
        return None
    solid = cv2.morphologyEx(subject.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    if float(solid.sum()) < 0.6 * float(subject.sum()):       # scattered noise pixels are not a subject
        return None
    return tuple(int(v) for v in colour)


def key_out_flat_background(rgb: Image.Image, background: tuple[int, int, int]) -> tuple[Image.Image, Image.Image]:
    """Remove a flat background everywhere, including the enclosed holes inside shapes.

    The distance of each pixel from the background colour gives its transparency, and the background
    is un-mixed from soft edges, so edges stay clean on any new background."""
    import cv2

    colour = np.asarray(rgb, np.float32)
    back = np.array(background, np.float32)
    distance = np.sqrt(((colour - back) ** 2).sum(axis=2))
    size = max(3, int(max(rgb.size) * 0.004)) | 1
    nearest = cv2.dilate(distance, np.ones((size, size), np.uint8))   # how far the pure subject colour is
    alpha = np.clip((distance - 12.0) / np.maximum(nearest - 12.0, 1.0), 0.0, 1.0)
    alpha[nearest < 45.0] = 0.0                                       # only noise near the background colour
    safe = np.maximum(alpha, 0.2)[..., None]
    fore = np.clip(back + (colour - back) / safe, 0, 255)             # C = a*F + (1-a)*B  solved for F
    fore = np.where(alpha[..., None] >= 0.999, colour, fore)
    return (Image.fromarray((alpha * 255 + 0.5).astype(np.uint8)),
            Image.fromarray(fore.astype(np.uint8)))


def clean_alpha(alpha: Image.Image, fill_holes: bool = True) -> Image.Image:
    """Remove tiny stray specks and (optionally) fill tiny pin-holes so the cutout looks clean.

    A speck is a separate piece far smaller than the main subject, so a small subject in a big
    picture is never deleted."""
    try:
        import cv2

        a = np.asarray(alpha)
        solid = (a > 127).astype(np.uint8)
        total = solid.size
        count, labels, stats, _ = cv2.connectedComponentsWithStats(solid, connectivity=8)
        if count < 2:
            return alpha
        areas = stats[1:, cv2.CC_STAT_AREA]
        limit = max(4, min(0.0008 * total, 0.02 * float(areas.max())))
        big = np.zeros(count, bool)
        big[1:] = areas >= limit
        specks = (solid == 1) & (~big[labels])
        out = a.astype(np.float32)
        if specks.any():
            grown = cv2.dilate(specks.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            out[grown & (a < 255)] = 0
            out[specks] = 0
        if fill_holes:
            inverse = (1 - solid).astype(np.uint8)
            count2, labels2, stats2, _ = cv2.connectedComponentsWithStats(inverse, connectivity=4)
            small = np.zeros(count2, bool)
            small[1:] = stats2[1:, cv2.CC_STAT_AREA] < max(3, int(total * 0.0003))
            for edge_label in set(labels2[0, :]) | set(labels2[-1, :]) | set(labels2[:, 0]) | set(labels2[:, -1]):
                small[edge_label] = False                  # a region touching the border is real background
            out[small[labels2] & (inverse == 1)] = 255     # tiny pin-holes inside the subject
        return Image.fromarray(np.clip(out, 0, 255).astype(np.uint8))
    except Exception:
        return alpha


def finish_cutout(rgb: Image.Image, alpha: Image.Image, upscale: int, enhance: bool,
                  trim_edges: bool, refine_edges: bool = False, mode: str = "photo") -> Image.Image:
    """Refine the edge, clean the edge colours, upscale, enhance and merge colour and transparency.

    mode "photo": a model made the mask, so it is snapped to the real edges and the colours are cleaned.
    mode "flat" or "own": the mask is already exact (a flat graphic or a picture with its own
    transparency), so it is only upscaled."""
    photo = mode == "photo"
    if photo and trim_edges:
        alpha = refine_alpha(rgb, alpha)
        if refine_edges:
            alpha = refine_alpha(rgb, alpha, fine=True)           # a second, finer pass for hair and fur
    if photo:
        rgb = estimate_foreground(rgb, alpha)
    dim = False
    if enhance and photo:
        rgb, dim = auto_exposure(rgb, alpha)
    width, height = rgb.size
    scale = 1.0
    if upscale > 1:
        scale = min(float(upscale), OUTPUT_MAX_SIDE / max(width, height))
    if scale > 1.01:
        new_size = (round(width * scale), round(height * scale))
        rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        alpha = alpha.resize(new_size, Image.Resampling.BICUBIC if photo else Image.Resampling.LANCZOS)
    if enhance and photo:
        radius = 1.0 + 0.5 * max(scale - 1.0, 0.0)
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=radius, percent=40 if dim else 80, threshold=2))
        rgb = ImageEnhance.Contrast(rgb).enhance(1.04)
        rgb = ImageEnhance.Color(rgb).enhance(1.05)
    # A lambda is a tiny one-line function: drop faint specks, fill nearly solid areas.
    alpha = alpha.point(lambda v: 0 if v < ALPHA_FLOOR else (255 if v > 249 else v))
    result = rgb.convert("RGBA")
    result.putalpha(alpha)
    return result


@st.cache_data(show_spinner=False, max_entries=4)
def make_input_preview(data: bytes) -> tuple[str, int, int]:
    """A small upright JPEG (data URI) of the chosen photo, with its width and height."""
    img = make_preview(normalize(open_image(data)), 900)
    return data_uri(to_jpeg_bytes(img, 82), "image/jpeg"), img.size[0], img.size[1]


@st.cache_data(show_spinner=False, max_entries=4)
def make_background_preview(data: bytes) -> str:
    """A small JPEG (as a data URI) of a background picture the user browsed for."""
    img = make_preview(normalize(open_image(data)), 1200)
    return data_uri(to_jpeg_bytes(img, 82), "image/jpeg")


# ---------------------------------------------------------------------------
# 3. Smart cutout
# ---------------------------------------------------------------------------
# The background-removal model decides what is "background" by looking at the whole
# photo. It sometimes drops things that belong to the subject (dark trousers, a bag).
# Smart cutout adds a second opinion that understands the picture and can follow
# a written instruction, then combines it with the model's fine edges.
@st.cache_resource(show_spinner=False)
def model_store() -> dict:
    """Holds the loaded models and starts loading the default one in the background.

    Loading a model takes several seconds. Starting it as soon as the page opens means it is
    usually ready by the time someone presses Remove background."""
    store = {"lock": threading.Lock(), "sessions": {}}

    def warm() -> None:
        try:
            load_session(store, DEFAULT_MODEL)
        except Exception:
            pass   # the first real request tries again and shows a proper message

    threading.Thread(target=warm, daemon=True).start()
    return store


def usable_cpus() -> int:
    """How many CPU cores this process may really use. os.cpu_count() reports the whole host,
    but a hosted container is limited to a share of it. Asking for more threads than that makes
    the model slower, not faster."""
    try:
        count = len(os.sched_getaffinity(0))
    except AttributeError:
        count = os.cpu_count() or 1
    for quota_file, period_file in (("/sys/fs/cgroup/cpu.max", None),
                                    ("/sys/fs/cgroup/cpu/cpu.cfs_quota_us", "/sys/fs/cgroup/cpu/cpu.cfs_period_us")):
        try:
            if period_file is None:
                quota, period = Path(quota_file).read_text().split()[:2]
            else:
                quota, period = Path(quota_file).read_text().strip(), Path(period_file).read_text().strip()
            if quota not in ("max", "-1") and int(quota) > 0:
                count = min(count, max(1, -(-int(quota) // int(period))))     # round up
        except (OSError, ValueError):
            continue
    return max(1, count)


def trim_memory() -> None:
    """Give freed memory back to the operating system (Linux only; harmless elsewhere).

    A hosted app is stopped when it passes its memory limit, so lowering the peak matters."""
    gc.collect()
    try:
        ctypes.CDLL("libc.so.6").malloc_trim(0)
    except (OSError, AttributeError):
        pass


class DirectSession:
    """Runs the bundled silueta model with onnxruntime alone.

    Importing rembg pulls in numba, scipy and scikit-image, which takes many seconds on a small
    server. This does the same work as rembg's silueta session (same resize, same normalising)
    without those imports."""

    # Streamlit runs this file again on every click, which makes a new copy of this class each time,
    # while the loaded model is kept from an earlier run. So the code must never ask
    # isinstance(session, DirectSession). It checks this marker instead, which survives reruns.
    direct_engine = True
    SIZE = (320, 320)
    MEAN = (0.485, 0.456, 0.406)
    STD = (0.229, 0.224, 0.225)

    def __init__(self, path: Path) -> None:
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, usable_cpus())
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")   # idle threads sleep instead of burning CPU
        # The model's working memory is large (about 600 MB at its peak). Without a memory pool and
        # a reuse plan the peak is about 170 MB lower, and the speed is the same.
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        self.session = ort.InferenceSession(str(path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def mask(self, rgb: Image.Image) -> Image.Image:
        small = np.asarray(rgb.convert("RGB").resize(self.SIZE, Image.Resampling.LANCZOS), dtype=np.float32)
        small = small / max(float(small.max()), 1e-6)
        small = (small - np.array(self.MEAN, dtype=np.float32)) / np.array(self.STD, dtype=np.float32)
        batch = np.expand_dims(small.transpose(2, 0, 1), 0).astype(np.float32)
        pred = self.session.run(None, {self.input_name: batch})[0][:, 0, :, :]
        low, high = float(pred.min()), float(pred.max())
        pred = np.squeeze((pred - low) / max(high - low, 1e-6))
        mask = Image.fromarray((pred * 255).astype("uint8"), mode="L")
        return mask.resize(rgb.size, Image.Resampling.LANCZOS)


def bundled_model(name: str) -> Path | None:
    """The model file kept in the repository, if there is one."""
    if MODEL_DIR.is_dir():
        for found in MODEL_DIR.rglob(f"{name}.onnx"):
            return found
    return None


def load_session(store: dict, model_name: str):
    with store["lock"]:                                  # one loader at a time
        sessions = store["sessions"]
        if model_name not in sessions:
            if len(sessions) >= (1 if LOW_MEMORY else 2):   # keep memory use low
                sessions.pop(next(iter(sessions)))
            path = bundled_model(model_name) if model_name == "silueta" else None
            session = None
            if path is not None:
                try:
                    session = DirectSession(path)         # fast path: no rembg import
                except Exception:
                    LOG.exception("The direct model session could not start, using rembg instead")
            if session is None:
                from rembg import new_session            # imported here so the page opens fast

                session = new_session(model_name)
            sessions[model_name] = session
        return sessions[model_name]


def get_session(model_name: str):
    return load_session(model_store(), model_name)


def get_secret(name: str) -> str | None:
    """Read a private setting from the environment or from Streamlit's secrets."""
    value = os.environ.get(name)
    if value:
        return value
    try:
        found = st.secrets.get(name)
        return str(found) if found else None
    except Exception:
        return None   # no secrets file is configured, which is fine


def ai_available() -> bool:
    """True when a key for the analysis service has been configured."""
    return bool(get_secret("GEMINI_API_KEY"))


GEMINI_BASE = "https://generativelanguage.googleapis.com/v1beta"
GEMINI_FALLBACK = ("gemini-3.5-flash-lite", "gemini-3.1-flash-lite", "gemini-2.5-flash-lite", "gemini-3.5-flash", "gemini-2.5-flash")

AI_PROMPT = """You prepare a photo for background removal. Follow the user's instruction exactly.
The user's instruction (may be empty, may be in any language): "{instruction}"

Return ONLY a JSON list. Each entry has:
  "label": a short name of the thing,
  "action": "keep", "remove" or "keep_only",
  "box_2d": [y0, x0, y1, x1] normalised to 0-1000, drawn tightly around the whole thing.

What the actions mean:
- "keep": something that must stay visible. Use it for the main subject and for anything the user
  asks to keep, leave, preserve, retain or "not remove". Example: "leave the bed in the background"
  gives a "keep" entry for the bed, and the main subject is kept too.
- "remove": something that must become transparent. Use it only when the user asks to remove, erase,
  delete, cut out, take away or get rid of something. Example: "remove the plant" gives a "remove"
  entry for the plant. Never remove the main subject unless the user clearly asks.
- "keep_only": use it only when the user says to keep only certain things ("keep only the dog").
  List exactly those things with this action; everything else will be removed.

Always include ONE "keep" entry for the whole main subject (the person, animal or object the photo is
about), including everything that belongs to it:
- A person: all clothing, trousers, skirt, shoes, hair, hat, glasses, bags and anything held or worn.
  The box must reach the feet or the bottom of the visible body.
- A flower or plant: ALL its leaves, stems, buds and branches, not only the blooms. The box covers the
  whole plant, and it may be most of the picture.
- Any object: its parts, handles, shadows that touch it and anything attached to it.
Use more entries when the instruction names more things. Never output the plain background (sky, sea,
wall, floor, blurred scenery) as "keep".
"""


@st.cache_data(ttl=600, show_spinner=False)
def available_models(key: str) -> tuple[str, ...]:
    """Ask the service which Flash models this key can use.

    Free allowances differ a lot between models. The newest full "Flash" models can have very small
    daily limits, while the "Flash-Lite" models have the largest free allowance and answer fastest.
    So the order is: stable Flash-Lite, then Flash-Lite previews, then stable Flash, then Flash
    previews, newest first inside each group. Model names change often, so they are looked up."""
    ranked: list[tuple[int, float, str]] = []
    try:
        request = urllib.request.Request(f"{GEMINI_BASE}/models?pageSize=200", headers={"x-goog-api-key": key})
        with urllib.request.urlopen(request, timeout=8) as response:
            payload = json.loads(response.read().decode("utf-8"))
        for entry in payload.get("models", []):
            if "generateContent" not in entry.get("supportedGenerationMethods", []):
                continue
            name = str(entry.get("name", "")).replace("models/", "")
            match = re.fullmatch(r"gemini-(\d+(?:\.\d+)?)-flash(-lite)?(-[a-z0-9.-]+)?", name)
            if not match or float(match.group(1)) < 2.5:
                continue
            suffix = match.group(3) or ""
            if any(word in suffix for word in ("image", "tts", "live", "audio", "robotics", "computer", "thinking")):
                continue
            lite = 0 if match.group(2) else 2                 # lite first
            preview = 1 if suffix else 0                      # stable before preview
            ranked.append((lite + preview, -float(match.group(1)), name))
    except (urllib.error.URLError, TimeoutError, OSError, ValueError):
        pass
    names = [name for _, _, name in sorted(ranked)]
    lite = [n for n in names if "-lite" in n][:3]
    full = [n for n in names if "-lite" not in n][:1]       # one full Flash model as the last resort
    return tuple(lite + full) or GEMINI_FALLBACK


def _error_reason(exc: urllib.error.HTTPError) -> str:
    """The service's own short reason for an error (never contains the key)."""
    try:
        error = json.loads(exc.read().decode("utf-8", "replace")).get("error", {})
        for detail in error.get("details", []):
            if isinstance(detail, dict) and detail.get("reason"):
                return str(detail["reason"])
        return str(error.get("status") or exc.code)
    except Exception:
        return str(exc.code)


def _explain(codes: list[int], reasons: list[str]) -> str:
    """Turn the error codes into a plain sentence the owner can act on."""
    shown = ", ".join(sorted(set(reasons))[:3])
    if 429 in codes:
        return f"the free limit was reached, please try again in a minute ({shown})"
    if codes and all(code in (401, 403) for code in codes):
        return (f"the key was not accepted ({shown}); create a fresh key in Google AI Studio "
                "and make sure the Gemini API is allowed for that project")
    if 404 in codes:
        return f"no suitable model was found ({shown})"
    if codes and all(code == 0 for code in codes):
        return "the service gave an empty answer"
    return f"the service returned an error ({shown})"


def _gemini_call(key: str, models: list[str], jpeg: bytes, prompt: str) -> str:
    """Send the photo and prompt to the analysis service and return its text answer."""
    parts = [{"text": prompt},
             {"inlineData": {"mimeType": "image/jpeg", "data": base64.b64encode(jpeg).decode("ascii")}}]
    codes: list[int] = []
    reasons: list[str] = []
    for model in models:
        # Newer models take a thinking "level", 2.5 takes a "budget"; fall back to neither.
        for thinking in ({"thinkingBudget": 0} if "2.5" in model else {"thinkingLevel": "minimal"}, None):
            config = {"temperature": 0.1, "responseMimeType": "application/json", "maxOutputTokens": 2048}
            if thinking:
                config["thinkingConfig"] = thinking
            body = json.dumps({"contents": [{"role": "user", "parts": parts}],
                               "generationConfig": config}).encode("utf-8")
            request = urllib.request.Request(
                f"{GEMINI_BASE}/models/{model}:generateContent", data=body, method="POST",
                headers={"Content-Type": "application/json", "x-goog-api-key": key},
            )
            try:
                with urllib.request.urlopen(request, timeout=15) as response:
                    payload = json.loads(response.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                codes.append(exc.code)
                reasons.append(_error_reason(exc))
                if exc.code == 400 and thinking:
                    continue          # this model does not accept that thinking setting
                break                 # no access to this model, or busy: try the next model
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                raise AIUnavailable("the service could not be reached") from exc
            try:
                texts = [p.get("text", "") for p in payload["candidates"][0]["content"]["parts"]]
            except (KeyError, IndexError, TypeError):
                codes.append(0)
                reasons.append("empty")
                break
            answer = "".join(texts).strip()
            if answer:
                return answer
            codes.append(0)
            reasons.append("empty")
            break
    raise AIUnavailable(_explain(codes, reasons))


def parse_items(text: str) -> list[dict]:
    """Turn the service's JSON answer into a list of dicts.

    Tolerates code fences, a wrapping object and an answer that was cut off part-way:
    every complete entry is still recovered."""
    cleaned = re.sub(r"^```(?:json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    try:
        data = json.loads(cleaned)
    except ValueError:
        data, decoder, position = [], json.JSONDecoder(), 0
        while True:
            start = cleaned.find("{", position)
            if start < 0:
                break
            try:
                found, length = decoder.raw_decode(cleaned[start:])
                data.append(found)
                position = start + length
            except ValueError:
                position = start + 1
    if isinstance(data, dict):
        data = next((v for v in data.values() if isinstance(v, list)), [data])
    return [item for item in data if isinstance(item, dict) and "box_2d" in item]


def box_pixels(item: dict, size: tuple[int, int]) -> tuple[int, int, int, int] | None:
    """The entry's box as pixel coordinates (x0, y0, x1, y1), or None if it is unusable."""
    try:
        box = [float(v) for v in item["box_2d"]]
        width, height = size
        y0, x0 = max(0, int(box[0] / 1000 * height)), max(0, int(box[1] / 1000 * width))
        y1, x1 = min(height, int(box[2] / 1000 * height)), min(width, int(box[3] / 1000 * width))
        return (x0, y0, x1, y1) if (x1 - x0 >= 8 and y1 - y0 >= 8) else None
    except (KeyError, IndexError, TypeError, ValueError):
        return None


def mask_from_item(item: dict, size: tuple[int, int]) -> Image.Image | None:
    """Rebuild a full-size black-and-white mask from the mask the service drew."""
    pixels = box_pixels(item, size)
    if pixels is None:
        return None
    try:
        raw = str(item["mask"])
        raw = raw.split(",", 1)[1] if raw.startswith("data:") else raw
        x0, y0, x1, y1 = pixels
        piece = Image.open(io.BytesIO(base64.b64decode(raw))).convert("L")
        piece = piece.resize((x1 - x0, y1 - y0), Image.Resampling.BILINEAR)
        piece = piece.point(lambda v: 255 if v > 127 else 0)   # keep the confident pixels
        full = Image.new("L", size, 0)
        full.paste(piece, (x0, y0))
        return full
    except (KeyError, TypeError, ValueError, OSError):
        return None


def box_mask(rgb: Image.Image, item: dict) -> Image.Image | None:
    """When the service gave a box but no usable mask, find the object inside the box with GrabCut."""
    pixels = box_pixels(item, rgb.size)
    if pixels is None:
        return None
    try:
        import cv2

        width, height = rgb.size
        scale = min(1.0, 640 / max(width, height))
        small_size = (max(16, round(width * scale)), max(16, round(height * scale)))
        image = np.ascontiguousarray(np.asarray(rgb.resize(small_size, Image.Resampling.LANCZOS))[:, :, ::-1])
        x0, y0, x1, y1 = (int(v * scale) for v in pixels)
        rect = (x0, y0, max(4, min(small_size[0] - x0, x1 - x0)), max(4, min(small_size[1] - y0, y1 - y0)))
        state = np.zeros(image.shape[:2], np.uint8)
        cv2.grabCut(image, state, rect, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_RECT)
        out = np.where((state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        return Image.fromarray(out).resize(rgb.size, Image.Resampling.BILINEAR).point(lambda v: 255 if v > 127 else 0)
    except Exception:
        return None


def ai_models(key: str) -> list[str]:
    """The models to try: the owner's choice first, then what the key can use, newest first."""
    chosen = get_secret("GEMINI_MODEL")
    return ([chosen] if chosen else []) + list(available_models(key))


def ask_regions(rgb: Image.Image, instruction: str, key: str, models: list[str]) -> dict:
    """Ask the analysis service what to keep and what to remove. Raises AIUnavailable.

    Safe to run in a worker thread: it makes no Streamlit calls."""
    small = make_preview(rgb, AI_SIDE)
    prompt = AI_PROMPT.format(instruction=instruction.replace('"', "'"))
    answer = _gemini_call(key, models, to_jpeg_bytes(small, 85), prompt)
    try:
        items = parse_items(answer)
    except ValueError as exc:   # json.JSONDecodeError is a ValueError
        raise AIUnavailable("its answer could not be read") from exc
    regions: dict = {"keep": [], "remove": [], "only": [], "labels": {"keep": [], "remove": [], "only": []}}
    for item in items:
        action = str(item.get("action", "keep")).lower().replace(" ", "_")
        slot = {"keep": "keep", "remove": "remove", "keep_only": "only", "only": "only"}.get(action)
        if slot is None:
            continue
        mask = mask_from_item(item, rgb.size)
        if mask is None:
            mask = box_mask(rgb, item)          # no usable mask: find the object inside its box
        if mask is None:
            continue
        share = float((np.asarray(mask) > 127).mean())
        if share < 0.0005 or share > 0.92:      # nothing, or the whole picture: not believable
            continue
        regions[slot].append(mask)
        regions["labels"][slot].append(str(item.get("label", "")).strip()[:40] or "item")
    if not any(regions[slot] for slot in ("keep", "remove", "only")):
        raise AIUnavailable("nothing in the photo matched the description")
    return regions


def describe_regions(regions: dict) -> str:
    """One plain sentence saying what smart cutout understood, so the result is never a mystery."""
    labels = regions["labels"]
    if labels["only"]:
        return "Smart cutout kept only: " + ", ".join(labels["only"]) + "."
    kept = ", ".join(labels["keep"]) or "nothing extra"
    removed = ", ".join(labels["remove"]) or "nothing"
    return f"Smart cutout kept: {kept}. Removed: {removed}."


def _grow(mask: np.ndarray, pixels: int) -> np.ndarray:
    """Dilate a 0-1 float mask by a number of pixels (cv2 ships with rembg)."""
    pixels = max(1, int(pixels))
    try:
        import cv2

        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pixels + 1, 2 * pixels + 1))
        return cv2.dilate(mask, kernel)
    except ImportError:
        image = Image.fromarray((mask * 255).astype("uint8")).filter(ImageFilter.MaxFilter(2 * pixels + 1))
        return np.asarray(image, dtype=np.float32) / 255.0


def refine_with_grabcut(rgb: Image.Image, mask: Image.Image) -> Image.Image:
    """Snap a rough mask to the real edges of the subject (GrabCut, Rother et al.).

    The rough mask only says where the subject roughly is. GrabCut looks at the colours
    to decide the exact outline, which removes the blocky edges of a coarse mask.
    """
    try:
        import cv2

        width, height = rgb.size
        scale = min(1.0, 640 / max(width, height))
        small_size = (max(8, round(width * scale)), max(8, round(height * scale)))
        image = np.ascontiguousarray(np.asarray(rgb.resize(small_size, Image.Resampling.LANCZOS))[:, :, ::-1])
        rough = np.asarray(mask.resize(small_size, Image.Resampling.BILINEAR)) > 127
        if rough.sum() < 50:
            return mask
        k = max(3, int(max(small_size) * 0.02)) | 1          # odd kernel size
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        sure_fg = cv2.erode(rough.astype(np.uint8), kernel) > 0
        maybe = cv2.dilate(rough.astype(np.uint8), kernel) > 0
        state = np.full(rough.shape, cv2.GC_PR_BGD, np.uint8)
        state[~maybe] = cv2.GC_BGD
        state[rough] = cv2.GC_PR_FGD
        state[sure_fg] = cv2.GC_FGD
        cv2.grabCut(image, state, None, np.zeros((1, 65)), np.zeros((1, 65)), 3, cv2.GC_INIT_WITH_MASK)
        out = np.where((state == cv2.GC_FGD) | (state == cv2.GC_PR_FGD), 255, 0).astype(np.uint8)
        out = cv2.GaussianBlur(out, (0, 0), 1.2)
        return Image.fromarray(out).resize(rgb.size, Image.Resampling.BICUBIC)
    except Exception:
        return mask.filter(ImageFilter.GaussianBlur(1.5))   # a soft edge is better than none


def remove_thin_lines(after: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Delete one or two pixel wide lines in the area the keep step added (they are leftovers of box edges)."""
    try:
        import cv2
    except ImportError:
        return after
    added = ((after > 0.5) & (before < 0.3)).astype(np.uint8)
    if not added.any():
        return after
    solid = cv2.morphologyEx(added, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return np.where((added == 1) & (solid == 0), 0.0, after).astype(np.float32)


def drop_background_patches(rgb: Image.Image, after: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Remove the background that came back with the keep step, then delete thin leftover lines."""
    return remove_thin_lines(_drop_patches(rgb, after, before), before)


def _drop_patches(rgb: Image.Image, after: np.ndarray, before: np.ndarray) -> np.ndarray:
    """Remove patches of background that the "keep" step let back in.

    When a box around a plant or person is generous, GrabCut cannot always tell the sea between two
    leaves from a leaf, so patches of background come back. Two clues are used, and both only look at
    pixels that the keep step added (pixels the model was already sure about are never touched):
      1. Colour: the colours of everything already removed are learned, and added pixels that match
         them and touch the removed area are removed too.
      2. Smoothness: sea, sky and walls are smooth, while a leaf is separated from them by a strong
         edge. Smooth added areas that join up with removed background are removed too.
    If this would remove most of what the keep step added, nothing is changed."""
    try:
        import cv2
    except ImportError:
        return after
    added = (after > 0.5) & (before < 0.3)
    gone = after < 0.05
    if int(added.sum()) < 50 or int(gone.sum()) < 400:
        return after
    height, width = after.shape
    scale = min(1.0, 900 / max(height, width))                   # work on a smaller copy for speed
    size = (max(8, round(width * scale)), max(8, round(height * scale)))
    small = cv2.resize(np.ascontiguousarray(np.asarray(rgb.convert("RGB"))), size, interpolation=cv2.INTER_AREA)
    lab = cv2.cvtColor(small, cv2.COLOR_RGB2LAB).astype(np.float32)
    added_s = cv2.resize(added.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    gone_s = cv2.resize(gone.astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool)
    if int(gone_s.sum()) < 100 or int(added_s.sum()) < 20:
        return after
    # Removed background and the thin soft band around it count as "outside" when checking what joins up.
    outside_s = cv2.resize((after < 0.5).astype(np.uint8), size, interpolation=cv2.INTER_NEAREST).astype(bool) & ~added_s

    # Clue 1: colour. Learn the colours of the removed background.
    ys, xs = np.nonzero(gone_s)
    pick = np.random.RandomState(0).choice(len(ys), min(12000, len(ys)), replace=False)
    samples = np.ascontiguousarray(lab[ys[pick], xs[pick]])
    k = 5 if len(samples) > 800 else 2
    _, labels, centers = cv2.kmeans(samples, k, None, (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 15, 0.5),
                                    2, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    nearest = np.full(added_s.shape, 1e9, np.float32)
    for index in range(k):
        members = samples[labels == index]
        if len(members) < 20:
            continue
        spread = max(8.0, 1.4 * float(np.sqrt(((members - centers[index]) ** 2).sum(axis=1).mean())))
        nearest = np.minimum(nearest, np.sqrt(((lab - centers[index]) ** 2).sum(axis=2)) / spread)
    colour_match = (nearest <= 1.0) & added_s

    # Clue 2: smoothness.
    smooth_lab = cv2.GaussianBlur(lab, (0, 0), 1.2)
    slope = np.zeros(added_s.shape, np.float32)
    for channel in range(3):
        slope = np.maximum(slope, np.hypot(cv2.Sobel(smooth_lab[:, :, channel], cv2.CV_32F, 1, 0, ksize=3) / 8.0,
                                           cv2.Sobel(smooth_lab[:, :, channel], cv2.CV_32F, 0, 1, ksize=3) / 8.0))
    smooth = (slope < 3.5) & (added_s | outside_s)
    _, smooth_parts = cv2.connectedComponents(smooth.astype(np.uint8), connectivity=8)
    smooth_touch = added_s & smooth & np.isin(smooth_parts, np.unique(smooth_parts[outside_s & smooth])[1:])

    # The colour clue must also join up with removed background, so a blue petal far from the sea stays.
    _, colour_parts = cv2.connectedComponents((colour_match | outside_s).astype(np.uint8), connectivity=8)
    colour_touch = colour_match & np.isin(colour_parts, np.unique(colour_parts[outside_s & (colour_parts > 0)]))
    loosely_smooth = cv2.dilate((slope < 6.0).astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)

    # Colour alone is not enough (a dark leaf can share colours with a dark background), so the colour
    # clue only counts where the picture is also smooth. Textured areas such as leaves stay.
    drop_s = (colour_touch & loosely_smooth) | smooth_touch
    if int(drop_s.sum()) == 0 or int(drop_s.sum()) > 0.55 * int(added_s.sum()):
        return after
    drop = cv2.resize(drop_s.astype(np.uint8), (width, height), interpolation=cv2.INTER_NEAREST).astype(bool)
    drop = cv2.dilate(drop.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool) & (after > 0.05) & (before < 0.6)
    return np.where(drop, 0.0, after).astype(np.float32)


def apply_regions(rgb: Image.Image, alpha: Image.Image,
                  regions: dict[str, list[Image.Image]]) -> Image.Image:
    """Combine the model's fine edges with what the analysis says to keep or remove."""
    a = np.asarray(alpha, dtype=np.float32) / 255.0
    pixels = max(2, int(max(rgb.size) * 0.004))
    if regions["only"]:
        # "Keep only X": nothing outside X survives, and X itself is always complete.
        wanted = np.zeros_like(a)
        for mask in regions["only"]:
            wanted = np.maximum(wanted, np.asarray(refine_with_grabcut(rgb, mask), np.float32) / 255.0)
        a = np.maximum(a * _grow(wanted, pixels * 3), wanted)
    else:
        before = a.copy()
        for mask in regions["keep"]:      # bring back anything the model dropped
            a = np.maximum(a, np.asarray(refine_with_grabcut(rgb, mask), np.float32) / 255.0)
        a = drop_background_patches(rgb, a, before)     # then take out the background that came back with it
        for mask in regions["remove"]:    # make the named things transparent
            gone = np.asarray(mask, np.float32) / 255.0
            gone = _grow(gone, pixels)
            a = a * (1.0 - np.clip(gone, 0.0, 1.0))
    return Image.fromarray((np.clip(a, 0, 1) * 255).astype("uint8"))


def finish_smart(rgb: Image.Image, alpha: Image.Image, regions: dict | None, error: str | None,
                 instruction: str) -> tuple[Image.Image, list[str]]:
    """Apply what the analysis found (or explain why not) and say what happened in plain words."""
    notes: list[str] = []
    if regions is not None:
        try:
            return apply_regions(rgb, alpha, regions), [describe_regions(regions)]
        except Exception as exc:
            notes.append(f"Smart cutout hit a problem ({type(exc).__name__}), so the standard method was used.")
    elif error:
        notes.append(f"Smart cutout could not use the online service ({error}), so the standard method was used.")
    elif instruction:
        notes.append("Written instructions are not switched on for this app yet, so only the standard method was used.")
    return alpha, notes                    # one small model only: no second download, fast start


def smart_adjust(rgb: Image.Image, alpha: Image.Image, instruction: str) -> tuple[Image.Image, list[str]]:
    """Ask, wait, and apply (the one-step version of what run_pipeline does in parallel)."""
    instruction = " ".join(instruction.split())[:INSTRUCTION_MAX]
    key = get_secret("GEMINI_API_KEY")
    regions = error = None
    if key:
        try:
            regions = ask_regions(rgb, instruction, key, ai_models(key))
        except AIUnavailable as exc:
            error = str(exc)
        except Exception as exc:
            error = type(exc).__name__
    return finish_smart(rgb, alpha, regions, error, instruction)


def model_mask(rgb: Image.Image, model_name: str) -> Image.Image:
    """The model's soft mask (0 = background, 255 = subject), the same size as the picture."""
    session = get_session(model_name)
    if getattr(session, "direct_engine", False):
        try:
            mask = session.mask(rgb)
            trim_memory()
            return mask
        except Exception:
            LOG.exception("The direct model run failed, using rembg instead")
            from rembg import new_session
            session = new_session(model_name)
    from rembg import remove

    mask = remove(rgb, session=session, only_mask=True, post_process_mask=False).convert("L")
    return mask if mask.size == rgb.size else mask.resize(rgb.size, Image.Resampling.BICUBIC)


def photo_cutout(rgb: Image.Image, soft: Image.Image, upscale: int, enhance: bool, trim_edges: bool,
                 refine_edges: bool, smart: bool, instruction: str, regions: dict | None = None,
                 error: str | None = None) -> tuple[Image.Image, list[str]]:
    """Turn the model's soft mask into the finished cutout of a photo. Returns (RGBA picture, notes)."""
    notes: list[str] = []
    alpha = condition_alpha(soft)
    if smart:   # the description only applies when smart cutout is switched on
        alpha, extra = finish_smart(rgb, alpha, regions, error, instruction)
        notes.extend(extra)
    if refine_edges:                    # the fine-detail pass: also clear gaps between leaves and hair
        alpha = carve_gaps(rgb, alpha)
    alpha = clean_alpha(alpha, fill_holes=not refine_edges)   # carved gaps must stay open
    cover = float((np.asarray(alpha) > 127).mean())
    if cover < 0.005:
        notes.append("No clear subject was found. Try Smart cutout or a different photo.")
    elif cover > 0.995:
        notes.append("The whole picture was kept, because there was no background to remove.")
    return finish_cutout(rgb, alpha, upscale, enhance, trim_edges, refine_edges, "photo"), notes


def run_pipeline(data: bytes, model_name: str, upscale: int, enhance: bool, trim_edges: bool,
                 refine_edges: bool, smart: bool, instruction: str, grayscale: bool = False,
                 max_side: int | None = None) -> dict:
    """Full pipeline: decode, find the subject, refine, enhance, encode.

    Three kinds of picture are handled differently:
      own   - a picture that already has real transparency: it is kept and cleaned.
      flat  - a logo, icon or screenshot on a plain background: the background is removed
              everywhere, including holes inside shapes.
      photo - everything else: the model finds the subject, then the edge is snapped to the picture."""
    image = open_image(data)
    notes: list[str] = []
    limit = min(max_side or MAX_WORK_SIDE, MAX_WORK_SIDE)
    original = cap_long_side(normalize(image), limit)   # the picture as the viewer saw it
    own = existing_alpha(image)
    if own is not None:
        own = cap_long_side(own, limit)
        mode = "own"
        final = finish_cutout(own.convert("RGB"), own.getchannel("A"), upscale, enhance, trim_edges, refine_edges, mode)
        notes.append("This picture already had a transparent background, so it was kept and cleaned.")
    else:
        flat = detect_flat_background(original)
        keyed = key_out_flat_background(original, flat) if flat is not None else None
        if keyed is not None and int(np.asarray(keyed[0]).max()) > 8:   # a blank page has nothing to keep
            mode = "flat"
            final = finish_cutout(keyed[1], keyed[0], upscale, enhance, trim_edges, refine_edges, mode)
            notes.append("A plain background was found and removed everywhere, including inside shapes.")
        else:
            mode = "photo"
            instruction = " ".join(instruction.split())[:INSTRUCTION_MAX]
            key = get_secret("GEMINI_API_KEY") if smart else None
            models = ai_models(key) if key else []
            pool = ThreadPoolExecutor(max_workers=1)
            # The online analysis and the local model run at the same time, so neither waits for the other.
            future = pool.submit(ask_regions, original, instruction, key, models) if key else None
            t_model = time.perf_counter()
            soft = model_mask(original, model_name)
            print(f"[a2a] background model: {time.perf_counter() - t_model:.1f} s", flush=True)
            regions = error = None
            if future is not None:
                t_ai = time.perf_counter()
                try:
                    regions = future.result(timeout=AI_TIME_LIMIT)
                except AIUnavailable as exc:
                    error = str(exc)
                except FutureTimeout:
                    error = "it took too long, so the standard method was used"
                except Exception as exc:
                    error = type(exc).__name__
                print(f"[a2a] online analysis: {time.perf_counter() - t_ai:.1f} s ({'ok' if regions else error})", flush=True)
            pool.shutdown(wait=False)
            final, extra = photo_cutout(original, soft, upscale, enhance, trim_edges, refine_edges,
                                        smart, instruction, regions, error)
            notes.extend(extra)
    if grayscale:
        final = to_black_and_white(final)
    return {
        "png": to_png_bytes(final),
        "result_uri": image_uri(make_preview(final, 1000)),
        "original_uri": data_uri(to_jpeg_bytes(make_preview(original), 82), "image/jpeg"),
        "size": final.size,
        "notes": notes,
        "mode": mode,
    }


def to_black_and_white(img: Image.Image) -> Image.Image:
    """Make a picture black and white. Transparency is kept exactly as it was."""
    if img.mode == "RGBA":
        gray = ImageOps.grayscale(img.convert("RGB")).convert("RGB")
        gray = gray.convert("RGBA")
        gray.putalpha(img.getchannel("A"))
        return gray
    return ImageOps.grayscale(img.convert("RGB")).convert("RGB")


def remaster_photo(rgb: Image.Image, upscale: int) -> Image.Image:
    """Enhance and upscale a photo. The background is left alone."""
    full = Image.new("L", rgb.size, 255)                      # nothing is transparent
    rgb, dim = auto_exposure(rgb, full)
    width, height = rgb.size
    scale = min(float(upscale), OUTPUT_MAX_SIDE / max(width, height)) if upscale > 1 else 1.0
    if scale > 1.01:
        rgb = rgb.resize((round(width * scale), round(height * scale)), Image.Resampling.LANCZOS)
    radius = 1.0 + 0.5 * max(scale - 1.0, 0.0)
    rgb = rgb.filter(ImageFilter.UnsharpMask(radius=radius, percent=40 if dim else 80, threshold=2))
    rgb = ImageEnhance.Contrast(rgb).enhance(1.04)
    return ImageEnhance.Color(rgb).enhance(1.05)


def run_remaster(data: bytes, upscale: int, grayscale: bool, max_side: int | None = None) -> dict:
    """Decode, enhance, upscale and encode a photo without removing its background."""
    original = cap_long_side(normalize(open_image(data)), min(max_side or MAX_WORK_SIDE, MAX_WORK_SIDE))
    final = remaster_photo(original, upscale)
    if grayscale:
        final = to_black_and_white(final)
    return {
        "png": to_png_bytes(final),
        "result_uri": data_uri(to_jpeg_bytes(make_preview(final, 1000), 88), "image/jpeg"),
        "original_uri": data_uri(to_jpeg_bytes(make_preview(original), 82), "image/jpeg"),
        "size": final.size,
        "notes": [],
        "mode": "remaster",
    }


@st.cache_data(show_spinner=False, max_entries=2)
def compose(png_bytes: bytes, color_hex: str, background_bytes: bytes | None) -> dict:
    """Place the transparent cutout on a solid colour or a chosen background picture."""
    subject = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if background_bytes:
        background = cap_long_side(normalize(open_image(background_bytes)), OUTPUT_MAX_SIDE)
        canvas = ImageOps.fit(background, subject.size, Image.Resampling.LANCZOS).convert("RGBA")
    else:
        canvas = Image.new("RGBA", subject.size, color_hex)
    canvas.alpha_composite(subject)
    flat = canvas.convert("RGB")
    return {"png": to_png_bytes(flat), "preview": to_jpeg_bytes(make_preview(flat))}


def safe_stem(filename: str) -> str:
    """Make a file name safe: letters, digits, dashes and underscores only."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "-", Path(filename).stem).strip("-")
    return stem or "photo"


def valid_color(value: str, fallback: str = "#ffffff") -> str:
    """Accept only #rrggbb so a crafted value can never reach the page's CSS."""
    return value if isinstance(value, str) and re.fullmatch(r"#[0-9a-fA-F]{6}", value) else fallback


# ---------------------------------------------------------------------------
# 4. Page styling and small HTML builders
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8)   # the same tile is asked for on every page load
def tile_uri(light: tuple[int, int, int], dark: tuple[int, int, int]) -> str:
    """A 32x32 two-tone square used as a repeating background. No gradients involved."""
    tile = Image.new("RGB", (32, 32), light)
    draw = ImageDraw.Draw(tile)
    for x, y in ((16, 0), (0, 16)):          # tuple unpacking in a for loop
        draw.rectangle([x, y, x + 15, y + 15], fill=dark)
    return data_uri(to_png_bytes(tile), "image/png")


@lru_cache(maxsize=1)   # build once, then reuse
def preview_checker_uri() -> str:
    """The clear white-and-grey checkerboard used to judge transparency."""
    return tile_uri((255, 255, 255), (205, 205, 205))


def thumb_svg(outer: str, inner: str, ink: str) -> str:
    """The scrollbar thumb: a circle with the bottom-right corner left square (the same
    shape as border-radius 50% 50% 0% 50%) holding a round badge with the brand A2A.
    A picture is used because a native thumb stretches with the page length."""
    svg = (
        "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
        f"<path d='M50 0A50 50 0 0 1 100 50L100 100L50 100A50 50 0 0 1 0 50A50 50 0 0 1 50 0Z' fill='{outer}'/>"
        f"<circle cx='50' cy='50' r='37' fill='{inner}'/>"
        "<text x='50' y='59' text-anchor='middle' font-family='Arial,Helvetica,sans-serif' "
        f"font-weight='700' font-size='27' fill='{ink}'>A2A</text></svg>"
    )
    return "data:image/svg+xml," + quote(svg)


def sweep_keyframes() -> str:
    """Keyframes for the example photo: the line moves, sometimes stops in the middle,
    sometimes turns back, and undoes what it just did. Built from one list so the line
    and the picture it reveals always stay in step."""
    # (seconds to travel, position in percent where the move ends)
    plan = [
        (0.6, 0), (5.0, 100), (1.2, 100), (4.0, 0), (0.8, 0),    # full pass, then undo it
        (2.5, 50), (1.4, 50), (2.5, 100), (1.0, 100), (3.4, 0), (0.8, 0),   # pause in the middle
        (2.5, 50), (0.6, 50), (2.0, 0), (1.0, 0),                # reach the middle, turn back
        (2.5, 50), (1.6, 50), (2.5, 100), (1.0, 100),            # long pause, then finish
        (2.0, 50), (0.8, 50), (3.0, 0), (1.0, 0),                # partly undo, then all the way
    ]
    total = sum(seconds for seconds, _ in plan)
    clock, points = 0.0, [(0.0, 0)]
    for seconds, position in plan:
        clock += seconds
        points.append((clock / total * 100, position))
    # Moving a layer with transform runs on the GPU, so the sweep stays smooth on a busy phone.
    # The cover layer slides right by p percent and the picture inside slides left by the same
    # amount, so the photo stays still while the cover reveals it.
    forward = "".join(f"{t:.3f}%{{transform:translateX({p}%)}}" for t, p in points)
    back = "".join(f"{t:.3f}%{{transform:translateX(-{p}%)}}" for t, p in points)
    return (f"@keyframes wipe-fwd{{{forward}}}@keyframes wipe-back{{{back}}}", total)


def token_css() -> str:
    """Theme variables. The device theme is the default; data-theme overrides it."""
    light_chk = tile_uri((250, 250, 251), (231, 234, 239))
    dark_chk = tile_uri((30, 35, 42), (23, 27, 33))

    def block(palette: dict, chk: str, scheme: str) -> str:
        values = ";".join(f"--{name}:{value}" for name, value in palette.items())
        return f'{values};--chk-img:url("{chk}");color-scheme:{scheme}'

    return (
        f":root{{{block(LIGHT, light_chk, 'light')}}}"
        f'@media (prefers-color-scheme: dark){{:root:not([data-theme="light"]){{{block(DARK, dark_chk, "dark")}}}}}'
        f':root[data-theme="dark"]{{{block(DARK, dark_chk, "dark")}}}'
    )


def scrollbar_css() -> str:
    """A custom scrollbar for large screens only. Phones keep their native one."""
    targets = ["html", "body", '[data-testid="stMain"]', '[data-testid="stAppViewContainer"]',
               "section.main", ".main"]
    plain = ", ".join(targets)
    bar = ", ".join(f"{t}::-webkit-scrollbar" for t in targets)
    track = ", ".join(f"{t}::-webkit-scrollbar-track" for t in targets)

    def thumbs(prefix: str) -> str:
        return ", ".join(f"{prefix}{t}::-webkit-scrollbar-thumb".strip() for t in targets)

    def rule(prefix: str, outer: str, inner: str, ink: str) -> str:
        return (f"{thumbs(prefix)}{{background-color:transparent;background-image:url(\"{thumb_svg(outer, inner, ink)}\");"
                "background-repeat:no-repeat;background-position:center;background-size:42px 42px;"
                "border:0;min-height:48px}")

    light = rule("", LIGHT["accent"], LIGHT["surface"], LIGHT["accent"])
    dark = rule(":root[data-theme=\"dark\"] ", DARK["accent"], DARK["surface"], DARK["accent"])
    dark_os = rule(":root:not([data-theme=\"light\"]) ", DARK["accent"], DARK["surface"], DARK["accent"])
    return (
        "@media (hover:hover) and (pointer:fine) and (min-width:901px){"
        f"{plain}{{scrollbar-width:auto !important;scrollbar-color:auto !important}}"
        f"{bar}{{width:48px;height:0;background:transparent}}"
        f"{track}{{background:transparent}}"
        f"{light}"
        f"@media (prefers-color-scheme: dark){{{dark_os}}}"
        f"{dark}"
        "}"
        "@-moz-document url-prefix(){@media (min-width:901px){"
        f"{plain}{{scrollbar-width:thin !important;scrollbar-color:{LIGHT['accent']} transparent !important}}"
        "}}"
    )


BASE_CSS = """
html, body, .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] {
  background: var(--bg) !important; color: var(--text); }
[data-testid="stHeader"], [data-testid="stToolbar"], [data-testid="stDecoration"],
[data-testid="stStatusWidget"], [data-testid="stAppDeployButton"], .stDeployButton,
#MainMenu, header, footer { display: none !important; }
.block-container { max-width: 920px; padding: 68px 1rem 9.5rem !important; }
[data-testid="stVerticalBlock"] { gap: .6rem !important; }
.stApp, .stApp p, .stApp label, .stApp span, .stApp li, .stApp h1, .stApp h2, .stApp h3 { color: var(--text); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
*:focus-visible { outline: 2px solid var(--accent) !important; outline-offset: 2px; }
iframe { border: 0; color-scheme: normal; }

.app-head { position: fixed; top: 0; left: 0; right: 0; z-index: 999; background: var(--bg);
            border-bottom: 1px solid var(--border);
            padding: 8px max(16px, calc((100vw - 920px) / 2 + 16px)) 8px; }
.app-head h1 { font-size: 1.6rem; line-height: 1.15; margin: 0; padding: 0; font-weight: 700;
               color: var(--text); display: flex; align-items: center; }
.app-head h1 .tag { background: var(--tag-bg); color: var(--tag-ink); padding: .06em .4em; border-radius: 6px; margin-right: .28em; }
.progress { display: none; }
.stage { width: 100%; max-width: 220px; margin: .5rem auto 1rem; scroll-margin-top: 80px; }
.stage-frame { border: 1px solid var(--border); border-radius: 8px; width: 100%; }
.stage-frame img { display: block; width: 100%; height: auto; }
.stage-text { text-align: center; margin: .5rem 0 0 !important; color: var(--muted) !important; font-size: .95rem; }
.demo .lane.scan, .demo .lane.leave { transform: translateX(0%); }
.demo .reveal.leave { transform: translateX(0%); }
.demo .reveal.leave img { transform: translateX(0%); }
@keyframes scan-run { from { transform: translateX(0%); } to { transform: translateX(100%); } }
@keyframes leave-fwd { from { transform: translateX(0%); } to { transform: translateX(100%); } }
@keyframes leave-back { from { transform: translateX(0%); } to { transform: translateX(-100%); } }
@media (prefers-reduced-motion: no-preference) {
  .demo .lane.scan { animation: scan-run 1.7s ease-in-out infinite alternate; will-change: transform; }
  .demo .reveal.leave, .demo .lane.leave { animation: leave-fwd 1.1s ease-in-out forwards; will-change: transform; }
  .demo .reveal.leave img { animation: leave-back 1.1s ease-in-out forwards; will-change: transform; }
}
@media (prefers-reduced-motion: reduce) {
  .demo .reveal.leave, .demo .lane.leave { transform: translateX(100%); }
  .demo .reveal.leave img { transform: translateX(-100%); }
}
.intro-wrap { display: flex; justify-content: center; width: 100%; }
.intro-center { margin: 0 0 2.2rem !important; text-align: center !important; color: var(--muted) !important; max-width: 46ch; }

.stApp .stButton > button, .stApp .stDownloadButton > button {
  background: var(--surface) !important; color: var(--text) !important; border: 1px solid var(--border) !important;
  border-radius: 10px !important; padding: .65rem 1rem; font: inherit; width: 100%; box-shadow: none; }
.stApp .stButton > button:hover, .stApp .stDownloadButton > button:hover { border-color: var(--accent) !important; }
.stApp .stButton > button p, .stApp .stDownloadButton > button p { color: inherit !important; }
.stApp .st-key-download_png button, .stApp .st-key-download_composite button {
  background: var(--accent) !important; color: var(--accent-ink) !important; border-color: var(--accent) !important; }
.stApp [class*="st-key-btn_change_bg_on"] button { outline: 2px solid var(--accent); outline-offset: -1px; border-color: var(--accent) !important; }
.stApp .stButton, .stApp .stDownloadButton { width: 100%; }
.st-key-actions [data-testid="stHorizontalBlock"] { flex-direction: row !important; flex-wrap: nowrap !important; gap: 10px !important; }
.st-key-actions [data-testid="stColumn"], .st-key-actions [data-testid="column"] {
  flex: 1 1 0 !important; min-width: 0 !important; width: auto !important; }
[data-testid="stAlert"] { background: var(--surface) !important; border: 1px solid var(--border) !important; border-radius: 6px !important; }
[data-testid="stAlert"], [data-testid="stAlert"] * { color: var(--text) !important; }
.stSpinner, .stSpinner * { color: var(--text) !important; }

/* Two small pictures side by side. They only stack (top and bottom) when there is no room for both. */
.pair { display: flex; flex-wrap: wrap; justify-content: center; gap: 12px; margin: .5rem 0 1rem; }
.cell { margin: 0; flex: 1 1 120px; min-width: 120px; max-width: 200px; }
.cell figcaption { text-align: center; font-size: 14px; margin-top: 6px; color: var(--muted); }
.frame { width: 100%; overflow: hidden; line-height: 0;
         border: 1px solid var(--border); border-radius: 8px; margin: 0 auto; }
.frame img { display: block; width: 100%; height: auto; }
.section-title { font-size: 1.05rem; margin: 1.1rem 0 .4rem; font-weight: 600; }
.note { font-size: 14px; color: var(--muted); margin: .25rem 0; }

.hero { display: flex; justify-content: center; align-items: center; margin: -26px 0 38px; padding: 0; }
.tile { margin: 0; width: min(44%, 250px); flex: none; transform: rotate(var(--tilt)); position: relative;
        border: 1px solid var(--border); border-radius: 8px; overflow: hidden; background: var(--surface);
        box-shadow: 0 6px 18px rgba(0, 0, 0, .18); }
.tile-photo { --tilt: -5deg; z-index: 1; }
.tile-flower { --tilt: 4deg; z-index: 2; margin-left: -9%; margin-top: 26px; }
.tile img { display: block; width: 100%; height: auto; }
.demo { display: grid; position: relative; overflow: hidden; }
.demo > * { grid-area: 1 / 1; }
.demo .reveal { overflow: hidden; transform: translateX(50%); }
.demo .reveal img { transform: translateX(-50%); }
.demo .lane { position: relative; pointer-events: none; transform: translateX(50%); }
.demo .bar { position: absolute; top: 0; bottom: 0; left: 0; width: 3px; margin-left: -1.5px;
             background: #ffffff; box-shadow: 0 0 0 1px rgba(0,0,0,.35); }
@media (prefers-reduced-motion: no-preference) {
  .demo .reveal, .demo .lane { animation: wipe-fwd var(--sweep) linear infinite; will-change: transform; }
  .demo .reveal img { animation: wipe-back var(--sweep) linear infinite; will-change: transform; }
}

.dock { position: fixed; left: 50%; transform: translateX(-50%); z-index: 1001; display: flex; gap: 16px;
        bottom: calc(42px + env(safe-area-inset-bottom, 0px)); }
.dock-btn { box-sizing: border-box; width: 44px; height: 44px; display: inline-flex; align-items: center; justify-content: center;
            background: var(--surface); color: var(--text) !important; border: 1px solid var(--border); border-radius: 12px;
            cursor: pointer; padding: 0; text-decoration: none; backdrop-filter: blur(6px); -webkit-backdrop-filter: blur(6px); }
@supports (background: color-mix(in srgb, red 50%, transparent)) {
  .dock-btn { background: color-mix(in srgb, var(--surface) 55%, transparent); }
}
.dock-btn:hover { border-color: var(--accent); }
.dock-btn svg { width: 22px; height: 22px; fill: none; stroke: currentColor; stroke-width: 1.8;
                stroke-linecap: round; stroke-linejoin: round; }
.dock .i-sun { display: none; }
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) .dock .i-sun { display: inline-flex; }
  :root:not([data-theme="light"]) .dock .i-moon { display: none; }
}
:root[data-theme="dark"] .dock .i-sun { display: inline-flex; }
:root[data-theme="dark"] .dock .i-moon { display: none; }
.toast { position: fixed; left: 50%; transform: translateX(-50%); bottom: 110px; z-index: 1002; padding: 8px 14px;
         background: var(--surface); color: var(--text); border: 1px solid var(--border); border-radius: 8px; font-size: 14px; }

.app-footer { position: fixed; left: 0; right: 0; bottom: 0; z-index: 1000; box-sizing: border-box;
              display: flex; align-items: center; justify-content: center; gap: 14px;
              padding: 0 12px env(safe-area-inset-bottom, 0px); min-height: 32px; line-height: 1.2;
              background: var(--surface); color: var(--text); border-top: 1px solid var(--border);
              font-size: 13px; white-space: nowrap; }
.app-footer nav { display: flex; align-items: center; gap: 4px; }
.app-footer a { color: inherit !important; text-decoration: underline; text-underline-offset: 3px; padding: 7px 8px; }
@media (max-width: 640px) {
  .app-footer { font-size: 11px; gap: 8px; padding-left: 6px; padding-right: 6px; min-height: 30px; }
  .app-footer nav { gap: 8px; }
  .app-footer a { padding: 8px 4px; }
  .dock { bottom: calc(40px + env(safe-area-inset-bottom, 0px)); }

  .block-container { padding-top: 64px !important; }
  .app-head { position: fixed; top: 0; left: 0; right: 0; z-index: 999; background: var(--bg);
              border-bottom: 1px solid var(--border); padding: 10px 14px 0; }
  .app-head h1 { font-size: 1.15rem; margin: 0 0 8px; }
  .progress { display: block; height: 3px; margin: 0 -14px; background: var(--border); }
  .progress i { display: block; height: 100%; background: var(--accent); transform-origin: left;
                transform: scaleX(var(--scroll, 0)); }
}
@media (max-width: 380px) {
  .app-footer { font-size: 10px; gap: 6px; }
  .app-footer nav { gap: 6px; }
}
"""


@lru_cache(maxsize=1)   # built once per server start, not on every click
def build_css() -> str:
    """All page CSS: theme variables, layout, the animation and the desktop scrollbar."""
    keyframes, total = sweep_keyframes()
    return token_css() + f":root{{--sweep:{total:.1f}s}}" + keyframes + BASE_CSS + scrollbar_css()


# Outline icons (stroke only, no fills). They take the text colour of the theme.
ICON_HOME = '<svg viewBox="0 0 24 24"><path d="M3 11l9-8 9 8"/><path d="M5 10v10h5v-6h4v6h5V10"/></svg>'
ICON_SUN = ('<svg viewBox="0 0 24 24"><circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.9 4.9l1.4 1.4'
            'M17.7 17.7l1.4 1.4M2 12h2M20 12h2M4.9 19.1l1.4-1.4M17.7 6.3l1.4-1.4"/></svg>')
ICON_MOON = '<svg viewBox="0 0 24 24"><path d="M21 12.8A9 9 0 1 1 11.2 3a7 7 0 0 0 9.8 9.8z"/></svg>'
ICON_SHARE = ('<svg viewBox="0 0 24 24"><circle cx="18" cy="5" r="3"/><circle cx="6" cy="12" r="3"/>'
              '<circle cx="18" cy="19" r="3"/><path d="M8.6 10.5l6.8-4M8.6 13.5l6.8 4"/></svg>')


def header_html() -> str:
    """Title and a scroll-progress bar (the bar shows on phones only)."""
    return ('<div class="app-head"><h1><span class="tag">A2A</span>BG.Remove</h1>'
            '<div class="progress"><i></i></div></div>')


INTRO = ("Remove the background from any photo. Upload one, paste one or take a "
         "picture, then download a clean transparent PNG.")


def dock_html() -> str:
    """Home, theme and share buttons, centred at the bottom of the screen."""
    return (
        '<div class="dock" role="navigation" aria-label="Quick actions">'
        f'<a class="dock-btn" href="/" target="_top" aria-label="Home" title="Home">{ICON_HOME}</a>'
        '<button class="dock-btn" type="button" data-action="theme" aria-label="Switch theme" title="Switch theme">'
        f'<span class="i-sun">{ICON_SUN}</span><span class="i-moon">{ICON_MOON}</span></button>'
        f'<button class="dock-btn" type="button" data-action="share" aria-label="Share this app" title="Share">{ICON_SHARE}</button>'
        "</div>"
    )


def footer_html() -> str:
    links = (("Portfolio", PORTFOLIO_URL), ("LinkedIn", LINKEDIN_URL), ("Source code", SOURCE_CODE_URL))
    items = "".join(
        f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{label}</a>'
        for label, url in links
    )
    return (f'<div class="app-footer"><span>&copy; {datetime.now().year} {escape(OWNER_NAME)}</span>'
            f"<nav>{items}</nav></div>")


def backdrop_css(kind: str = "checker", color: str = "#ffffff", image_uri: str | None = None) -> str:
    """Background behind a transparent picture: checkerboard, dark, a colour or a picture."""
    if kind == "dark":
        return "background-color:#14171c;"
    if kind == "color":
        return f"background-color:{valid_color(color)};"
    if kind == "image" and image_uri:
        return (f"background-color:#14171c;background-image:url({image_uri});"
                "background-size:cover;background-position:center;")
    return (f"background-color:#ffffff;background-image:url({preview_checker_uri()});"
            "background-size:32px 32px;")


def frame_html(image_uri: str, size: tuple[int, int], backdrop: str, label: str) -> str:
    width, height = size
    return (
        f'<figure class="cell"><div class="frame" style="aspect-ratio:{width}/{height};{backdrop}">'
        f'<img src="{image_uri}" alt="{escape(label)}"></div>'
        f"<figcaption>{escape(label)}</figcaption></figure>"
    )


def compact_uri(png_bytes: bytes) -> str:
    """Embed a cutout as WebP (much smaller than PNG, keeps transparency)."""
    try:
        buffer = io.BytesIO()
        Image.open(io.BytesIO(png_bytes)).save(buffer, format="WEBP", quality=90, method=4)
        return data_uri(buffer.getvalue(), "image/webp")
    except (OSError, ValueError, KeyError):
        return data_uri(png_bytes, "image/png")


def static_serving_on() -> bool:
    try:
        return bool(st.get_option("server.enableStaticServing"))
    except Exception:
        return False


@st.cache_resource(show_spinner=False)
def demo_images() -> dict | None:
    """The pictures for the top of the page.

    Preferred: small files in static/, which the browser downloads in parallel and keeps in its
    cache. If static serving is off, the same files are embedded in the page instead. If the files
    are missing, the older route (assets/demo.jpg and its cutout) is used."""
    try:
        files = {key: STATIC_DIR / name for key, name in HERO_FILES.items()}
        if all(path.exists() for path in files.values()):
            if static_serving_on():
                urls = {key: f"app/static/{path.name}?v={path.stat().st_size}" for key, path in files.items()}
            else:
                mime = {"photo": "image/jpeg", "cutout": "image/webp", "flower": "image/webp"}
                urls = {key: data_uri(path.read_bytes(), mime[key]) for key, path in files.items()}
            return {**urls, "size": HERO_SIZE}
        if not DEMO_PHOTO.exists():
            return None
        photo = DEMO_PHOTO.read_bytes()
        if DEMO_CUTOUT.exists():
            cutout = DEMO_CUTOUT.read_bytes()
        else:
            cutout = run_pipeline(photo, DEFAULT_MODEL, 1, True, True, False, False, "")["png"]
            try:
                DEMO_CUTOUT.write_bytes(cutout)
            except OSError:
                pass
        return {"photo": data_uri(photo, "image/jpeg"), "cutout": compact_uri(cutout),
                "size": Image.open(io.BytesIO(photo)).size, "flower": None}
    except Exception:
        return None   # the example is decoration, so never let it break the page


def stage_html(original_uri: str, size: tuple[int, int], result_uri: str | None = None, backdrop: str = "",
               label: str = "Removing the background") -> str:
    """The picture shown while the work runs.

    Waiting: the original photo with a line sweeping to and fro across it.
    Finished (result_uri given): one last sweep carries the original away and leaves the new picture."""
    width, height = size
    dims = f'width="{width}" height="{height}"'
    if result_uri is None:
        inner = (f'<img src="{original_uri}" alt="Your photo" {dims}>'
                 '<div class="lane scan"><div class="bar"></div></div>')
        caption = f'<p class="stage-text">{escape(label)}</p>'
    else:
        inner = (f'<img src="{result_uri}" alt="" {dims}>'
                 f'<div class="reveal leave"><img src="{original_uri}" alt="" {dims}></div>'
                 '<div class="lane leave"><div class="bar"></div></div>')
        caption = '<p class="stage-text">Done</p>'
    return (f'<div id="a2a-stage" class="stage"><div class="stage-frame demo" role="img" aria-label="{escape(label)}" '
            f'style="aspect-ratio:{width}/{height};{backdrop}">{inner}</div>{caption}</div>')


def demo_hero_html(photo_uri: str, cutout_uri: str, size: tuple[int, int], flower_uri: str | None = None) -> str:
    """Two small tilted pictures that overlap.

    Left: the example photo, with a line sweeping across it while the background disappears.
    Right: a still flower cut in half by an angled line, enhanced on one side and not on the other.
    Each picture sets its own height, so nothing is ever cropped. Every image has its width and
    height written out, so the page does not jump while it loads."""
    width, height = size
    dims = f'width="{width}" height="{height}"'
    photo = (
        '<figure class="tile tile-photo"><div class="demo" role="img" '
        f'aria-label="Example photo with its background being removed" style="{backdrop_css()}">'
        f'<img src="{cutout_uri}" alt="" {dims} decoding="async" fetchpriority="high">'
        f'<div class="reveal"><img src="{photo_uri}" alt="" {dims} decoding="async" fetchpriority="high"></div>'
        '<div class="lane"><div class="bar"></div></div></div></figure>'
    )
    flower = ""
    if flower_uri:
        flower = ('<figure class="tile tile-flower">'
                  f'<img src="{flower_uri}" width="{HERO_SIZE[0]}" height="{HERO_SIZE[1]}" decoding="async" '
                  'alt="A flower, enhanced on the left side and not enhanced on the right"></figure>')
    return f'<div class="hero">{photo}{flower}</div><div class="intro-wrap"><p class="intro-center">{INTRO}</p></div>'


# ---------------------------------------------------------------------------
# 5. Browser-side widgets
# ---------------------------------------------------------------------------
# Streamlit's built-in widgets cannot be styled this far, cannot read a pasted picture and
# cannot choose the front or back camera. This one small web page provides four widgets,
# chosen by the "kind" argument: intake (the photo box), options (quality choices and the
# Remove background button), bgpick (background chooser) and chrome (theme, share and
# scroll progress for the page). It reads the page's colour variables, so it follows the
# light and dark theme automatically.
UI_HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  :root { --bg:#f6f7f9; --surface:#ffffff; --text:#14181f; --muted:#5b6472; --border:#d3d8e0;
          --accent:#0f766e; --accent-ink:#ffffff; --chk-img:none; }
  html, body { margin:0; padding:0; background:var(--bg); color:var(--text);
               font-family:"Source Sans Pro", Arial, sans-serif; font-size:15px; overflow:hidden; }
  [hidden] { display:none !important; }
  button, input, textarea { font:inherit; color:inherit; }
  .btn { display:inline-flex; align-items:center; justify-content:center; gap:8px; min-height:40px; padding:8px 14px;
         background:var(--surface); color:var(--text); border:1px solid var(--border); border-radius:10px;
         cursor:pointer; line-height:1.2; text-align:center; box-sizing:border-box; }
  .btn:hover { border-color:var(--accent); }
  .btn.on { outline:2px solid var(--accent); outline-offset:-2px; border-color:var(--accent); }
  .btn:disabled { opacity:.5; cursor:not-allowed; }
  .btn.primary { background:var(--accent); color:var(--accent-ink); border-color:var(--accent); }
  .btn.sm { min-height:36px; padding:6px 10px; font-size:14px; }
  .btn svg { width:20px; height:20px; fill:none; stroke:currentColor; stroke-width:1.8; stroke-linecap:round;
             stroke-linejoin:round; flex:none; }
  :focus-visible { outline:2px solid var(--accent); outline-offset:-2px; }   /* inside the element, so the frame never clips it */

  .box { position:relative; width:min(100%, 340px); aspect-ratio:1/1; margin:0 auto; overflow:hidden; box-sizing:border-box;
         border:1px solid var(--border); border-radius:8px; background-color:var(--surface);
         background-image:var(--chk-img); background-size:32px 32px;
         display:flex; align-items:center; justify-content:center; }
  .box.drag { border-color:var(--accent); outline:2px solid var(--accent); }
  .stack { display:flex; flex-direction:column; align-items:center; gap:10px; }
  .stack .btn { width:190px; }
  .hint { font-size:13px; background:var(--surface); padding:2px 8px; border-radius:4px; }
  .shot { position:absolute; inset:0; width:100%; height:100%; object-fit:contain; }
  .change { position:absolute; bottom:10px; left:50%; transform:translateX(-50%); }
  .cam video { position:absolute; inset:0; width:100%; height:100%; object-fit:cover; background:#14171c; }
  .cam video.mirror { transform:scaleX(-1); }
  .camrow { position:absolute; left:8px; right:8px; bottom:8px; display:flex; gap:6px; flex-wrap:wrap; justify-content:center; }
  .loading { position:absolute; inset:0; display:flex; align-items:center; justify-content:center;
             background:var(--bg); opacity:.88; }
  .msg { max-width:460px; margin:6px auto 0; font-size:14px; color:var(--muted); }
  .msg:empty { display:none; }

  .opts { max-width:920px; margin:0 auto; }
  .lbl { font-size:14px; color:var(--muted); margin:10px 0 6px; display:block; }
  .opts > .lbl:first-child { margin-top:0; }
  .opts { padding:0 3px 3px; }
  .scale { position:relative; height:44px; margin:2px 0 6px; touch-action:none; cursor:pointer; user-select:none; }
  .rail { position:absolute; left:19px; right:19px; top:19px; height:6px; border-radius:3px; background:var(--border); }
  .fill { position:absolute; left:19px; top:19px; height:6px; border-radius:3px; background:var(--accent); }
  .dot { position:absolute; top:5px; width:34px; height:34px; box-sizing:border-box; border-radius:50%; transform:translateX(-50%);
         display:flex; align-items:center; justify-content:center; font-size:13px; font-weight:600;
         background:var(--surface); color:var(--muted); border:2px solid var(--border); }
  .dot.done { border-color:var(--accent); color:var(--text); }
  .dot.on { background:var(--accent); border-color:var(--accent); color:var(--accent-ink); }
  .scale:focus-visible { outline:2px solid var(--accent); outline-offset:-2px; border-radius:22px; }
  .grid4 { display:grid; grid-template-columns:repeat(4, 1fr); gap:8px; }
  .grid4 .btn { width:100%; min-height:44px; }
  .grid4.tg .btn, .tg2 .btn { height:46px; min-height:46px; padding:3px 5px; line-height:1.15; font-size:13px; overflow:hidden;
                              overflow-wrap:normal; word-break:normal; }
  .tg2 { display:flex; gap:10px; margin-top:10px; }
  .tg2 .btn { height:36px; min-height:36px; padding:2px 8px; }
  .tg2 .btn { flex:1 1 0; }
  .dtoggle { display:flex; align-items:center; gap:6px; width:100%; background:none; border:0; color:var(--muted);
             font:inherit; font-size:14px; text-align:left; padding:10px 0 6px; cursor:pointer; border-radius:6px; }
  .dtoggle svg { width:18px; height:18px; fill:none; stroke:currentColor; stroke-width:2; stroke-linecap:round;
                 stroke-linejoin:round; transition:transform .15s; flex:none; }
  .dtoggle[aria-expanded="true"] svg { transform:rotate(180deg); }
  [hidden] { display:none !important; }
  .descwrap { position:relative; }
  .descwrap textarea { padding-bottom:46px; }
  .apply { position:absolute; right:8px; bottom:8px; min-height:32px; height:32px; padding:0 16px; font-size:14px; font-weight:600; }
  textarea { width:100%; box-sizing:border-box; min-height:64px; padding:10px 12px; resize:vertical; background:var(--surface);
             color:var(--text); border:1px solid var(--border); border-radius:8px; }
  textarea::placeholder { color:var(--muted); }
  textarea:disabled { opacity:.5; }
  .note { font-size:13px; color:var(--muted); margin:6px 0 0; }
  .runrow { display:flex; gap:12px; margin-top:14px; }
  .run { flex:1 1 0; min-height:38px; padding:5px 10px; font-size:14px; font-weight:600; }
  .row { display:flex; flex-wrap:wrap; gap:8px; }
  .row .btn { flex:1 1 0; min-width:120px; }
  .sw { width:16px; height:16px; border-radius:4px; border:1px solid var(--border); display:inline-block; }
  .picker { position:relative; }
  .picker input[type=color] { position:absolute; inset:0; width:100%; height:100%; opacity:0; cursor:pointer; border:0; padding:0; }
  .grid4.tg { grid-template-columns:repeat(4, 1fr); gap:10px; }
</style>
</head>
<body>
<div id="root"></div>
<script>
  const root = document.getElementById("root");
  let args = {}, kind = null, count = 0;
  const esc = s => String(s == null ? "" : s).replace(/[&<>"]/g, c => ({ "&":"&amp;", "<":"&lt;", ">":"&gt;", '"':"&quot;" }[c]));

  // ---- talking to Streamlit (a component receives messages through postMessage) ----
  function post(type, extra) { window.parent.postMessage(Object.assign({ isStreamlitMessage:true, type:type }, extra || {}), "*"); }
  function setValue(v) { post("streamlit:setComponentValue", { value:v, dataType:"json" }); }
  function resize() { post("streamlit:setFrameHeight", { height: kind === "chrome" ? 0 : Math.ceil(root.getBoundingClientRect().height) + 4 }); }
  new ResizeObserver(resize).observe(root);

  // ---- follow the page's theme: copy its colour variables into this frame ----
  const VARS = ["--bg","--surface","--text","--muted","--border","--accent","--accent-ink","--chk-img"];
  function parentDoc() { try { return window.parent.document; } catch (e) { return null; } }
  function syncTheme() {
    const doc = parentDoc(); if (!doc) return;
    const cs = window.parent.getComputedStyle(doc.documentElement);
    VARS.forEach(v => { const val = cs.getPropertyValue(v); if (val) document.documentElement.style.setProperty(v, val); });
    if (cs.colorScheme) document.documentElement.style.colorScheme = cs.colorScheme;
  }
  (function watchTheme() {
    const doc = parentDoc(); if (!doc) return;
    syncTheme();
    new MutationObserver(syncTheme).observe(doc.documentElement, { attributes:true, attributeFilter:["data-theme"] });
    window.matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => setTimeout(syncTheme, 60));
  })();

  const ICON = {
    upload: '<svg viewBox="0 0 24 24"><path d="M12 16V4M7 9l5-5 5 5M4 16v3a1 1 0 0 0 1 1h14a1 1 0 0 0 1-1v-3"/></svg>',
    paste: '<svg viewBox="0 0 24 24"><rect x="6" y="5" width="12" height="16" rx="2"/><path d="M9 5V4a1 1 0 0 1 1-1h4a1 1 0 0 1 1 1v1"/></svg>',
    camera: '<svg viewBox="0 0 24 24"><path d="M4 8h3l2-3h6l2 3h3a1 1 0 0 1 1 1v9a1 1 0 0 1-1 1H4a1 1 0 0 1-1-1V9a1 1 0 0 1 1-1z"/><circle cx="12" cy="13" r="3.5"/></svg>',
    plus: '<svg viewBox="0 0 24 24"><path d="M12 5v14M5 12h14"/></svg>'
  };
  const FILE_ACCEPT = "image/*,.heic,.heif,.tif,.tiff,.bmp,.gif,.webp,.jfif";
  const fileInput = document.createElement("input");
  fileInput.type = "file"; fileInput.accept = FILE_ACCEPT; fileInput.hidden = true;
  document.body.appendChild(fileInput);

  // =========================== intake: the photo box ===========================
  const intake = { camRatio:4/3, chooser:false, camera:false, facing:"user", loading:false, stream:null, msg:"", lastPreview:null, lastError:null, pick:null };

  function stopCamera() { if (intake.stream) { intake.stream.getTracks().forEach(t => t.stop()); intake.stream = null; } }

  function sendFile(file) {
    if (!file) return;
    const okName = /\.(heic|heif|tif|tiff|bmp|gif|webp|jfif|jpe?g|png)$/i.test(file.name || "");
    if (!/^image\//.test(file.type || "") && !okName) { intake.msg = "That file is not a picture."; renderIntake(); return; }
    if (file.size > 100 * 1024 * 1024) { intake.msg = "That file is larger than 100 MB. Please choose a smaller one."; renderIntake(); return; }
    intake.loading = true; intake.msg = ""; intake.camera = false; stopCamera(); renderIntake();
    const reader = new FileReader();
    reader.onload = () => { count += 1; setValue({ image:reader.result, name:file.name || "photo", n:Date.now() + "-" + count }); };
    reader.onerror = () => { intake.loading = false; intake.msg = "That file could not be read."; renderIntake(); };
    reader.readAsDataURL(file);
  }

  async function pasteClick() {
    try {
      const items = await navigator.clipboard.read();
      for (const item of items) {
        const type = item.types.find(t => t.indexOf("image/") === 0);
        if (type) { const blob = await item.getType(type); sendFile(new File([blob], "pasted-image." + type.split("/")[1], { type:type })); return; }
      }
      intake.msg = "There is no picture on the clipboard. Copy a picture first, then try again.";
    } catch (err) {
      intake.msg = "Press Ctrl+V (Cmd+V on a Mac) now to paste your picture.";
    }
    renderIntake();
    const box = document.getElementById("box"); if (box) box.focus();
  }

  function onPaste(event) {
    if (kind !== "intake") return;
    const data = event.clipboardData || window.clipboardData;
    if (!data || !data.items) return;
    for (const item of data.items) {
      if (item.kind === "file" && item.type.indexOf("image/") === 0) {
        const file = item.getAsFile(); if (!file) continue;
        sendFile(new File([file], file.name && file.name !== "image.png" ? file.name : "pasted-image." + item.type.split("/")[1], { type:item.type }));
        event.preventDefault(); return;
      }
    }
  }

  async function startCamera() {
    stopCamera();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      intake.msg = "The camera needs a secure connection (HTTPS or localhost). Use Upload photo instead."; intake.camera = false; renderIntake(); return;
    }
    try {
      intake.stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: intake.facing }, width: { ideal: 1920 }, height: { ideal: 1080 } }, audio: false });
      const video = document.getElementById("video");
      if (video) {
        video.srcObject = intake.stream; video.classList.toggle("mirror", intake.facing === "user");
        video.addEventListener("loadedmetadata", () => {     // match the box to the camera's real shape
          if (video.videoWidth && video.videoHeight) {
            intake.camRatio = video.videoWidth / video.videoHeight;
            const box = document.getElementById("box"); if (box) box.style.cssText = boxStyle(intake.camRatio);
            resize();
          }
        }, { once:true });
      }
    } catch (err) {
      intake.camera = false; intake.msg = "The camera could not be opened. Allow camera access in your browser, or use Upload photo.";
      renderIntake();
    }
  }

  function snap() {
    const video = document.getElementById("video");
    if (!video || !video.videoWidth) return;
    const canvas = document.createElement("canvas");
    canvas.width = video.videoWidth; canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    count += 1;
    intake.loading = true; intake.camera = false; stopCamera(); renderIntake();
    setValue({ image: canvas.toDataURL("image/jpeg", 0.92), name: "camera-photo", n: Date.now() + "-" + count });
  }

  // The box takes the shape of the photo, so there is never empty checkerboard around it.
  function boxStyle(ratio) {
    const width = Math.round(Math.min(340, 400 * ratio));
    return 'width:min(100%,' + width + 'px);aspect-ratio:' + ratio + ';';
  }

  function renderIntake() {
    const hasPhoto = !!args.preview;
    const photoRatio = (args.pw && args.ph) ? args.pw / args.ph : 1;
    const style = intake.camera ? boxStyle(intake.camRatio) : (hasPhoto && !intake.chooser ? boxStyle(photoRatio) : '');
    let html = '<div class="box' + (intake.camera ? ' cam' : '') + '" id="box" tabindex="0" style="' + style + '">';
    if (intake.camera) {
      html += '<video id="video" autoplay playsinline muted></video><div class="camrow">' +
        '<button class="btn sm' + (intake.facing === "user" ? ' on' : '') + '" data-act="front">Front</button>' +
        '<button class="btn sm' + (intake.facing === "environment" ? ' on' : '') + '" data-act="back">Back</button>' +
        '<button class="btn sm primary" data-act="snap">Take picture</button>' +
        '<button class="btn sm" data-act="closecam">Close</button></div>';
    } else if (hasPhoto && !intake.chooser) {
      html += '<img class="shot" src="' + esc(args.preview) + '" alt="Your chosen photo">' +
              '<button class="btn change" data-act="change">Change photo</button>';
    } else {
      html += '<div class="stack">' +
        '<button class="btn" data-act="upload">' + ICON.upload + 'Upload photo</button>' +
        '<button class="btn" data-act="paste">' + ICON.paste + 'Paste here</button>' +
        '<button class="btn" data-act="camera">' + ICON.camera + 'Camera</button>' +
        '<div class="hint">or drop a photo here</div>' +
        (hasPhoto ? '<button class="btn sm" data-act="cancel">Keep current photo</button>' : '') + '</div>';
    }
    if (intake.loading) html += '<div class="loading">Loading photo...</div>';
    html += '</div><div class="msg">' + esc(intake.msg) + '</div>';
    root.innerHTML = html;
    if (intake.camera && intake.stream) {
      const video = document.getElementById("video");
      if (video) { video.srcObject = intake.stream; video.classList.toggle("mirror", intake.facing === "user"); }
    }
    const box = document.getElementById("box");
    box.addEventListener("dragover", e => { e.preventDefault(); box.classList.add("drag"); });
    box.addEventListener("dragleave", () => box.classList.remove("drag"));
    box.addEventListener("drop", e => { e.preventDefault(); box.classList.remove("drag");
      const f = e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files[0]; sendFile(f); });
    root.querySelectorAll("[data-act]").forEach(b => b.addEventListener("click", () => {
      const act = b.getAttribute("data-act");
      if (act === "upload") fileInput.click();
      else if (act === "paste") pasteClick();
      else if (act === "camera") { intake.camera = true; intake.msg = ""; renderIntake(); startCamera(); }
      else if (act === "change") { intake.chooser = true; intake.msg = ""; renderIntake(); }
      else if (act === "cancel") { intake.chooser = false; renderIntake(); }
      else if (act === "front" || act === "back") { intake.facing = act === "front" ? "user" : "environment"; renderIntake(); startCamera(); }
      else if (act === "snap") snap();
      else if (act === "closecam") { intake.camera = false; stopCamera(); renderIntake(); }
    }));
    resize();
  }

  function onIntakeArgs() {
    const previewChanged = (args.preview || null) !== intake.lastPreview;
    const errorChanged = (args.error || null) !== intake.lastError;
    if (previewChanged || errorChanged) {
      intake.lastPreview = args.preview || null; intake.lastError = args.error || null;
      intake.loading = false; intake.chooser = false;
      intake.msg = args.error || "";
    }
    renderIntake();
  }

  // ============================ options: choices + run ============================
  const opt = { upscale:2, sharpen:true, trim:true, refine:false, smart:true, detail:false, bw:false, describe:"", descOpen:false, run:0, mode:"remove", pending:0 };
  let describeTimer = null;
  function emitOpts() { setValue({ upscale:opt.upscale, sharpen:opt.sharpen, trim:opt.trim, refine:opt.refine, smart:opt.smart, detail:opt.detail, bw:opt.bw, describe:opt.describe, run:opt.run, mode:opt.mode }); }

  function renderOpts() {
    if (opt.pending && (args.done || 0) >= opt.pending) opt.pending = 0;
    const toggles = [["sharpen", "Sharpen and improve colors"], ["trim", "Clean up edges"],
                     ["refine", "Refine hair, fur and leaves"], ["smart", "Smart cutout"]];
    const second = [["bw", "Convert to black and white"]];
    const toggleButton = ([key, label]) => '<button class="btn' + (opt[key] ? ' on' : '') +
      '" data-tg="' + key + '" aria-pressed="' + opt[key] + '">' + label + '</button>';
    let html = '<div class="opts"><span class="lbl">Upscale</span><div class="scale" id="scale" role="slider" tabindex="0" ' +
      'aria-label="Upscale" aria-valuemin="1" aria-valuemax="4" aria-valuenow="' + opt.upscale + '" aria-valuetext="' + opt.upscale + 'x">' +
      '<div class="rail"></div><div class="fill" style="width:calc((100% - 38px) * ' + ((opt.upscale - 1) / 3) + ')"></div>';
    [1, 2, 3, 4].forEach(n => {
      html += '<span class="dot' + (n < opt.upscale ? ' done' : '') + (n === opt.upscale ? ' on' : '') + '" data-up="' + n +
              '" style="left:calc(19px + (100% - 38px) * ' + ((n - 1) / 3) + ')">' + n + 'x</span>';
    });
    html += '</div>' +
            '<span class="lbl">Finishing</span><div class="grid4 tg" role="group" aria-label="Finishing">';
    html += toggles.map(toggleButton).join('') + '</div><div class="tg2">' + second.map(toggleButton).join('') + '</div>';
    if (args.ai) {
      html += '<button class="dtoggle" id="dtoggle" aria-expanded="' + (opt.descOpen ? 'true' : 'false') + '" aria-controls="dpanel">' +
        '<span>Describe what to remove or keep' + (!opt.descOpen && opt.describe.trim() ? ' (added)' : '') + '</span>' +
        '<svg viewBox="0 0 24 24" aria-hidden="true"><path d="M6 9l6 6 6-6"/></svg></button>' +
        '<div id="dpanel"' + (opt.descOpen ? '' : ' hidden') + '><div class="descwrap"><textarea id="desc" maxlength="300" data-gramm="false" data-gramm_editor="false" data-enable-grammarly="false" ' + (opt.smart ? '' : 'disabled ') +
        'placeholder="For example: remove the plant on the left and keep my shoes">' + esc(opt.describe) + '</textarea>' +
        '<button class="btn primary apply" id="apply"' + (!args.has_photo || opt.pending || !opt.smart || !opt.describe.trim() ? ' disabled' : '') + '>' +
        (opt.pending && opt.mode === "remove" ? 'Working...' : 'Apply') + '</button></div>' +
        '<p class="note">' + (opt.smart ? 'Smart cutout sends a smaller copy of your photo to Google to understand it. Turn it off to keep the photo on this server.' : 'Smart cutout is off, so the description is ignored.') + '</p></div>';
    }
    const disabled = !args.has_photo || opt.pending;
    html += '<div class="runrow"><button class="btn primary run" data-run="remove"' + (disabled ? ' disabled' : '') + '>' + (opt.pending && opt.mode === "remove" ? 'Working...' : 'Remove background') + '</button>' +
            '<button class="btn run" data-run="remaster"' + (disabled ? ' disabled' : '') + '>' + (opt.pending && opt.mode === "remaster" ? 'Working...' : (opt.upscale > 1 ? 'Enhance' : 'Enhance and upscale')) + '</button></div></div>';
    root.innerHTML = html;
    const scale = document.getElementById("scale");
    const setUp = (n, send) => {
      n = Math.min(4, Math.max(1, n));
      if (n !== opt.upscale) {
        opt.upscale = n;
        scale.setAttribute("aria-valuenow", n); scale.setAttribute("aria-valuetext", n + "x");
        scale.querySelector(".fill").style.width = "calc((100% - 38px) * " + ((n - 1) / 3) + ")";
        scale.querySelectorAll(".dot").forEach(d => { const v = +d.getAttribute("data-up");
          d.classList.toggle("on", v === n); d.classList.toggle("done", v < n); });
        const rem = root.querySelector('[data-run="remaster"]');       // its wording depends on the scale
        if (rem && !opt.pending) rem.textContent = n > 1 ? "Enhance" : "Enhance and upscale";
      }
      if (send) emitOpts();
    };
    const fromPointer = e => { const r = scale.getBoundingClientRect();
      setUp(Math.round((e.clientX - r.left - 19) / (r.width - 38) * 3) + 1, false); };
    let dragging = false, startScale = opt.upscale;
    scale.addEventListener("pointerdown", e => { dragging = true; startScale = opt.upscale; scale.setPointerCapture(e.pointerId); fromPointer(e); });
    scale.addEventListener("pointermove", e => { if (dragging) fromPointer(e); });
    const endDrag = () => { if (dragging) { dragging = false; emitOpts(); } };
    scale.addEventListener("pointerup", endDrag); scale.addEventListener("pointercancel", endDrag);
    scale.addEventListener("keydown", e => {
      const step = { ArrowLeft:-1, ArrowDown:-1, ArrowRight:1, ArrowUp:1 }[e.key];
      if (step) { e.preventDefault(); setUp(opt.upscale + step, true); }
      else if (e.key === "Home") { e.preventDefault(); setUp(1, true); }
      else if (e.key === "End") { e.preventDefault(); setUp(4, true); }
    });
    root.querySelectorAll("[data-tg]").forEach(b => b.addEventListener("click", () => { const k = b.getAttribute("data-tg"); opt[k] = !opt[k]; emitOpts(); renderOpts(); }));
    const toggle = document.getElementById("dtoggle");
    if (toggle) toggle.addEventListener("click", () => {
      const field = document.getElementById("desc"); if (field) opt.describe = field.value;
      opt.descOpen = !opt.descOpen; renderOpts();
      if (opt.descOpen) { const f = document.getElementById("desc"); if (f && !f.disabled) f.focus(); }
    });
    const desc = document.getElementById("desc");
    if (desc) {
      desc.addEventListener("input", () => {
        opt.describe = desc.value; clearTimeout(describeTimer); describeTimer = setTimeout(emitOpts, 600);
        const apply = document.getElementById("apply"); if (apply) apply.disabled = !args.has_photo || opt.pending || !desc.value.trim();
      });
      const apply = document.getElementById("apply");
      if (apply) apply.addEventListener("click", () => startRun("remove"));
      desc.addEventListener("blur", () => { clearTimeout(describeTimer); emitOpts(); });
    }
    root.querySelectorAll("[data-run]").forEach(btn => btn.addEventListener("click", () => startRun(btn.getAttribute("data-run"))));
    fitToggles();
    resize();
  }

  // Start a run (Remove background, Apply or Enhance) and bring the progress picture into view.
  function startRun(mode) {
    const d = document.getElementById("desc"); if (d) opt.describe = d.value;
    opt.mode = mode;
    opt.run += 1; opt.pending = opt.run; emitOpts(); renderOpts();
    let tries = 0;
    const timer = setInterval(() => {
      const doc = parentDoc(), stage = doc && doc.getElementById("a2a-stage");
      if (stage) { clearInterval(timer); stage.scrollIntoView({ behavior:"smooth", block:"center" }); }
      else if (++tries > 40) clearInterval(timer);        // give up after about 8 seconds
    }, 200);
  }

  // Every toggle button has the same size; only the text inside is shrunk until it fits.
  function fitToggles() {
    root.querySelectorAll(".grid4.tg .btn, .tg2 .btn").forEach(b => {
      let size = 13;
      b.style.fontSize = size + "px";
      while (size > 8 && (b.scrollHeight > b.clientHeight + 1 || b.scrollWidth > b.clientWidth + 1)) {
        size -= 0.5; b.style.fontSize = size + "px";
      }
    });
  }
  window.addEventListener("resize", () => { if (kind === "options") fitToggles(); });

  // ============================ bgpick: background chooser ============================
  const pick = { kind:null, color:"#ffffff", picking:false };
  function emitPick(extra) { count += 1; setValue(Object.assign({ kind:pick.kind, color:pick.color, n:Date.now() + "-" + count }, extra || {})); }

  function refreshPick() {
    root.querySelectorAll("[data-kind]").forEach(b => b.classList.toggle("on", b.getAttribute("data-kind") === pick.kind));
    const sw = root.querySelector(".sw"); if (sw) sw.style.background = pick.color;
  }

  function renderPick() {
    const preview = args.mode === "preview";
    if (!pick.kind) pick.kind = preview ? "checker" : "color";
    const names = preview ? [["checker", "Checkerboard"], ["dark", "Dark"]] : [];
    let html = '<div class="row" role="group" aria-label="Background">';
    names.forEach(([k, label]) => { html += '<button class="btn" data-kind="' + k + '">' + label + '</button>'; });
    html += '<label class="btn picker" data-kind="color"><span class="sw"></span>Color<input type="color" id="colorin" aria-label="Pick a colour"></label>' +
            '<button class="btn" data-kind="image" data-file="1">' + (preview ? 'Upload' : 'Browse') + '</button></div>';
    root.innerHTML = html;
    const colorIn = document.getElementById("colorin"); colorIn.value = pick.color;
    colorIn.addEventListener("input", () => { pick.kind = "color"; pick.color = colorIn.value; refreshPick(); emitPick(); });
    root.querySelectorAll("button[data-kind]").forEach(b => b.addEventListener("click", () => {
      const k = b.getAttribute("data-kind");
      if (b.hasAttribute("data-file")) { fileInput.click(); return; }
      pick.kind = k; refreshPick(); emitPick();
    }));
    refreshPick(); resize();
  }

  fileInput.addEventListener("change", () => {
    const file = fileInput.files && fileInput.files[0]; fileInput.value = "";
    if (!file) return;
    if (kind === "intake") { sendFile(file); return; }
    if (kind === "bgpick") {
      if (file.size > 60 * 1024 * 1024) return;
      const reader = new FileReader();
      reader.onload = () => { pick.kind = "image"; refreshPick(); emitPick({ image:reader.result, name:file.name }); };
      reader.readAsDataURL(file);
    }
  });

  // ================== chrome: theme, share, scroll progress for the page ==================
  function initChrome() {
    const doc = parentDoc(); if (!doc) return;
    const win = doc.defaultView, html = doc.documentElement;
    try { const saved = win.localStorage.getItem("a2a-theme"); if (saved === "dark" || saved === "light") html.setAttribute("data-theme", saved); } catch (e) {}
    const effective = () => html.getAttribute("data-theme") || (win.matchMedia("(prefers-color-scheme: dark)").matches ? "dark" : "light");
    const toast = text => {
      const t = doc.createElement("div"); t.className = "toast"; t.textContent = text; doc.body.appendChild(t); setTimeout(() => t.remove(), 2200);
    };
    const share = () => {
      let url = ""; try { url = window.top.location.href; } catch (e) { try { url = win.location.href; } catch (e2) {} }
      url = url.split("#")[0];
      if (navigator.share) { navigator.share({ title:"A2A BG.Remove", text:"Remove the background from any photo.", url:url }).catch(() => {}); return; }
      const copied = () => toast("Link copied");
      if (navigator.clipboard && navigator.clipboard.writeText) navigator.clipboard.writeText(url).then(copied).catch(() => toast(url));
      else toast(url);
    };
    if (doc.__a2a) { doc.removeEventListener("click", doc.__a2a.click, true); doc.removeEventListener("scroll", doc.__a2a.scroll, true); }
    const click = e => {
      const b = e.target && e.target.closest ? e.target.closest("[data-action]") : null; if (!b) return;
      const act = b.getAttribute("data-action");
      if (act === "theme") { const next = effective() === "dark" ? "light" : "dark"; html.setAttribute("data-theme", next); try { win.localStorage.setItem("a2a-theme", next); } catch (e2) {} }
      if (act === "share") share();
    };
    const scroll = e => {
      const t = e.target;
      const el = t === doc ? doc.scrollingElement : (t.matches && t.matches('[data-testid="stMain"], section.main, .main') ? t : null);
      if (!el) return;
      const max = el.scrollHeight - el.clientHeight;
      html.style.setProperty("--scroll", (max > 0 ? Math.min(1, Math.max(0, el.scrollTop / max)) : 0).toFixed(4));
    };
    doc.addEventListener("click", click, true); doc.addEventListener("scroll", scroll, true);
    doc.__a2a = { click:click, scroll:scroll };
  }

  // ===================================== start =====================================
  document.addEventListener("paste", onPaste);
  try { const pd = parentDoc(); if (pd) pd.addEventListener("paste", onPaste); } catch (e) {}
  window.addEventListener("pagehide", stopCamera);

  window.addEventListener("message", function (event) {
    if (event.source !== window.parent) return;       // ignore messages from anywhere else
    const d = event.data;
    if (!d || d.type !== "streamlit:render") return;
    const first = kind === null;
    args = d.args || {}; kind = args.kind || "intake";
    if (first) syncTheme();
    if (kind === "intake") onIntakeArgs();
    else if (kind === "options") renderOpts();
    else if (kind === "bgpick") { if (first) renderPick(); }
    else if (kind === "chrome") { if (first) initChrome(); root.innerHTML = ""; resize(); }
  });
  post("streamlit:componentReady", { apiVersion: 1 });
</script>
</body>
</html>
"""


@st.cache_resource(show_spinner=False)
def ui_component():
    """Write the widgets page to a private temp folder once and register it with Streamlit."""
    folder = Path(tempfile.mkdtemp(prefix="background_remover_ui_"))   # unique, owner-only folder
    (folder / "index.html").write_text(UI_HTML, encoding="utf-8")
    # The name carries a fingerprint of the page, so a browser never reuses an older copy after an update.
    fingerprint = hashlib.sha1(UI_HTML.encode("utf-8")).hexdigest()[:10]
    return components.declare_component(f"background_remover_ui_{fingerprint}", path=str(folder))


# ---------------------------------------------------------------------------
# 6. The page
# ---------------------------------------------------------------------------
def decode_image_value(value) -> bytes | None:
    """Turn the {"image": "data:image/...;base64,XXXX"} value from a widget into bytes."""
    if isinstance(value, dict) and value.get("image"):
        try:
            return base64.b64decode(str(value["image"]).split(",", 1)[1])
        except (ValueError, IndexError):
            return None
    return None


def handle_new_photo(shot) -> None:
    """When the photo box reports a new picture, remember it and refresh the page."""
    state = st.session_state
    if not (isinstance(shot, dict) and shot.get("image") and shot.get("n") != state.get("seen_photo")):
        return
    state["seen_photo"] = shot["n"]
    raw = decode_image_value(shot)
    try:
        if raw is None:
            raise ImageReadError("The picture could not be read. Please try again.")
        preview, preview_w, preview_h = make_input_preview(raw)
    except ImageReadError as exc:
        state["photo_error"] = str(exc)
        st.rerun()
        return
    state.update(photo=raw, photo_name=str(shot.get("name") or "photo"), preview_uri=preview,
                 preview_w=preview_w, preview_h=preview_h, photo_error=None, result=None, show_bg=False, run_error=None)
    st.rerun()


def run_removal(opts: dict, stage=None) -> None:
    """Run the background removal when the Remove background button has been pressed."""
    state = st.session_state
    try:
        run = int(opts.get("run", 0))
    except (TypeError, ValueError):
        return
    if run <= state.get("last_run", 0) or not state.get("photo"):
        return
    state["last_run"] = run
    remaster = opts.get("mode") == "remaster"
    t_run = time.perf_counter()
    failure: Exception | None = None
    shown_original = state.get("preview_uri")
    shown_size = (state.get("preview_w") or 4, state.get("preview_h") or 3)
    if stage is not None and shown_original:       # the waiting picture appears at once
        stage.markdown(stage_html(shown_original, shown_size, label="Enhancing your photo" if remaster else "Removing the background"),
                       unsafe_allow_html=True)
    try:
        upscale = min(4, max(1, int(opts.get("upscale", 2))))
        grayscale = bool(opts.get("bw", False))
        smart = bool(opts.get("smart", True))
        sharpen, trim, refine = bool(opts.get("sharpen", True)), bool(opts.get("trim", True)), bool(opts.get("refine", False))
        model = DETAIL_MODEL if (opts.get("detail") and not LOW_MEMORY) else DEFAULT_MODEL
        # Each step down uses less memory or fewer parts. A photo that fails once is tried again
        # in a simpler way, so one weak step never rejects it.
        if remaster:
            first = upscale if upscale > 1 else 2    # at 1x the button reads "Enhance and upscale"
            attempts = [(first, None), (1, 1280), (1, 896)]
        else:
            attempts = [(upscale, None, smart, sharpen, trim), (min(upscale, 2), 1280, False, sharpen, trim),
                        (1, 896, False, False, False)]
        result = None
        for number, attempt in enumerate(attempts):
            try:
                if remaster:
                    result = run_remaster(state["photo"], attempt[0], grayscale, attempt[1])
                else:
                    result = run_pipeline(state["photo"], model, attempt[0], attempt[3], attempt[4], refine,
                                          attempt[2], str(opts.get("describe", "")), grayscale, attempt[1])
                if number:
                    result["notes"] = list(result.get("notes", [])) + [
                        "This photo needed simpler settings, so some extra steps were skipped."]
                break
            except ImageReadError:
                raise
            except Exception as exc:      # includes MemoryError: try again with less
                failure = exc
                LOG.exception("Processing attempt %d failed", number + 1)
                trim_memory()
        if result is None:
            raise failure if failure else RuntimeError("no result")
        state["result"] = result
        print(f"[a2a] whole run: {time.perf_counter() - t_run:.1f} s", flush=True)
        if stage is not None and shown_original:   # one last sweep carries the original away
            backdrop = "" if remaster else backdrop_css("checker", "#ffffff", None)
            stage.markdown(stage_html(shown_original, shown_size, result["result_uri"], backdrop), unsafe_allow_html=True)
            time.sleep(1.25)
        counter, prefix = ("up_n", "ade-upscale") if remaster else ("cut_n", "ade-cut")
        state[counter] = state.get(counter, 0) + 1
        state["result_name"] = f"{prefix}-{state[counter]}"      # ade-cut-1, ade-cut-2 ... or ade-upscale-1 ...
        state["run_error"] = None
        state["show_bg"] = False
    except ImageReadError as exc:
        state["run_error"] = str(exc)
    except Exception as exc:
        message = ("The photo could not be processed. Please try again, or try a smaller photo. "
                   "If it keeps happening, the app owner can read the cause in the server log.")
        if get_secret("SHOW_ERRORS") == "1":      # owner switch: add SHOW_ERRORS = "1" under Secrets
            message += f"\n\nDetails for the owner: {type(exc).__name__}: {str(exc)[:300]}"
        state["run_error"] = message
    finally:
        if stage is not None and state.get("run_error"):
            stage.empty()
        trim_memory()
    state["done"] = run
    st.rerun()


def render_results(ui) -> None:
    """Preview, download and the optional new background."""
    state = st.session_state
    result = state["result"]
    original_uri = result["original_uri"]      # built once when the result was made
    result_uri = result["result_uri"]

    st.markdown('<div class="section-title">Result</div>', unsafe_allow_html=True)
    if result.get("mode") == "remaster":      # no transparency here, so no backdrop or background choices
        st.markdown('<div class="pair">' + frame_html(original_uri, result["size"], "", "Original")
                    + frame_html(result_uri, result["size"], "", "Enhanced") + "</div>", unsafe_allow_html=True)
        width, height = result["size"]
        st.caption(f"Output size: {width} x {height} px.")
        st.download_button("Download enhanced PNG", data=result["png"],
                           file_name=f"{state.get('result_name', 'ade-upscale-1')}.png", mime="image/png", key="download_remaster")
        return
    st.markdown('<div class="note">Preview background</div>', unsafe_allow_html=True)
    choice = ui(kind="bgpick", mode="preview", key="bgpick_preview", default=None) or {}
    kind = choice.get("kind") if choice.get("kind") in ("checker", "dark", "color", "image") else "checker"
    image_uri = None
    if kind == "image":
        raw = decode_image_value(choice)
        try:
            image_uri = make_background_preview(raw) if raw else state.get("preview_bg_uri")
        except ImageReadError:
            image_uri = state.get("preview_bg_uri")
        state["preview_bg_uri"] = image_uri
        if not image_uri:
            kind = "checker"
    backdrop = backdrop_css(kind, valid_color(choice.get("color", "#ffffff")), image_uri)

    st.markdown(
        '<div class="pair">' + frame_html(original_uri, result["size"], "", "Original")
        + frame_html(result_uri, result["size"], backdrop, "Background removed") + "</div>",
        unsafe_allow_html=True,
    )
    width, height = result["size"]
    st.caption(f"Output size: {width} x {height} px. Saved as a transparent PNG.")
    for note in result.get("notes", []):
        (st.info if note.startswith("Smart cutout") else st.caption)(note)

    stem = state.get("result_name", "ade-cut-1")
    with st.container(key="actions"):
        left, right = st.columns(2)
        with left:
            # The key changes with the state so CSS can outline the button while it is open.
            if st.button("Change background", key="btn_change_bg_on" if state.get("show_bg") else "btn_change_bg_off"):
                state["show_bg"] = not state.get("show_bg")
                st.rerun()
        with right:
            st.download_button("Download PNG", data=result["png"], file_name=f"{stem}.png",
                               mime="image/png", key="download_png")

    if not state.get("show_bg"):
        return
    st.markdown('<div class="section-title">New background</div>', unsafe_allow_html=True)
    pick = ui(kind="bgpick", mode="replace", key="bgpick_replace", default=None) or {}
    color_hex = valid_color(pick.get("color", "#ffffff"))
    background_bytes = decode_image_value(pick) if pick.get("kind") == "image" else None
    try:
        merged = compose(result["png"], color_hex, background_bytes)
    except ImageReadError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"The new background could not be applied ({type(exc).__name__}). Try another picture.")
        return
    st.markdown('<div class="pair">' + frame_html(data_uri(merged["preview"], "image/jpeg"), result["size"], "",
                                                  "With new background") + "</div>", unsafe_allow_html=True)
    st.download_button("Download with new background", data=merged["png"], file_name=f"{stem}-new-background.png",
                       mime="image/png", key="download_composite")


def render_app() -> None:
    state = st.session_state
    state.setdefault("last_run", 0)
    state.setdefault("done", 0)

    st.markdown(f"<style>{build_css()}</style>", unsafe_allow_html=True)
    st.markdown(header_html() + dock_html(), unsafe_allow_html=True)
    ui = ui_component()
    ui(kind="chrome", key="chrome", default=None)   # theme, share and scroll progress

    hero_slot = st.empty()   # filled once the controls have appeared

    shot = ui(kind="intake", preview=state.get("preview_uri"), pw=state.get("preview_w"), ph=state.get("preview_h"),
              error=state.get("photo_error"), key="intake", default=None)
    handle_new_photo(shot)

    opts = ui(kind="options", has_photo=bool(state.get("photo")), ai=ai_available(), detail_ok=not LOW_MEMORY,
              done=state.get("done", 0), remaster_label=REMASTER_LABEL, key="options", default=None)

    demo = demo_images()
    if demo:
        hero_slot.markdown(demo_hero_html(demo["photo"], demo["cutout"], demo["size"], demo.get("flower")),
                           unsafe_allow_html=True)
    else:
        hero_slot.markdown(f'<div class="intro-wrap"><p class="intro-center">{INTRO}</p></div>', unsafe_allow_html=True)

    stage = st.empty()      # the waiting picture and the final sweep appear here
    if isinstance(opts, dict):
        run_removal(opts, stage)
    if state.get("run_error"):
        st.error(state["run_error"])
    if state.get("result"):
        render_results(ui)

    st.markdown(footer_html(), unsafe_allow_html=True)
    model_store()   # last, so the page appears first; the default model then loads in the background


def main() -> None:
    st.set_page_config(page_title="A2A BG.Remove", layout="centered", initial_sidebar_state="collapsed")
    render_app()


# Streamlit runs this file as "__main__", so main() starts the page. Importing the file
# from a test script does not start it.
if __name__ == "__main__":
    main()
