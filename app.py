"""
Background Remover
==================
A single-file Streamlit app that removes the background from any photo with
`rembg`, cleans and upscales the result with Pillow, and lets the user download
a true transparent RGBA (red, green, blue, alpha) PNG.

Run it with:  streamlit run app.py

How the file is organised (top to bottom):
    1. Imports and constants (links, model list, size limits)
    2. Image helpers: open, normalize, resize, enhance, save
    3. Cached processing functions (so a rerun does not redo heavy work)
    4. HTML and CSS builders for the previews, scrollbar and footer
    5. The input component (camera and clipboard paste, a tiny web page that talks to Streamlit)
    6. The page itself: main()

Streamlit reruns this whole script from top to bottom every time the user
touches a widget. That is why the expensive work is wrapped in caches.
"""

# This line lets us write type hints such as `bytes | None` on older Python
# versions. It changes nothing at run time.
from __future__ import annotations

import base64
import io
import re
import tempfile
from dataclasses import dataclass           # a short way to define a data-holding class
from datetime import datetime
from functools import lru_cache             # remembers the result of a function call
from html import escape                     # makes text safe to place inside HTML
from pathlib import Path
from urllib.parse import quote              # percent-encodes text for use inside a URL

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
# Replace these three placeholders with your real links before publishing.
PORTFOLIO_URL = "https://aachar-0.github.io/"
LINKEDIN_URL = "https://www.linkedin.com/in/anade-archyphilus-acharo-9b83a5324/"
SOURCE_CODE_URL = "https://github.com/AAchar-0/background-remover"
OWNER_NAME = "Anade A'Acharo"

# File types the uploader offers. A list of plain strings.
ACCEPTED_TYPES = ["jpg", "jpeg", "jfif", "png", "webp", "bmp", "gif", "tif", "tiff", "heic", "heif"]

# A dict maps a friendly label (shown to the user) to the real rembg model name.
MODELS = {
    "Balanced detail (recommended)": "isnet-general-use",
    "Standard": "u2net",
    "People and portraits": "u2net_human_seg",
    "Fast and light": "u2netp",
    "Highest quality (slow, large download)": "birefnet-general",
}

# Instead of rejecting big pictures, the app quietly works at a safe size.
MAX_WORK_SIDE = 4096       # longest side (pixels) fed to the model
OUTPUT_MAX_SIDE = 6000     # longest side (pixels) after upscaling
MATTING_MAX_SIDE = 2400    # edge refinement is only used up to this size
PREVIEW_SIDE = 1400        # longest side (pixels) of the on-screen previews

DEFAULT_MODEL_LABEL = next(iter(MODELS))   # the first entry of the dict

# Folder of this file, used to find the example photo shown at the top of the page.
APP_DIR = Path(__file__).resolve().parent
DEMO_PHOTO = APP_DIR / "assets" / "demo.jpg"
DEMO_CUTOUT = APP_DIR / "assets" / "demo_cutout.png"

SOURCE_UPLOAD = "Upload a photo"
SOURCE_SELFIE = "Selfie (front camera)"
SOURCE_BACK = "Back camera"
SOURCES = [SOURCE_UPLOAD, SOURCE_SELFIE, SOURCE_BACK]   # the first item is the default

# Pillow settings applied once when the script loads.
# Pillow warns above 100 million pixels and refuses above 200 million. Normal photos are far
# below this. The limit stops a tiny crafted file from using all of the server's memory.
Image.MAX_IMAGE_PIXELS = 100_000_000
ImageFile.LOAD_TRUNCATED_IMAGES = True  # accept files that are cut off at the end

# iPhone HEIC (High Efficiency Image Container) support is optional.
try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
except ImportError:
    pass  # the app still works, HEIC files will just show a readable error


class ImageReadError(Exception):
    """Raised when a file cannot be turned into a usable picture.

    Making our own exception class lets the page catch exactly this problem
    and show a friendly message, instead of a crash.
    """


@dataclass(frozen=True)
class Settings:
    """The quality options chosen by the user. `frozen=True` makes it read-only."""

    model_label: str
    upscale: int
    enhance: bool
    trim_edges: bool
    refine_edges: bool

    @property
    def model_name(self) -> str:
        """A property is read like a variable but runs code: settings.model_name"""
        return MODELS[self.model_label]


# ---------------------------------------------------------------------------
# 2. Image helpers
# ---------------------------------------------------------------------------
def open_image(data: bytes) -> Image.Image:
    """Decode raw file bytes into a Pillow image, or raise ImageReadError."""
    if not data:
        raise ImageReadError("The file is empty. Please choose a different photo.")
    try:
        img = Image.open(io.BytesIO(data))   # BytesIO lets Pillow read from memory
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
        # `from exc` keeps the original error attached for debugging.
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
    if peak > 255.0 or peak <= 1.0:          # only rescale when values are outside 0-255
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
            pass   # a broken profile is not worth failing for; use the plain conversion
    return img.convert("RGB")


def normalize(img: Image.Image) -> Image.Image:
    """Return a plain 8-bit RGB picture that is upright and in a safe colour mode.

    Handles: EXIF (Exchangeable Image File Format) rotation, CMYK, palette (P),
    grayscale, 16-bit, and pictures that already contain transparency.
    """
    img = ImageOps.exif_transpose(img)   # rotate/flip according to the camera's tag
    if img.mode in ("I;16", "I;16L", "I;16B", "I", "F"):
        img = _scale_to_8bit(img)

    has_alpha = img.mode in ("RGBA", "LA", "PA", "RGBa", "La") or (
        img.mode == "P" and "transparency" in img.info
    )
    if has_alpha:
        # Put see-through pictures on white so the model sees a normal photo.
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
    small = img.copy()                       # thumbnail() edits in place, so copy first
    small.thumbnail((max_side, max_side), Image.Resampling.LANCZOS)
    return small


def to_png_bytes(img: Image.Image) -> bytes:
    """Encode an image as PNG bytes. RGBA images keep their transparency."""
    buffer = io.BytesIO()
    img.save(buffer, format="PNG", compress_level=6)
    return buffer.getvalue()


def to_jpeg_bytes(img: Image.Image) -> bytes:
    """Encode an RGB image as JPEG bytes (used only for opaque previews)."""
    buffer = io.BytesIO()
    img.convert("RGB").save(buffer, format="JPEG", quality=90)
    return buffer.getvalue()


def finish_cutout(
    rgb: Image.Image, alpha: Image.Image, upscale: int, enhance: bool, trim_edges: bool
) -> Image.Image:
    """Upscale, sharpen and clean the cutout, then merge colour and transparency.

    The colour picture and the transparency mask (alpha) are treated separately.
    That avoids dark halos that appear when transparent pixels are resized together
    with visible ones.
    """
    width, height = rgb.size
    scale = 1.0
    if upscale > 1:
        scale = min(float(upscale), OUTPUT_MAX_SIDE / max(width, height))

    if scale > 1.01:
        new_size = (round(width * scale), round(height * scale))
        rgb = rgb.resize(new_size, Image.Resampling.LANCZOS)
        alpha = alpha.resize(new_size, Image.Resampling.BICUBIC)

    if enhance:
        radius = 1.0 + 0.5 * max(scale - 1.0, 0.0)   # larger enlargements need a wider sharpen
        rgb = rgb.filter(ImageFilter.UnsharpMask(radius=radius, percent=70, threshold=2))
        rgb = ImageEnhance.Contrast(rgb).enhance(1.03)
        rgb = ImageEnhance.Color(rgb).enhance(1.04)

    if trim_edges:
        # Shrink the mask by about one pixel to drop leftover background colour,
        # then soften it so the edge looks natural rather than jagged.
        alpha = alpha.filter(ImageFilter.MinFilter(3)).filter(ImageFilter.GaussianBlur(0.8))

    # A lambda is a tiny one-line function. This one removes faint specks (below 8)
    # and fills almost-solid areas (above 247).
    alpha = alpha.point(lambda v: 0 if v < 8 else (255 if v > 247 else v))

    result = rgb.convert("RGBA")
    result.putalpha(alpha)
    return result


# ---------------------------------------------------------------------------
# 3. Cached processing
# ---------------------------------------------------------------------------
# A decorator (the @ line) wraps a function with extra behaviour. cache_resource
# keeps ONE shared object alive (here the loaded model). max_entries=1 keeps
# memory use low on small computers.
@st.cache_resource(show_spinner=False, max_entries=1)
def get_session(model_name: str):
    from rembg import new_session   # imported here so the page opens fast

    return new_session(model_name)


# cache_data remembers RETURN VALUES for the same inputs. It can only store plain
# data (bytes, numbers, dicts), which is why this returns a dict, not a custom class.
@st.cache_data(show_spinner=False, max_entries=3)
def process_image(
    data: bytes,
    model_name: str,
    upscale: int,
    enhance: bool,
    trim_edges: bool,
    refine_edges: bool,
) -> dict:
    """Full pipeline: decode, normalize, remove background, enhance, encode."""
    from rembg import remove

    rgb = cap_long_side(normalize(open_image(data)), MAX_WORK_SIDE)
    session = get_session(model_name)

    use_matting = refine_edges and max(rgb.size) <= MATTING_MAX_SIDE
    matting_failed = False
    try:
        cut = remove(
            rgb,
            session=session,
            alpha_matting=use_matting,
            alpha_matting_foreground_threshold=240,
            alpha_matting_background_threshold=10,
            alpha_matting_erode_size=10,
            post_process_mask=True,
        )
    except Exception:
        # try / except / raise: if the optional edge refinement was the problem,
        # retry without it. Otherwise pass the error up to the page.
        if not use_matting:
            raise
        matting_failed = True
        cut = remove(rgb, session=session, post_process_mask=True)

    alpha = cut.getchannel("A")
    final = finish_cutout(rgb, alpha, upscale, enhance, trim_edges)

    return {
        "png": to_png_bytes(final),
        "result_preview": to_png_bytes(make_preview(final)),
        "original_preview": to_jpeg_bytes(make_preview(rgb)),
        "size": final.size,
        "matting_skipped": bool(refine_edges and (not use_matting or matting_failed)),
    }


@st.cache_data(show_spinner=False, max_entries=2)
def compose(png_bytes: bytes, color_hex: str, background_bytes: bytes | None) -> dict:
    """Place the transparent cutout on a solid colour or a chosen background image."""
    subject = Image.open(io.BytesIO(png_bytes)).convert("RGBA")
    if background_bytes:
        background = cap_long_side(normalize(open_image(background_bytes)), OUTPUT_MAX_SIDE)
        # ImageOps.fit crops and scales the background so it exactly fills the subject.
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


# ---------------------------------------------------------------------------
# 4. HTML and CSS builders
# ---------------------------------------------------------------------------
def data_uri(raw: bytes, mime: str) -> str:
    """Embed image bytes directly inside HTML so no temporary files are needed."""
    return f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"


@lru_cache(maxsize=1)   # build the checkerboard tile once, then reuse it
def checker_tile_uri() -> str:
    """A 32x32 two-tone tile. Used as a CSS background (no gradients involved)."""
    tile = Image.new("RGB", (32, 32), (255, 255, 255))
    draw = ImageDraw.Draw(tile)
    for x, y in ((16, 0), (0, 16)):          # tuple unpacking in a for loop
        draw.rectangle([x, y, x + 15, y + 15], fill=(205, 205, 205))
    return data_uri(to_png_bytes(tile), "image/png")


def backdrop_css(dark: bool) -> str:
    if dark:
        return "background-color:#14171c;"
    return (
        f"background-color:#ffffff;background-image:url({checker_tile_uri()});"
        "background-size:32px 32px;"
    )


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
        return data_uri(png_bytes, "image/png")   # fall back if WebP is unavailable


@st.cache_resource(show_spinner=False)
def demo_images() -> dict | None:
    """Load the example photo and its cutout for the animation at the top of the page.

    If assets/demo_cutout.png does not exist yet, it is made once with the real model
    and saved, so every later visit is instant.
    """
    if not DEMO_PHOTO.exists():
        return None
    try:
        photo = DEMO_PHOTO.read_bytes()
        if DEMO_CUTOUT.exists():
            cutout = DEMO_CUTOUT.read_bytes()
        else:
            cutout = process_image(photo, MODELS[DEFAULT_MODEL_LABEL], 1, True, True, False)["png"]
            try:
                DEMO_CUTOUT.write_bytes(cutout)
            except OSError:
                pass   # a read-only disk only means the cutout is rebuilt on the next start
        return {
            "photo": data_uri(photo, "image/jpeg"),
            "cutout": compact_uri(cutout),
            "size": Image.open(io.BytesIO(photo)).size,
        }
    except Exception:
        return None   # the example is decoration, so never let it break the page


def demo_hero_html(photo_uri: str, cutout_uri: str, size: tuple[int, int]) -> str:
    """A looping example: a line sweeps left to right and the background disappears."""
    width, height = size
    return (
        '<div class="demo-wrap">'
        f'<div class="demo" role="img" aria-label="Example photo with its background being removed" '
        f'style="aspect-ratio:{width}/{height};max-width:min(100%,calc(58vh*{width / height:.4f}));'
        f'{backdrop_css(False)}">'
        f'<img src="{cutout_uri}" alt="">'
        f'<img class="before" src="{photo_uri}" alt="">'
        '<div class="bar"></div></div></div>'
    )


# The scrollbar thumb is drawn as a small picture (SVG, Scalable Vector Graphics). A native
# thumb gets taller on long pages, which would stretch a CSS circle into an oval. A picture
# placed in the middle of the thumb stays a true circle at any page length.
# Shape: a circle with the bottom-right corner left square (the same look as
# border-radius: 50% 50% 0% 50%), holding a white circle with the app logo inside.
LOGO_SVG = (
    "<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 100 100'>"
    "<path d='M50 0A50 50 0 0 1 100 50L100 100L50 100A50 50 0 0 1 0 50A50 50 0 0 1 50 0Z' fill='#1f6feb'/>"
    "<circle cx='50' cy='50' r='34' fill='#ffffff'/>"
    "<circle cx='50' cy='41' r='9' fill='#1f6feb'/>"
    "<path d='M32 71a18 18 0 0 1 36 0z' fill='#1f6feb'/></svg>"
)
LOGO_URI = "data:image/svg+xml," + quote(LOGO_SVG)

BASE_CSS = """
.block-container { max-width: 1100px; padding-top: 2.5rem; padding-bottom: 6rem; }
footer { visibility: hidden; }
.stButton > button, .stDownloadButton > button, .stLinkButton > a { border-radius: 6px; }

.home { display: inline-flex; align-items: center; justify-content: center; width: 40px; height: 40px;
        border: 1px solid rgba(128,128,128,.4); border-radius: 6px; color: inherit; text-decoration: none; }
.home:hover { background: rgba(128,128,128,.15); }

.pair { display: grid; grid-template-columns: repeat(auto-fit, minmax(min(100%, 320px), 1fr)); gap: 16px; }
.cell { margin: 0; }
.cell figcaption { text-align: center; font-size: 14px; margin-top: 6px; opacity: .8; }
.frame { position: relative; width: 100%; max-height: 75vh; overflow: hidden;
         border: 1px solid rgba(128,128,128,.4); border-radius: 6px; margin: 0 auto; }
.frame img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }

.demo-wrap { display: flex; justify-content: center; margin: 0 0 1rem; }
.demo { position: relative; width: 100%; overflow: hidden;
        border: 1px solid rgba(128,128,128,.4); border-radius: 6px; }
.demo img { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: contain; }
.demo .before { clip-path: inset(0 0 0 50%); }
.demo .bar { position: absolute; top: 0; bottom: 0; left: 50%; width: 3px; margin-left: -1.5px;
             background: #ffffff; box-shadow: 0 0 0 1px rgba(0,0,0,.3); }
@media (prefers-reduced-motion: no-preference) {
  .demo .before { animation: wipe-photo 7s linear infinite; }
  .demo .bar { animation: wipe-bar 7s linear infinite; }
}
@keyframes wipe-photo {
  0% { clip-path: inset(0 0 0 0%); opacity: 0; }
  8%, 14% { clip-path: inset(0 0 0 0%); opacity: 1; }
  74%, 100% { clip-path: inset(0 0 0 100%); opacity: 1; }
}
@keyframes wipe-bar {
  0%, 13% { left: 0%; opacity: 0; }
  14% { left: 0%; opacity: 1; }
  74% { left: 100%; opacity: 1; }
  76%, 100% { left: 100%; opacity: 0; }
}

.app-footer { position: fixed; left: 0; right: 0; bottom: 0; z-index: 999; box-sizing: border-box;
              display: flex; align-items: center; justify-content: center; gap: 16px;
              padding: 4px 12px calc(4px + env(safe-area-inset-bottom, 0px));
              background: var(--secondary-background-color, #f0f2f6); color: var(--text-color, inherit);
              border-top: 1px solid rgba(128,128,128,.35); font-size: 14px; white-space: nowrap; }
.app-footer nav { display: flex; align-items: center; gap: 6px; }
.app-footer a { color: inherit; text-decoration: underline; text-underline-offset: 3px; padding: 12px 10px; }
@media (max-width: 640px) {
  .app-footer { font-size: 11px; gap: 8px; padding-left: 6px; padding-right: 6px; }
  .app-footer nav { gap: 10px; }
  .app-footer a { padding: 14px 5px; }
}
@media (max-width: 380px) {
  .app-footer { font-size: 10px; gap: 6px; }
  .app-footer nav { gap: 8px; }
  .app-footer a { padding: 14px 4px; }
}
"""


def build_css() -> str:
    """Combine the base CSS with the desktop-only scrollbar styling."""
    # A list of every element that can be the page's scroll container in Streamlit.
    targets = ["html", "body", '[data-testid="stMain"]', '[data-testid="stAppViewContainer"]',
               "section.main", ".main"]
    # Generator expressions inside join() build one long selector list.
    bar = ", ".join(f"{t}::-webkit-scrollbar" for t in targets)
    track = ", ".join(f"{t}::-webkit-scrollbar-track" for t in targets)
    thumb = ", ".join(f"{t}::-webkit-scrollbar-thumb" for t in targets)
    plain = ", ".join(targets)

    scrollbar = f"""
@media (hover: hover) and (pointer: fine) and (min-width: 901px) {{
  {plain} {{ scrollbar-width: auto !important; scrollbar-color: auto !important; }}
  {bar} {{ width: 40px; height: 0; background: transparent; }}
  {track} {{ background: transparent; }}
  {thumb} {{
    background-color: transparent;
    background-image: url("{LOGO_URI}");
    background-repeat: no-repeat;
    background-position: center;
    background-size: 34px 34px;
    border: 0;
    min-height: 44px;
  }}
}}
@-moz-document url-prefix() {{
  @media (min-width: 901px) {{
    {plain} {{ scrollbar-width: thin !important; scrollbar-color: #1f6feb transparent !important; }}
  }}
}}
"""
    return BASE_CSS + scrollbar


HOME_HTML = (
    '<a class="home" href="./" target="_self" aria-label="Home" title="Home">'
    '<svg viewBox="0 0 24 24" width="22" height="22" fill="none" stroke="currentColor" '
    'stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M3 11.5 12 4l9 7.5"/><path d="M5.5 10v10h13V10"/><path d="M10 20v-6h4v6"/>'
    "</svg></a>"
)


def render_footer() -> None:
    """A footer pinned to the bottom of the screen on every device."""
    links = (("Portfolio", PORTFOLIO_URL), ("LinkedIn", LINKEDIN_URL), ("Source code", SOURCE_CODE_URL))
    items = "".join(
        f'<a href="{escape(url, quote=True)}" target="_blank" rel="noopener noreferrer">{label}</a>'
        for label, url in links
    )
    st.markdown(
        f'<div class="app-footer"><span>&copy; {datetime.now().year} {escape(OWNER_NAME)}</span>'
        f"<nav>{items}</nav></div>",
        unsafe_allow_html=True,
    )


# ---------------------------------------------------------------------------
# 5. Input component (camera and clipboard paste)
# ---------------------------------------------------------------------------
# Streamlit's built-in widgets cannot choose the front or back camera and cannot read
# a pasted picture, so this small web page does both with standard browser features.
# It is written to a private temporary folder at start-up and loaded as a component.
INPUT_HTML = r"""<!doctype html>
<html>
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<style>
  html, body { margin: 0; padding: 0; background: transparent; font-family: "Source Sans Pro", Arial, sans-serif; }
  .wrap { max-width: 720px; margin: 0 auto; }
  [hidden] { display: none !important; }
  video { width: 100%; max-height: 70vh; background: #14171c; border-radius: 6px; display: block; }
  video.mirror { transform: scaleX(-1); }
  button { margin-top: 10px; padding: 12px 20px; font-size: 16px; color: #ffffff; background: #1f6feb;
           border: 0; border-radius: 6px; cursor: pointer; }
  button:disabled { opacity: .5; cursor: not-allowed; }
  #box { padding: 16px; text-align: center; font-size: 14px; border: 1px dashed rgba(128,128,128,.8);
         border-radius: 6px; cursor: pointer; outline: none; }
  #box:focus { border: 1px solid #1f6feb; box-shadow: 0 0 0 2px rgba(31,111,235,.35); }
  #msg { margin-top: 8px; font-size: 14px; }
</style>
</head>
<body>
<div class="wrap">
  <div id="cameraPane" hidden>
    <video id="video" autoplay playsinline muted></video>
    <button id="shot" disabled>Take picture</button>
  </div>
  <div id="pastePane" hidden>
    <div id="box" tabindex="0">Paste a picture here: click this box, then press Ctrl+V (Cmd+V on a Mac).</div>
  </div>
  <div id="msg"></div>
</div>
<script>
  const video = document.getElementById("video");
  const shot = document.getElementById("shot");
  const box = document.getElementById("box");
  const msg = document.getElementById("msg");
  const cameraPane = document.getElementById("cameraPane");
  const pastePane = document.getElementById("pastePane");
  const canvas = document.createElement("canvas");
  let stream = null, mode = null, facing = null, count = 0;

  // Streamlit talks to a component through window.postMessage.
  function post(type, extra) {
    window.parent.postMessage(Object.assign({ isStreamlitMessage: true, type: type }, extra || {}), "*");
  }
  function resize() { post("streamlit:setFrameHeight", { height: document.documentElement.scrollHeight }); }
  function stopCamera() { if (stream) { stream.getTracks().forEach(t => t.stop()); stream = null; } }
  function send(dataUrl) {
    count += 1;
    post("streamlit:setComponentValue", { value: { image: dataUrl, n: Date.now() + "-" + count }, dataType: "json" });
  }

  async function startCamera() {
    stopCamera();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      msg.textContent = "The camera needs a secure connection (HTTPS or localhost) and your permission. Use the Upload option instead.";
      resize(); return;
    }
    try {
      stream = await navigator.mediaDevices.getUserMedia({
        video: { facingMode: { ideal: facing }, width: { ideal: 1920 }, height: { ideal: 1080 } },
        audio: false
      });
      video.srcObject = stream;
      video.classList.toggle("mirror", facing === "user");   // mirror only the selfie preview
      shot.disabled = false;
      msg.textContent = "";
    } catch (err) {
      shot.disabled = true;
      msg.textContent = "The camera could not be opened. Allow camera access in your browser, or use the Upload option instead.";
    }
    resize();
  }

  shot.addEventListener("click", function () {
    if (!video.videoWidth) { return; }
    canvas.width = video.videoWidth;
    canvas.height = video.videoHeight;
    canvas.getContext("2d").drawImage(video, 0, 0);
    send(canvas.toDataURL("image/jpeg", 0.92));
    msg.textContent = "Picture taken. The result appears below.";
  });

  // Paste: works with a copied screenshot, a copied picture, or a copied image file.
  function handlePaste(event) {
    if (mode !== "paste") { return; }
    const data = event.clipboardData || window.clipboardData;
    if (!data || !data.items) { return; }
    for (const item of data.items) {
      if (item.kind === "file" && item.type.indexOf("image/") === 0) {
        const file = item.getAsFile();
        if (!file) { continue; }
        const reader = new FileReader();
        reader.onload = function () { send(reader.result); msg.textContent = "Picture pasted. The result appears below."; resize(); };
        reader.readAsDataURL(file);
        event.preventDefault();
        return;
      }
    }
    msg.textContent = "There is no picture on the clipboard. Copy a picture first, then paste.";
    resize();
  }
  document.addEventListener("paste", handlePaste);
  // Also listen on the whole Streamlit page, so Ctrl+V works without clicking the box.
  let parentDoc = null;
  try { parentDoc = window.parent.document; parentDoc.addEventListener("paste", handlePaste); } catch (err) { parentDoc = null; }

  function apply() {
    cameraPane.hidden = (mode !== "camera");
    pastePane.hidden = (mode !== "paste");
    if (mode === "camera") { startCamera(); } else { stopCamera(); msg.textContent = ""; }
    resize();
  }

  window.addEventListener("message", function (event) {
    if (event.source !== window.parent) { return; }    // ignore messages from anywhere else
    const d = event.data;
    if (!d || d.type !== "streamlit:render") { return; }
    if (d.theme && d.theme.textColor) { document.body.style.color = d.theme.textColor; }
    const args = d.args || {};
    const newMode = args.mode === "paste" ? "paste" : "camera";
    const newFacing = args.facing === "environment" ? "environment" : "user";
    if (newMode !== mode || newFacing !== facing) { mode = newMode; facing = newFacing; apply(); }
  });
  video.addEventListener("loadedmetadata", resize);
  window.addEventListener("resize", resize);
  window.addEventListener("pagehide", function () {
    stopCamera();
    if (parentDoc) { try { parentDoc.removeEventListener("paste", handlePaste); } catch (err) {} }
  });
  post("streamlit:componentReady", { apiVersion: 1 });
  resize();
</script>
</body>
</html>
"""


@st.cache_resource(show_spinner=False)
def input_component():
    """Write the input page to a private temp folder once and register it with Streamlit."""
    folder = Path(tempfile.mkdtemp(prefix="background_remover_"))   # unique, owner-only folder
    (folder / "index.html").write_text(INPUT_HTML, encoding="utf-8")
    return components.declare_component("background_remover_input", path=str(folder))


# ---------------------------------------------------------------------------
# 6. The page
# ---------------------------------------------------------------------------
def decode_image_value(value) -> bytes | None:
    """Turn the {"image": "data:image/...;base64,XXXX"} value from the component into bytes."""
    if isinstance(value, dict) and value.get("image"):
        try:
            return base64.b64decode(value["image"].split(",", 1)[1])
        except (ValueError, IndexError):
            return None
    return None


def get_input(source: str) -> tuple[bytes | None, str]:
    """Return (file bytes, file name) from the chosen source, or (None, name)."""
    state = st.session_state   # a dict-like store that survives reruns

    if source == SOURCE_UPLOAD:
        # Streamlit's uploader already accepts drag and drop onto the box, as well as Browse.
        uploaded = st.file_uploader("Choose a photo", type=ACCEPTED_TYPES, key="photo_file")
        pasted = input_component()(mode="paste", key="paste_box", default=None)

        # Whichever arrived most recently (a new upload or a new paste) is the one used.
        if uploaded is not None:
            upload_id = getattr(uploaded, "file_id", uploaded.name)
            if upload_id != state.get("seen_upload"):
                state["seen_upload"] = upload_id
                state["active_input"] = "upload"
        if isinstance(pasted, dict) and pasted.get("n") != state.get("seen_paste"):
            state["seen_paste"] = pasted.get("n")
            state["active_input"] = "paste"

        if state.get("active_input") == "paste":
            raw = decode_image_value(pasted)
            if raw is not None:
                return raw, "pasted-image"
        if uploaded is not None:
            return uploaded.getvalue(), uploaded.name
        return None, "photo"

    facing = "user" if source == SOURCE_SELFIE else "environment"
    shot = input_component()(mode="camera", facing=facing, key=f"camera_{facing}", default=None)
    raw = decode_image_value(shot)
    if raw is not None:
        return raw, "camera-photo"
    return None, "camera-photo"


def read_settings() -> Settings:
    """Draw the quality options and return the chosen values."""
    with st.expander("Quality settings"):
        model_label = st.selectbox(
            "Cutout model",
            list(MODELS),
            index=0,
            help="Balanced detail suits most photos. People and portraits is tuned for people. "
                 "Fast and light uses less memory. Highest quality is slow on older computers.",
        )
        upscale = st.select_slider("Upscale", options=[1, 2, 4], value=2, format_func=lambda n: f"{n}x")
        enhance = st.checkbox("Sharpen and improve colors", value=True)
        trim_edges = st.checkbox("Clean up edges", value=True)
        refine_edges = st.checkbox("Refine hair and fur edges (slower)", value=False)
    return Settings(model_label, upscale, enhance, trim_edges, refine_edges)


def render_background_changer(result: dict, stem: str) -> None:
    """Optional step: put the cutout on a new colour or a picture the user browses for."""
    st.subheader("Background")
    if not st.toggle("Change background", value=False):
        return

    kind = st.radio("New background", ["Solid color", "Image"], horizontal=True)
    color_hex, background_bytes = "#ffffff", None
    if kind == "Solid color":
        color_hex = st.color_picker("Pick a color", "#ffffff")
    else:
        picked = st.file_uploader("Browse for a background image", type=ACCEPTED_TYPES, key="background_file")
        if picked is None:
            st.caption("Browse for the picture you want behind the subject.")
            return
        background_bytes = picked.getvalue()

    try:
        merged = compose(result["png"], color_hex, background_bytes)
    except ImageReadError as exc:
        st.error(str(exc))
        return
    except Exception as exc:
        st.error(f"The new background could not be applied ({type(exc).__name__}). Try another image.")
        return

    st.markdown(
        f'<div class="pair">{frame_html(data_uri(merged["preview"], "image/jpeg"), result["size"], "", "With new background")}</div>',
        unsafe_allow_html=True,
    )
    st.download_button(
        "Download with new background",
        data=merged["png"],
        file_name=f"{stem}-new-background.png",
        mime="image/png",
        icon=":material/download:",
        key="download_composite",
    )


def render_app() -> None:
    st.markdown(f"<style>{build_css()}</style>", unsafe_allow_html=True)
    st.markdown(HOME_HTML, unsafe_allow_html=True)
    st.title("Background Remover")
    st.write(
        "Remove the background from any photo. Upload an image or take one with your camera, "
        "then download it as a transparent PNG."
    )

    # An empty slot at the top. It is filled a few lines below, after the controls have
    # appeared, so the first visit never waits for the example to be prepared.
    hero_slot = st.empty()

    source = st.radio("Photo source", SOURCES, index=0, horizontal=True)
    data, filename = get_input(source)
    if source == SOURCE_UPLOAD:
        st.caption("Drag and drop a photo onto the box, click Browse files, or paste a copied picture with Ctrl+V.")
    settings = read_settings()

    demo = demo_images()
    if demo:
        hero_slot.markdown(demo_hero_html(demo["photo"], demo["cutout"], demo["size"]), unsafe_allow_html=True)

    if data is None:
        st.caption("Choose or take a photo to begin.")
        return

    # try / except / else: show friendly messages instead of a crash.
    try:
        with st.spinner("Removing the background. The first run downloads the model, so it can take a minute."):
            result = process_image(
                data, settings.model_name, settings.upscale,
                settings.enhance, settings.trim_edges, settings.refine_edges,
            )
    except ImageReadError as exc:
        st.error(str(exc))
        return
    except MemoryError:
        st.error("This photo needs more memory than is available. Try the Fast and light model "
                 "or set Upscale to 1x.")
        return
    except Exception as exc:
        st.error(f"The background could not be removed ({type(exc).__name__}). "
                 "Please try again, or choose the Fast and light model.")
        return
    else:
        if result["matting_skipped"]:
            st.caption("Edge refinement was skipped for this photo because it is very large or "
                       "not supported on this computer.")

    stem = safe_stem(filename)
    original_uri = data_uri(result["original_preview"], "image/jpeg")
    result_uri = data_uri(result["result_preview"], "image/png")

    dark = st.radio("Preview background", ["Checkerboard", "Dark"], horizontal=True) == "Dark"

    st.markdown(
        '<div class="pair">'
        + frame_html(original_uri, result["size"], "", "Original")
        + frame_html(result_uri, result["size"], backdrop_css(dark), "Background removed")
        + "</div>",
        unsafe_allow_html=True,
    )

    width, height = result["size"]
    st.caption(f"Output size: {width} x {height} px. Saved as a transparent PNG.")
    st.download_button(
        "Download PNG",
        data=result["png"],
        file_name=f"{stem}-no-background.png",
        mime="image/png",
        type="primary",
        icon=":material/download:",
        key="download_png",
    )

    render_background_changer(result, stem)


def main() -> None:
    st.set_page_config(page_title="Background Remover", layout="wide", initial_sidebar_state="collapsed")
    render_app()
    render_footer()


# Streamlit runs this file as "__main__", so main() starts the page. Importing the
# file from a test script does not start it.
if __name__ == "__main__":
    main()
