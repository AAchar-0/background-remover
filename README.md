# A2A BG.Remove

A web app that removes the background from any photo and returns a clean, enhanced, true transparent PNG. It keeps what should stay in the picture, and it can follow a plain-language description such as "remove the plant on the left and keep my shoes".

**[Open the live app](https://anade-background-remover.streamlit.app)**

## Features

- **Any common image format.** JPG, JPEG, PNG, WEBP, BMP, GIF, TIFF and HEIC are accepted. CMYK, palette, grayscale and 16-bit images are converted automatically, and EXIF rotation is corrected.
- **No unnecessary rejections.** Large photos are scaled to a safe working size instead of being refused. Damaged files produce a readable message.
- **Smart cutout.** The app checks what the background model removed and brings back parts of the subject that belong to it, such as trousers, shoes and bags. Written instructions tell it what to remove or what to keep.
- **Three kinds of picture, each handled properly.** Photos are cut out by a model. Logos, icons and screenshots on a plain background have that background removed everywhere, including the holes inside shapes. Pictures that already have transparency keep it.
- **Clean, enhanced output.** The edge is snapped to the true outline and cleaned of the old background colour, stray specks and pin-holes are removed, and the picture is sharpened and colour-corrected automatically. An upscale slider goes from 1x to 4x. An optional fine-detail pass (hair, fur and leaves) also clears background that shows through small gaps.
- **Transparent RGBA PNG.** The download is always a true RGBA file with an alpha channel.
- **Easy inputs.** Upload, drag and drop, paste with Ctrl+V, or take a picture with the selfie or back camera.
- **Preview.** Compare the original with the result on a checkerboard, a dark background, a colour or your own picture.
- **Change the background.** Place the cutout on a colour or a picture you browse for, and download the result.
- **Black and white.** One button turns the result black and white. Transparency is kept.
- **Enhance and upscale.** A separate button enhances a photo without touching its background, and has its own download button. With the upscale bar at 1x the button reads "Enhance and upscale" and enlarges the photo 2x. With the bar at 2x to 4x it reads "Enhance" and uses the size you chose.
- **Light and dark themes.** The device theme is used by default and can be switched with the button at the bottom of the page.

## Getting started

### Requirements

- Python 3.10, 3.11 or 3.12
- The packages in `requirements.txt`, including `opencv-python-headless` (the app stops with an error if it is missing)
- About 2 GB of free disk space (packages and models)
- 4 GB of RAM or more recommended

### Install

```bash
git clone https://github.com/AAchar-0/background-remover.git
cd background-remover
python -m venv .venv
```

Activate the virtual environment:

```bash
# Windows
.venv\Scripts\activate

# macOS and Linux
source .venv/bin/activate
```

Install the dependencies and start the app:

```bash
pip install -r requirements.txt
streamlit run app.py
```

The app opens at `http://localhost:8501`. The first photo downloads the model once, so it takes a little longer.

## Smart cutout and written instructions

Parts of Smart cutout use an online image-analysis service (the Google Gemini API). It is optional.

1. Create an API key in Google AI Studio.
2. Copy `.streamlit/secrets.toml.example` to `.streamlit/secrets.toml` and put the key inside the quotes.
3. On Streamlit Community Cloud, open the app's settings, choose **Secrets** and paste the same line.

Without a key the app still works. It then uses a people-specific model to keep clothing and legs, and the description box is hidden.

## Settings you can change

These are optional environment variables. On Streamlit Community Cloud, add them as lines in the app's **Secrets**.

| Name | What it does |
| --- | --- |
| `GEMINI_API_KEY` | Switches on Smart cutout and written instructions |
| `GEMINI_MODEL` | Forces one Gemini model instead of choosing the newest available |
| `BG_MODEL` | The background model: `silueta` (default, 43 MB), `u2netp` (smallest), `isnet-general-use` (more detail) |
| `LOW_MEMORY` | `1` forces the small-server mode, `0` turns it off |

The default model (silueta) is run directly with onnxruntime, so the app does not wait for rembg and its heavy imports to load. The online Smart cutout analysis is limited to 25 seconds, after which the standard cutout is used. Timings for each step are printed in the server log (`[a2a] ...` lines). The description box has an **Apply** button inside it, and while a photo is being processed the page scrolls to a picture of your photo with a line sweeping across it. When the work is done, one last sweep reveals the result before the side by side view appears. Smart cutout asks the online service for boxes only (no pictures), which is much faster, and it tries the Flash-Lite models first because they have the largest free allowance. To force one model, add `GEMINI_MODEL = "model-name"` under Secrets. After the keep step, a cleanup removes patches of background that came back with it (for example sea between leaves), using the colours of the background that was already removed and the fact that sea, sky and walls are smooth. The result pictures are small and sit side by side, and only stack when there is no room for both. If a photo fails, the app tries again with simpler settings (no Smart cutout, then a smaller working size) before it gives up. To see the technical cause of a failure on the page, add `SHOW_ERRORS = "1"` under Secrets, and remove it again afterwards. The home page pictures are small files in `static/` (about 115 KB in all), served by Streamlit and cached by the browser, instead of being embedded in every page update. The number of processor threads follows the limit of the server, because asking for more than the server allows makes the model slower.

Small servers are detected automatically. Photos are worked at up to 1600 px, results are capped at 3200 px (4096 px elsewhere), and the optional second models are not loaded. Memory use stays near 300 MB however large the photo is.

### Faster first start

The model is normally downloaded the first time it is needed. To avoid that wait on a fresh server, keep the file in the repository:

```bash
python tools/get_model.py
git add models
git commit -m "Add the model"
git push
```

The app uses any `.onnx` file found under the `models` folder automatically, including the sub-folder that rembg creates. Only the small silueta model is kept in the repository. The `.gitignore` file keeps any other downloaded model out of Git, because GitHub rejects files over 100 MB.

## Usage

1. Add a photo with **Upload photo**, **Paste here** or **Camera**, or drop one onto the box.
2. Drag the upscale slider (1x to 4x) and choose the finishing options.
3. Optionally describe what to remove or keep.
4. Press **Remove background**, or press **Enhance** (or **Enhance and upscale**) to improve the photo without removing its background.
5. Check the result against the checkerboard, dark, colour or picture preview.
6. Press **Download PNG**, or **Change background** to place the cutout on a new background first.

## Deployment

The app deploys to [Streamlit Community Cloud](https://streamlit.io/cloud) directly from a GitHub repository. Set the main file to `app.py` and choose Python 3.12. Free hosting has limited memory, so very large photos may need a smaller upscale setting.

## Privacy and security

- Photos are processed in memory and are not written to disk or stored by this app. Results are kept only for the open browser session.
- When Smart cutout is switched on and a key is configured, a reduced copy of the photo (at most 1024 px on the long side) is sent to Google for analysis. Turning Smart cutout off keeps the photo on the server. Google's terms for the free tier of the Gemini API allow it to use submitted content to improve its products, so use a paid key if that matters for your users.
- The API key is read on the server only and never reaches the browser. It is stored in Streamlit secrets and excluded from Git.
- Only valid image data is accepted, files are decoded with Pillow, and SVG and other non-image files are rejected.
- Pictures above 200 million pixels are refused to protect the server from memory exhaustion.
- User-supplied file names are never inserted into the page, and download names are sanitised.
- Dependencies are monitored through Dependabot. Report a vulnerability by opening a private security advisory on the repository's Security tab.

## Project structure

```
app.py                              The whole application
requirements.txt                    Python dependencies
assets/demo.jpg                     Example photo shown on the home page
assets/demo_cutout.png              Its cutout, used by the animation
assets/flower.jpg                   Source of the still flower picture
static/hero-photo.jpg               Small home page pictures, served as files
static/hero-cutout.webp
static/hero-flower.webp             The flower picture, enhanced on one side only
models/                             Optional model files kept in the repository
tools/get_model.py                  Downloads the model into models/
tools/make_hero.py                  Rebuilds the small photo and cutout in static/
tools/make_flower.py                Rebuilds static/hero-flower.webp
.streamlit/config.toml              Interface settings
.streamlit/secrets.toml.example     Template for the optional API key
CITATION.cff                        Citation metadata
LICENSE                             MIT License
```

## License

Released under the [MIT License](LICENSE). You may use, modify and distribute this software anywhere, provided you give credit to the original author by keeping the copyright notice and license text with the code. Please cite the project using [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

The example photos in the `assets` folder are not part of the licensed software and may not be reused.

### Third-party software

This project builds on Streamlit, rembg, Pillow, NumPy, OpenCV, pillow-heif and the pretrained models that rembg downloads. Each has its own license, which you should review before commercial use.

## Author

Anade A’Acharo

- [Portfolio](https://aachar-0.github.io/)
- [LinkedIn](https://www.linkedin.com/in/anade-archyphilus-acharo-9b83a5324/)
- [Source code](https://github.com/AAchar-0/background-remover)
