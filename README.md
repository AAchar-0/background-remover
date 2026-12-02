# Background Remover

A web app that removes the background from any photo and returns a clean, enhanced, true transparent PNG. Upload an image, drop one onto the page, paste one from your clipboard, or take a picture with your camera.

[**Live app**](https://background-remover.streamlit.app)

## Features

- **Any common image format.** JPG, JPEG, PNG, WEBP, BMP, GIF, TIFF and HEIC are accepted. CMYK, palette, grayscale and 16-bit images are converted automatically, and EXIF rotation is corrected.
- **No unnecessary rejections.** Large photos are scaled to a safe working size instead of being refused. Damaged files produce a readable message rather than an error screen.
- **Clean cutouts.** Several background removal models are available through [rembg](https://github.com/danielgatis/rembg), with optional edge refinement for hair and fur.
- **Enhanced output.** Upscaling up to 4x, sharpening, colour correction and edge cleanup are applied to the colour layer and the transparency mask separately to avoid halos.
- **Transparent RGBA PNG.** The download is always a true RGBA file with an alpha channel.
- **Easy inputs.** Browse, drag and drop, paste with Ctrl+V, selfie (front) camera or back camera.
- **Preview.** Compare the original with the result on a checkerboard or dark background.
- **Change the background.** Place the cutout on a solid colour or on any image you browse for, and download the result.
- **Private by design.** Photos are processed in memory and are not stored.

## Getting started

### Requirements

- Python 3.10, 3.11 or 3.12
- About 2 GB of free disk space (packages and models)
- 4 GB of RAM or more recommended

### Install

```bash
git clone https://github.com/your-username/your-repo-name.git
cd your-repo-name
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

The app opens at `http://localhost:8501`. The first photo downloads the selected model once, so it takes a little longer.

## Usage

1. Choose a photo source: upload, drag and drop, paste, or camera.
2. Open **Quality settings** if you want a different model, upscale factor or edge options.
3. Check the result against the checkerboard or dark preview.
4. Select **Download PNG** to save the transparent image.
5. Optionally switch on **Change background**, choose a colour or browse for an image, and download the new version.

### Models

| Model | Best for |
| --- | --- |
| Balanced detail (default) | General photos |
| Standard | General photos, smaller download |
| People and portraits | Photos of people |
| Fast and light | Low-memory computers and free hosting |
| Highest quality | Difficult images, when speed does not matter |

## Deployment

The app deploys to [Streamlit Community Cloud](https://streamlit.io/cloud) directly from a GitHub repository. Set the main file to `app.py` and choose Python 3.11 or 3.12. Free hosting has limited memory, so the lighter models are recommended there.

## Privacy and security

- Uploaded, pasted and camera images are processed in memory and are not written to disk or stored.
- No accounts, databases, API keys or secrets are used.
- Only valid image data is accepted. Files are decoded with Pillow, and SVG and other non-image files are rejected.
- Pictures above 200 million pixels are refused to protect the server from memory exhaustion.
- User-supplied file names are never inserted into the page, and download names are sanitised.
- Dependencies are monitored through Dependabot. Report a vulnerability by opening a private security advisory on the repository's Security tab.

## Project structure

```
app.py                  The whole application
requirements.txt        Python dependencies
assets/demo.jpg         Example photo shown on the home page
.streamlit/config.toml  Upload limit and theme colour
CITATION.cff            Citation metadata
LICENSE                 MIT License
```

## License

Released under the [MIT License](LICENSE). You may use, modify and distribute this software anywhere, provided you give credit to the original author by keeping the copyright notice and license text with the code. Please cite the project using [CITATION.cff](CITATION.cff) (GitHub shows a "Cite this repository" button).

The example photo in the `assets` folder is not part of the licensed software and may not be reused.

### Third-party software

This project builds on Streamlit, rembg, Pillow, NumPy, pillow-heif and the pretrained models that rembg downloads. Each has its own license, which you should review before commercial use.

## Author

Anade A'Acharo

- [Portfolio](https://aachar-0.github.io/)
- [LinkedIn](https://www.linkedin.com/in/anade-archyphilus-acharo-9b83a5324/)
- [Source code](https://github.com/AAchar-0/background-remover)
