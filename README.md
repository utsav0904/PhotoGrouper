# PhotoGrouper

PhotoGrouper is a Linux desktop app for finding duplicate and similar photos in a local folder. It groups exact copies alongside likely edits, resizes, and crops, then lets you compare the results before deciding what to keep. The largest file in each group appears first by default.

## What it does

- Detects byte-identical files with SHA-256 and finds visual matches with perceptual hashes and DINOv2 embeddings.
- Scans a folder and optionally its subfolders. Supports JPEG, PNG, WebP, BMP, TIFF, HEIC, HEIF, AVIF, and GIF.
- Sorts groups by largest photo, total size, photo count, or potentially recoverable space.
- Previews images with zoom and available EXIF metadata. Use **Compare w/ Largest** to compare the selected image with the largest file in its group.
- Moves selected files to the desktop Trash. Review each group before using **Trash Smaller in Group**. A larger file can still be a version you would prefer to discard.

Photo analysis runs locally on the CPU. The app reuses cached scan data under `${XDG_CACHE_HOME:-~/.cache}/photogrouper`. If a local model is unavailable, the app downloads the approximately 24 MB [quantized DINOv2-small model](https://huggingface.co/Xenova/dinov2-small).

## Install and run on Linux

Use Python 3.12 or newer with pip and a graphical desktop session. Choose a Python version and architecture for which PyQt6 and ONNX Runtime provide wheels. Python 3.12 is a good starting point.

On Arch Linux, install Git and Python if needed.

```sh
sudo pacman -S --needed git python
```

On Debian or Ubuntu, the system Python must be at least 3.12. Install Git, Python and its virtual environment support.

```sh
sudo apt install git python3 python3-venv
```

Clone the repository and install into an isolated environment.

```sh
git clone https://github.com/utsav0904/PhotoGrouper.git
cd PhotoGrouper
python3 --version
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
photogrouper
```

You can also launch directly into a folder with `photogrouper "$HOME/Pictures"`. The editable installation uses the model from the cloned repository when it is available.

## Build and install a wheel

From the same virtual environment, use the Python packaging build frontend.

```sh
python -m pip install build
python -m build --wheel
python -m pip install dist/photogrouper-0.1.0-py3-none-any.whl
photogrouper --help
```

Adjust the wheel filename if the version in `pyproject.toml` has changed. The wheel contains the application code. A wheel installation uses the model cache and downloads the model on its first scan if it is absent.

## Review a photo folder

1. Choose **Open Folder…** and enable **Subfolders** if needed. After changing the folder or scan scope, use **Rescan** to refresh the results.
2. Select a result to preview it. Use the **Similarity** slider to tune matching and **Show unique** to include ungrouped photos.
3. Press **C** to compare with the largest file, the arrow keys to move between photos, or **O** to open a photo externally.
4. Use **Move to Trash** only after reviewing the result. Similarity scores can group different photos when their content is visually close.

## Troubleshooting

- If Qt reports that it cannot load the `xcb` platform plugin, install the XCB cursor library, named `xcb-util-cursor` on Arch and `libxcb-cursor0` on Debian and Ubuntu. If Qt reports another missing library, see its [Linux requirements](https://doc.qt.io/qt-6/linux-requirements.html).
- If pip reports that a dependency has no compatible distribution, confirm the virtual environment is using a supported Python version. Update pip or recreate the environment with Python 3.12.
- If the first scan cannot fetch the model, check that Hugging Face is reachable. For an offline checkout, keep the provided model under `models/dinov2_small_q.onnx`.

## Credits

Visual matching uses Meta’s [DINOv2-small](https://huggingface.co/facebook/dinov2-small) model ([Apache 2.0](models/LICENSE-DINOv2.txt)) and the [ONNX conversion by Xenova](https://huggingface.co/Xenova/dinov2-small).
