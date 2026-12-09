"""Flask web app for the AI-Generated Image Detector (Milestone 3).

Routes:
  GET  /         -> upload form
  POST /predict  -> run inference on the uploaded image and show the result

The heavy lifting (model loading + preprocessing + prediction) lives in inference.py.
This file only handles the web layer: receiving the file, validating it, and rendering.
"""
import base64
import io

from flask import Flask, render_template, request
from PIL import Image

import inference

ALLOWED_EXT = {"png", "jpg", "jpeg", "bmp", "webp"}
MAX_BYTES = 8 * 1024 * 1024  # 8 MB upload cap

HONEST_STATEMENT = (
    "This is a research prototype. It estimates whether an image is a real photograph or "
    "AI-generated, using a fine-tuned EfficientNet-B0 model trained on real photographs and "
    "AI-generated images at full resolution. It can be wrong - especially on image styles very "
    "different from its training data (heavy filters, unusual artwork, or AI tools it never saw). "
    "Do not treat its answer as proof."
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_BYTES


def _render(**kwargs):
    return render_template("index.html", honest=HONEST_STATEMENT, **kwargs)


@app.route("/")
def index():
    return _render()


@app.route("/predict", methods=["POST"])
def predict():
    file = request.files.get("image")

    # Invalid input 1: nothing chosen / empty field
    if file is None or file.filename.strip() == "":
        return _render(error="Please choose an image file first."), 400

    # Invalid input 2: wrong file type
    ext = file.filename.rsplit(".", 1)[-1].lower() if "." in file.filename else ""
    if ext not in ALLOWED_EXT:
        return _render(error=f'Unsupported file type ".{ext}". Please upload a PNG or JPG image.'), 400

    data = file.read()

    # Invalid input 3: empty or unreadable/corrupt file
    if not data:
        return _render(error="That file is empty. Please upload a valid image."), 400
    try:
        Image.open(io.BytesIO(data)).verify()   # cheap integrity check
        img = Image.open(io.BytesIO(data))       # reopen for actual use
    except Exception:
        return _render(error="That file could not be read as an image (it may be corrupt)."), 400

    result = inference.predict(img)

    # Echo the uploaded image back to the page as a data URI (no files saved to disk)
    data_uri = f"data:image/{ext};base64,{base64.b64encode(data).decode('ascii')}"
    return _render(result=result, filename=file.filename, image_data=data_uri)


@app.errorhandler(413)
def too_large(_e):
    return _render(error="That file is too large (maximum 8 MB)."), 413


if __name__ == "__main__":
    # Local development server. Not for production.
    app.run(host="127.0.0.1", port=5000, debug=False)
