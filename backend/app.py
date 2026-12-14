"""Local web interface for the trained residual leaf classifier."""

import warnings

from flask import Flask, jsonify, render_template, request
from PIL import Image, UnidentifiedImageError

from backend.inference import LeafDiseasePredictor
from backend.paths import FRONTEND

app = Flask(__name__, template_folder=str(FRONTEND / "templates"),
            static_folder=str(FRONTEND / "static"), static_url_path="/static")
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
predictor = LeafDiseasePredictor()


@app.get("/")
def index():
    return render_template("index.html")


@app.errorhandler(413)
def too_large(error):
    return jsonify(error="Choose an image smaller than 10 MB."), 413


@app.post("/predict")
def predict():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify(error="Choose a leaf photograph first."), 400
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(upload.stream) as photo:
                if photo.format not in {"JPEG", "PNG", "WEBP"}:
                    return jsonify(error="Use a JPEG, PNG or WebP image."), 400
                image = photo.copy()  # Decode while the upload stream is open.
    except (OSError, ValueError, UnidentifiedImageError,
            Image.DecompressionBombError, Image.DecompressionBombWarning):
        return jsonify(error="This image could not be read. Try another JPEG, PNG or WebP photo."), 400

    return jsonify(predictor.predict(image))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
