from __future__ import annotations

import base64
import io
import os
import tempfile
import wave
from pathlib import Path

import cv2
import numpy as np
from flask import Flask, jsonify, render_template, request, send_file

from members import (
    ImageDocument,
    adjust_brightness_numpy,
    compute_image_histogram_figure,
    compute_rms,
    convert_grayscale_to_binary,
    convert_to_cmy,
    convert_to_cmyk,
    convert_to_grayscale,
    convert_to_hsv,
    create_loudness_plot_figure,
    crop_image,
    ensure_rgb_uint8,
    generate_sine_wave,
    get_cmyk_channels_grid,
    play_sine_wave_async,
    quantize_image,
    rescale_image_skimage,
    resize_image_skimage,
    resize_with_pil_thumbnail,
    rotate_image,
    swap_rgb_bgr,
)
from members.dct_padding_wrapper import (
    dct_coefficients_with_padding,
    dct_with_padding,
    idct_from_original_with_padding,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "webp", "bmp"}
document = ImageDocument()


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def encode_image(image: np.ndarray) -> str:
    image = np.asarray(image)
    if image.ndim == 2:
        bgr = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)
    elif image.ndim == 3 and image.shape[2] == 4:
        bgr = cv2.cvtColor(ensure_rgb_uint8(image), cv2.COLOR_RGB2BGR)
    else:
        bgr = cv2.cvtColor(np.clip(image, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR)
    ok, encoded = cv2.imencode(".png", bgr)
    if not ok:
        raise ValueError("Could not encode the processed image.")
    return "data:image/png;base64," + base64.b64encode(encoded.tobytes()).decode("ascii")


def figure_to_data_url(fig) -> str:
    output = io.BytesIO()
    fig.savefig(output, format="png", dpi=100)
    return "data:image/png;base64," + base64.b64encode(output.getvalue()).decode("ascii")


def audio_wav_bytes(amplitude: float, frequency: float, duration: float) -> bytes:
    _, sound = generate_sine_wave(amplitude, frequency, duration)
    pcm = np.clip(sound * 32767, -32767, 32767).astype(np.int16)
    output = io.BytesIO()
    with wave.open(output, "wb") as wav_file:
        wav_file.setnchannels(1)
        wav_file.setsampwidth(2)
        wav_file.setframerate(44100)
        wav_file.writeframes(pcm.tobytes())
    return output.getvalue()


def dct_coefficients_display(coefficients: np.ndarray) -> np.ndarray:
    """Convert DCT coefficients to a visible grayscale preview without changing them."""
    values = np.log1p(np.abs(np.asarray(coefficients, dtype=np.float64)))
    maximum = float(values.max()) if values.size else 0.0
    if maximum <= 0.0:
        return np.zeros(values.shape, dtype=np.uint8)
    return np.clip(values * (255.0 / maximum), 0, 255).astype(np.uint8)


def process_image(image: np.ndarray, operation: str, p: dict[str, str]):
    panels = []
    if operation == "grayscale": result = convert_to_grayscale(image)
    elif operation == "binary": result = convert_grayscale_to_binary(image, int(p.get("threshold", 128)))
    elif operation == "swap": result = swap_rgb_bgr(image)
    elif operation == "rotate": result = rotate_image(image, p.get("direction", "90_ccw"))
    elif operation == "thumbnail": result = resize_with_pil_thumbnail(image, int(p.get("width", 340)), int(p.get("height", 200)))
    elif operation == "brightness": result = adjust_brightness_numpy(image, int(p.get("delta", 0)))
    elif operation == "histogram":
        result = image
        panels = [{"name": "Histogram", "image": figure_to_data_url(compute_image_histogram_figure(image))}]
    elif operation == "crop": result = crop_image(image, int(p.get("y1", 0)), int(p.get("y2", image.shape[0])), int(p.get("x1", 0)), int(p.get("x2", image.shape[1])))
    elif operation == "resize": result = resize_image_skimage(image, int(p.get("height", 480)), int(p.get("width", 640)))
    elif operation == "rescale": result = rescale_image_skimage(image, float(p.get("scale", 0.5)))
    elif operation == "quantize": result = quantize_image(image, int(p.get("bits", 3)))
    elif operation == "cmy": result = convert_to_cmy(image)
    elif operation == "cmyk":
        result = convert_to_cmyk(image)
        panels = [{"name": "CMYK channels", "image": encode_image(get_cmyk_channels_grid(result))}]
    elif operation == "hsv": result = convert_to_hsv(image)
    elif operation == "dct":
        gray = convert_to_grayscale(image).astype(float)
        coefficients = dct_coefficients_with_padding(gray)
        result = dct_coefficients_display(coefficients)
        panels = [{"name": "DCT coefficients", "image": encode_image(result)}]
    elif operation == "idct":
        gray = convert_to_grayscale(image).astype(float)
        result, coefficients = idct_from_original_with_padding(gray)
        panels = [{"name": "Thresholded DCT source", "image": encode_image(dct_coefficients_display(coefficients))}]
    else: raise ValueError(f"Unknown operation: {operation}")
    return result, panels


def document_payload():
    if not document.has_image:
        return {"loaded": False, "info": document.get_info_dict()}
    return {"loaded": True, "info": document.get_info_dict(), "original": encode_image(document.original_rgb), "current": encode_image(document.current_img)}


@app.get("/")
def index():
    return render_template("index.html")


@app.post("/api/load")
def load():
    uploaded = request.files.get("image")
    if not uploaded or not uploaded.filename or not allowed_file(uploaded.filename):
        return jsonify({"error": "Choose a valid PNG, JPG, WEBP, or BMP image."}), 400
    suffix = Path(uploaded.filename).suffix.lower() or ".png"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
        uploaded.save(temp)
        temp_path = temp.name
    try:
        document.load_image(temp_path)
        return jsonify(document_payload())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/process")
def process():
    try:
        if not document.has_image:
            uploaded = request.files.get("image")
            if not uploaded or not uploaded.filename:
                raise ValueError("Load an image first.")
            suffix = Path(uploaded.filename).suffix.lower() or ".png"
            with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as temp:
                uploaded.save(temp)
                document.load_image(temp.name)
        operation = request.form.get("operation", "grayscale")
        # Each operation starts from the unchanged uploaded original image.
        result, panels = process_image(document.original_rgb, operation, request.form.to_dict())
        document.apply_result(result, operation)
        return jsonify({"success": True, "operation": operation, "width": int(result.shape[1]), "height": int(result.shape[0]), "result": encode_image(result), "panels": panels, "info": document.get_info_dict()})
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/api/document")
def get_document():
    return jsonify(document_payload())


@app.post("/api/document/undo")
def undo():
    try:
        if not document.has_image:
            raise ValueError("Load an image first.")
        if document.undo() is None:
            raise ValueError("There is no previous image state to undo.")
        return jsonify(document_payload())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/document/reset")
def reset():
    try:
        document.reset()
        return jsonify(document_payload())
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/document/save")
def save():
    try:
        if not document.has_image:
            raise ValueError("Load an image first.")
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as temp:
            temp_path = temp.name
        document.save_current(temp_path)
        return send_file(temp_path, mimetype="image/png", as_attachment=True, download_name="pixelkit-result.png")
    except Exception as exc:
        return jsonify({"error": str(exc)}), 400


@app.post("/api/audio")
def audio_info():
    data = request.get_json(silent=True) or {}
    amplitude = float(data.get("amplitude", 0.5)); frequency = float(data.get("frequency", 440.0)); duration = float(data.get("duration", 1.0))
    t, sound = generate_sine_wave(amplitude, frequency, duration)
    fig, rms_results = create_loudness_plot_figure(frequency)
    wav = base64.b64encode(audio_wav_bytes(amplitude, frequency, duration)).decode("ascii")
    return jsonify({"samples": int(len(t)), "rms": compute_rms(sound), "rms_results": rms_results, "plot": figure_to_data_url(fig), "wav": "data:audio/wav;base64," + wav})


@app.post("/api/audio/native")
def native_audio():
    data = request.get_json(silent=True) or {}
    worked = play_sine_wave_async(float(data.get("amplitude", 0.5)), float(data.get("frequency", 440.0)), float(data.get("duration", 0.8)))
    return jsonify({"supported": bool(worked), "message": "Native Windows playback started." if worked else "Native playback is available when the Flask app runs on Windows."})


@app.get("/api/audio.wav")
def audio_file():
    amplitude = float(request.args.get("amplitude", 0.5)); frequency = float(request.args.get("frequency", 440.0)); duration = float(request.args.get("duration", 1.0))
    return send_file(io.BytesIO(audio_wav_bytes(amplitude, frequency, duration)), mimetype="audio/wav", as_attachment=False, download_name="pixelkit-tone.wav")


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "Image size exceeds 10MB."}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=True)
