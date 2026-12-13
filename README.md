# PixelKit Image Processing Lab — Final Windows Project

This final project contains one Flask application with the five required source-ordered sections. The original processing functions are kept in `members/`; the GUI/API files are separate integration files.

## Sections

1. **Section 1 — NumPy & Matplotlib**: brightness, histogram visualization, sine-wave generation, RMS, audio plotting, browser playback, and native Windows playback.
2. **Section 2 — Basic Image Processing**: RGB/BGR swap, grayscale, binary, rotation, and thumbnail resize.
3. **Section 3 — Image Transformations**: crop, resize, rescale, and quantization.
4. **Section 4 — Color Spaces**: CMY, CMYK, and HSV.
5. **Section 5 — DCT & IDCT**: original block DCT coefficients and inverse reconstruction.

The upload, metadata, Undo, Reset, and Save controls are document management tools and are intentionally not numbered as a processing section.

No DWT or Wavelet code is included. No histogram table is created; histogram output uses the original Matplotlib figure function. The original source backup and previous snapshot are kept outside this final project and are not overwritten.

Every operation is applied independently to the unchanged original uploaded image. The displayed result is stored separately for Undo, Reset, and Save; selecting a new operation never chains from a previous result.

## Windows 10/11 — easiest method

1. Extract this ZIP to a normal folder, for example `Desktop\pixelkit_python`.
2. Open the extracted folder.
3. Double-click `run.bat`. It creates `.venv` the first time, installs `requirements.txt`, and starts Flask.
4. Open `http://127.0.0.1:5000` in Chrome or Edge.
5. To stop the server, return to the command window and press `Ctrl+C`.

## Manual VS Code method

```powershell
py -3 -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
python app.py
```

Then open `http://127.0.0.1:5000`.

### Audio playback

Use **Generate & Analyze** in Section 2, then **Play in Browser**. This uses a valid WAV response generated from the original sine-wave function and can play through the Windows browser. **Native Windows Playback** calls the preserved `winsound` function when Flask is running on Windows.

The original DCT/IDCT functions, 8×8 loops, and fixed threshold `0.012` are preserved. The external wrapper pads non-multiple image dimensions before running those original cells, then removes only the added padding.
