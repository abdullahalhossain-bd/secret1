# Local AI Design Studio

A local-first desktop browser UI for analyzing ordinary artwork and design images.

## What works now
- Upload an image and automatically run PaddleOCR text detection.
- Return recognized text, confidence, approximate bounding boxes and polygons.
- Detect candidate non-text graphic regions with OpenCV.
- Extract a dominant color palette and basic image sharpness information.
- Downscale large inputs to a maximum 1600 px edge for the analysis pass while preserving original dimensions in the report.
- Include per-stage timing for resize, OCR, OpenCV region detection, color extraction, and total analysis.
- Save a JSON report and an annotated PNG under `outputs/`.
- Convert suitable raster artwork to SVG using VTracer 1.x.
- The app binds to `127.0.0.1`; it does not send the image to a cloud API.

## Run on Windows PowerShell

Activate an environment that has the packages in `requirements-app.txt` installed, then:

```powershell
python -m pip install -r requirements-app.txt
python app.py
```

Open the local address printed in the terminal (normally http://127.0.0.1:7860).

PaddleOCR downloads its model files on first use. Keep the computer connected to the internet for that initial download; inference runs locally afterwards.

## ReDesign limitation

The ReDesign repository is included as a research/advanced engine, but this app does not claim to run its complete decomposition pipeline. The published pipeline requires a separate Python 3.12/CUDA environment, several model checkpoints, and Qwen-Image-Layered at roughly 55 GB GPU memory. An 8 GB CPU-only computer cannot run that full pipeline reliably. The current app uses PaddleOCR, OpenCV and VTracer locally.

## Scope and privacy

Use this app for ordinary artwork, posters, illustrations, and non-official design assets. Do not use it to reproduce passports, national identity cards, bank cards, certificates, official seals, or security features. The output is an approximate analysis, not a guarantee of editable semantic layers. VTracer produces vector paths; it does not convert recognized text into editable text objects or infer semantic layer names. Large-image analysis is capped at 1600 px on the longest edge to reduce CPU/RAM pressure; the report records original and analysis dimensions plus stage timings.

Input images and generated reports remain in the local process/output directory. Do not publish private input images or generated reports to a public Git repository.
