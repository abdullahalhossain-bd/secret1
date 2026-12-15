from __future__ import annotations

import json
import os
import time
from pathlib import Path
from functools import lru_cache

os.environ.setdefault("PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK", "True")
os.environ.setdefault("PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT", "0")

import cv2
import gradio as gr
import numpy as np
import vtracer
from PIL import Image
from sklearn.cluster import KMeans

ROOT = Path(__file__).resolve().parent
OUTPUT_DIR = ROOT / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)


@lru_cache(maxsize=1)
def get_ocr_engine():
    from paddleocr import PaddleOCR
    return PaddleOCR(
        lang="en",
        use_textline_orientation=True,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=False,
    )


def _as_numpy_polygon(value):
    try:
        arr = np.asarray(value, dtype=np.int32)
        if arr.ndim == 2 and arr.shape[0] >= 4 and arr.shape[1] == 2:
            return arr
    except (TypeError, ValueError):
        pass
    return None


def _extract_ocr_items(raw):
    if raw is None:
        return []
    if not isinstance(raw, (list, tuple)):
        try:
            raw = list(raw)
        except TypeError:
            raw = [raw]

    found = []
    for item in raw:
        if not isinstance(item, dict):
            try:
                item = dict(item)
            except Exception:
                continue
        payload = item.get("res", item)
        if not isinstance(payload, dict):
            continue

        texts = payload.get("rec_texts") or []
        scores = payload.get("rec_scores") or []
        polygons = payload.get("dt_polys")
        if polygons is None or len(polygons) == 0:
            polygons = payload.get("rec_polys") or []

        for i, text_value in enumerate(texts):
            text_value = str(text_value).strip()
            if not text_value:
                continue
            polygon = _as_numpy_polygon(polygons[i]) if i < len(polygons) else None
            if polygon is None:
                bbox = None
            else:
                x1, y1 = polygon.min(axis=0)
                x2, y2 = polygon.max(axis=0)
                bbox = {
                    "x": int(x1), "y": int(y1),
                    "width": int(x2 - x1), "height": int(y2 - y1),
                }
            score = float(scores[i]) if i < len(scores) else 0.0
            found.append({
                "text": text_value,
                "confidence": round(score, 4),
                "bbox": bbox,
                "polygon": polygon.tolist() if polygon is not None else None,
            })
    return found


def _dominant_colors(rgb, count=6):
    pixels = rgb.reshape(-1, 3)
    if len(pixels) > 12000:
        rng = np.random.default_rng(42)
        pixels = pixels[rng.choice(len(pixels), 12000, replace=False)]
    clusters = min(count, len(pixels))
    if clusters == 0:
        return []
    model = KMeans(n_clusters=clusters, random_state=42, n_init=5)
    labels = model.fit_predict(pixels)
    totals = np.bincount(labels, minlength=clusters)
    order = np.argsort(totals)[::-1]
    result = []
    for idx in order:
        rgb_color = np.clip(model.cluster_centers_[idx], 0, 255).astype(int)
        result.append({
            "hex": "#{:02x}{:02x}{:02x}".format(*rgb_color),
            "rgb": rgb_color.tolist(),
            "share_percent": round(float(totals[idx]) * 100 / len(pixels), 2),
        })
    return result


def analyze_image(image, confirmed_artwork):
    if image is None:
        raise gr.Error("আগে একটি ছবি upload করো।")
    if not confirmed_artwork:
        raise gr.Error("শুধু সাধারণ artwork/design image ব্যবহারের নিশ্চয়তা দিতে হবে।")

    started_at = time.perf_counter()
    pil = image.convert("RGB")
    original_width, original_height = pil.size
    max_edge = 1600
    scale = min(1.0, max_edge / max(original_width, original_height))
    if scale < 1.0:
        analysis_size = (max(1, round(original_width * scale)), max(1, round(original_height * scale)))
        pil = pil.resize(analysis_size, Image.Resampling.LANCZOS)
    rgb = np.asarray(pil)
    height, width = rgb.shape[:2]
    resize_seconds = round(time.perf_counter() - started_at, 3)
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    marked = rgb.copy()
    text_mask = np.zeros((height, width), dtype=np.uint8)

    ocr_started = time.perf_counter()
    try:
        raw = get_ocr_engine().predict(bgr)
        text_regions = _extract_ocr_items(raw)
        ocr_seconds = round(time.perf_counter() - ocr_started, 3)
    except Exception as exc:
        raise gr.Error(f"PaddleOCR চালু/বিশ্লেষণ করতে সমস্যা হয়েছে: {exc}") from exc

    for region in text_regions:
        polygon_data = region.get("polygon")
        if polygon_data:
            polygon = np.asarray(polygon_data, dtype=np.int32)
            cv2.polylines(marked, [polygon], True, (0, 190, 70), 2)
            cv2.fillPoly(text_mask, [polygon], 255)
        bbox = region.get("bbox")
        if bbox and not polygon_data:
            x, y = bbox["x"], bbox["y"]
            w, h = bbox["width"], bbox["height"]
            cv2.rectangle(marked, (x, y), (x + w, y + h), (0, 190, 70), 2)
            cv2.rectangle(text_mask, (x, y), (x + w, y + h), 255, -1)

    cv_started = time.perf_counter()
    edges = cv2.Canny(gray, 70, 160)
    protected_text = cv2.dilate(text_mask, np.ones((5, 5), np.uint8), iterations=1)
    non_text_edges = cv2.bitwise_and(edges, cv2.bitwise_not(protected_text))
    contours, _ = cv2.findContours(non_text_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    graphic_regions = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        area = float(cv2.contourArea(contour))
        if w < 18 or h < 18 or area < 20:
            continue
        graphic_regions.append({
            "type": "graphic_or_shape_region",
            "bbox": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)},
            "contour_area": round(area, 2),
        })
        cv2.rectangle(marked, (x, y), (x + w, y + h), (40, 110, 255), 1)

    cv_seconds = round(time.perf_counter() - cv_started, 3)
    color_started = time.perf_counter()
    colors = _dominant_colors(rgb)
    color_seconds = round(time.perf_counter() - color_started, 3)
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    report = {
        "app": "Local AI Design Studio",
        "processing": "local",
        "image": {
            "width": int(original_width),
            "height": int(original_height),
            "analysis_width": int(width),
            "analysis_height": int(height),
            "analysis_scale": round(scale, 4),
            "aspect_ratio": round(width / height, 4) if height else None,
            "format": pil.format,
        },
        "quality": {
            "sharpness_score": round(sharpness, 2),
            "assessment": "sharp" if sharpness >= 100 else "possibly_blurry",
        },
        "dominant_colors": colors,
        "performance_seconds": {
            "resize": resize_seconds,
            "ocr": ocr_seconds,
            "opencv_regions": cv_seconds,
            "color_palette": color_seconds,
            "total_before_save": round(time.perf_counter() - started_at, 3),
        },
        "text_regions": [
            {
                "text": region["text"],
                "confidence": region["confidence"],
                "bbox": region["bbox"],
                "polygon": region["polygon"],
            }
            for region in text_regions
        ],
        "graphic_regions": graphic_regions,
        "notes": [
            "OCR coordinates are estimates from the source image.",
            "Detected graphic regions are candidates, not guaranteed semantic layers.",
            "This analysis does not recreate or validate official identity/security documents.",
        ],
    }

    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000000:06d}"
    report_path = OUTPUT_DIR / f"analysis_{stamp}.json"
    marked_path = OUTPUT_DIR / f"marked_{stamp}.png"
    with report_path.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, ensure_ascii=False, indent=2)
    Image.fromarray(marked).save(marked_path)
    return marked, report, str(report_path), str(marked_path)


def _clean_svg_file(svg_path: Path) -> dict:
    """Validate and lightly compact VTracer SVG without changing path geometry."""
    import xml.etree.ElementTree as ET

    try:
        tree = ET.parse(svg_path)
        root = tree.getroot()
    except (ET.ParseError, OSError) as exc:
        raise gr.Error(f"VTracer SVG তৈরি করেছে, কিন্তু SVG parse করা যায়নি: {exc}") from exc

    removed_empty = 0
    for parent in root.iter():
        for child in list(parent):
            tag = child.tag.rsplit("}", 1)[-1]
            if tag == "path" and not child.attrib.get("d", "").strip():
                parent.remove(child)
                removed_empty += 1

    path_count = sum(1 for node in root.iter() if node.tag.rsplit("}", 1)[-1] == "path")
    # ElementTree writes a compact, valid XML document; path coordinates are untouched.
    tree.write(svg_path, encoding="utf-8", xml_declaration=True)
    return {"path_count": path_count, "removed_empty_paths": removed_empty}


def vectorize_artwork(image, confirmed_artwork, mode):
    if image is None:
        raise gr.Error("আগে একটি ছবি upload করো।")
    if not confirmed_artwork:
        raise gr.Error("শুধু সাধারণ artwork/design image ব্যবহারের নিশ্চয়তা দিতে হবে।")

    stamp = time.strftime("%Y%m%d_%H%M%S") + f"_{time.time_ns() % 1000000:06d}"
    source_path = OUTPUT_DIR / f"vector_source_{stamp}.png"
    svg_path = OUTPUT_DIR / f"artwork_{stamp}.svg"
    started = time.perf_counter()

    try:
        image.convert("RGBA").save(source_path)
        # Slightly stronger speckle filtering and lower color precision reduce
        # tiny fragments and excessive color layers on ordinary artwork.
        config = vtracer.Config(
            clustering="color-cluster",
            hierarchical="stacked",
            mode=mode,
            filter_speckle=4,
            color_precision=6,
            layer_difference=16,
        )
        vtracer.convert_file(str(source_path), str(svg_path), config=config)
        if not svg_path.exists() or svg_path.stat().st_size == 0:
            raise gr.Error("VTracer কোনো SVG output তৈরি করেনি।")

        stats = _clean_svg_file(svg_path)
        size_kb = round(svg_path.stat().st_size / 1024, 1)
        elapsed = round(time.perf_counter() - started, 2)
        print(
            f"[SVG] mode={mode}, paths={stats['path_count']}, "
            f"removed_empty={stats['removed_empty_paths']}, size_kb={size_kb}, "
            f"seconds={elapsed}"
        )
        return str(svg_path)
    except gr.Error:
        raise
    except Exception as exc:
        raise gr.Error(f"SVG তৈরি করতে সমস্যা হয়েছে: {exc}") from exc
    finally:
        source_path.unlink(missing_ok=True)


with gr.Blocks(title="Local AI Design Studio", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Local AI Design Studio
        Upload an ordinary artwork or design image. OCR, layout hints, color analysis
        and optional SVG vectorization run on this computer.
        """
    )
    gr.Markdown(
        "**Privacy:** this app does not intentionally send your image to a cloud API. "
        "Do not use it to reproduce passports, national IDs, bank cards, certificates, "
        "official seals, or security features."
    )

    with gr.Row():
        image_input = gr.Image(type="pil", label="Artwork image", height=420)
        image_preview = gr.Image(type="numpy", label="Analysis overlay", height=420)

    consent = gr.Checkbox(
        label="I confirm this is ordinary, non-official artwork/design (not an identity, financial, or security document).",
        value=True,
    )
    with gr.Row():
        analyze_button = gr.Button("Analyze image", variant="primary")
        json_file = gr.File(label="Download analysis JSON")
        marked_file = gr.File(label="Download marked image")

    report_output = gr.JSON(label="Analysis report")
    analyze_button.click(
        analyze_image,
        inputs=[image_input, consent],
        outputs=[image_preview, report_output, json_file, marked_file],
    )
    image_input.change(
        analyze_image,
        inputs=[image_input, consent],
        outputs=[image_preview, report_output, json_file, marked_file],
        show_progress="full",
    )

    gr.Markdown("## Artwork to SVG")
    gr.Markdown(
        "VTracer converts raster artwork into vector paths. Photos and complex gradients "
        "may produce large or approximate SVG files."
    )
    vector_mode = gr.Dropdown(
        choices=["pixel", "polygon", "spline"],
        value="spline",
        label="Vector tracing mode",
    )
    vector_button = gr.Button("Create editable SVG")
    svg_file = gr.File(label="Download SVG")
    vector_button.click(
        vectorize_artwork,
        inputs=[image_input, consent, vector_mode],
        outputs=[svg_file],
    )

    gr.Markdown(
        """
        ## ReDesign engine status
        Full ReDesign decomposition is an optional advanced stage, not silently run here.
        Its published pipeline requires a separate Python 3.12/CUDA environment and a
        Qwen-Image-Layered model requiring about 55 GB GPU memory. This computer's
        CPU-only 8 GB setup cannot run that full stage reliably. The local OCR and
        VTracer stages above remain usable without that GPU.
        """
    )

if __name__ == "__main__":
    demo.launch(
        server_name="127.0.0.1",
        server_port=7860,
        inbrowser=True,
        allowed_paths=[str(OUTPUT_DIR.resolve())],
    )
