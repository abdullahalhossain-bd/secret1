import os
os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
os.environ["PADDLE_PDX_ENABLE_MKLDNN_BYDEFAULT"] = "0"

import cv2
import json
import time
import numpy as np
import gradio as gr
from PIL import Image
from sklearn.cluster import KMeans
from paddleocr import PaddleOCR

# oneDNN/MKLDNN PIR বাগ এড়াতে enable_mkldnn=False দেওয়া হয়েছে
ocr_engine = PaddleOCR(
    use_textline_orientation=True,
    use_doc_orientation_classify=False,
    use_doc_unwarping=False,
    enable_mkldnn=False,
    lang='en'
)

def parse_paddle_result(raw_result, img_width, img_height):
    text_regions = []
    text_mask = np.zeros((img_height, img_width), dtype=np.uint8)

    if not raw_result:
        return text_regions, text_mask

    # PaddleOCR 3.x predict() সাধারণত একটি list বা generator/dict-এর list রিটার্ন করে
    items = list(raw_result) if not isinstance(raw_result, list) else raw_result

    for item in items:
        # কেস ১: PaddleOCR 3.x নতুন ডিকশনারি ফরম্যাট
        if isinstance(item, dict):
            dt_polys = item.get("dt_polys") or item.get("rec_polys") or []
            rec_texts = item.get("rec_texts") or []
            rec_scores = item.get("rec_scores") or []

            for idx, text_content in enumerate(rec_texts):
                if not text_content:
                    continue
                confidence = round(float(rec_scores[idx]), 4) if idx < len(rec_scores) else 0.0
                if idx < len(dt_polys) and len(dt_polys[idx]) > 0:
                    box = np.array(dt_polys[idx], dtype=np.int32)
                    x_min, y_min = np.min(box, axis=0)
                    x_max, y_max = np.max(box, axis=0)
                    w, h = int(x_max - x_min), int(y_max - y_min)
                    cv2.fillPoly(text_mask, [box], 255)
                else:
                    x_min, y_min, w, h = 0, 0, 0, 0

                text_regions.append({
                    "text": text_content,
                    "confidence": confidence,
                    "bbox": {"x": int(x_min), "y": int(y_min), "width": w, "height": h},
                    "estimated_font_size_px": round(h * 0.75, 1) if h > 0 else 0.0
                })

        # কেস ২: পুরনো/নেস্টেড লিস্ট ফরম্যাট fallback
        elif isinstance(item, list):
            for line in item:
                if isinstance(line, (list, tuple)) and len(line) >= 2:
                    box = np.array(line[0], dtype=np.int32)
                    rec_info = line[1]
                    text_content = rec_info[0] if isinstance(rec_info, (list, tuple)) else str(rec_info)
                    confidence = round(float(rec_info[1]), 4) if isinstance(rec_info, (list, tuple)) and len(rec_info) > 1 else 0.0

                    x_min, y_min = np.min(box, axis=0)
                    x_max, y_max = np.max(box, axis=0)
                    w, h = int(x_max - x_min), int(y_max - y_min)

                    cv2.fillPoly(text_mask, [box], 255)
                    text_regions.append({
                        "text": text_content,
                        "confidence": confidence,
                        "bbox": {"x": int(x_min), "y": int(y_min), "width": w, "height": h},
                        "estimated_font_size_px": round(h * 0.75, 1)
                    })

    return text_regions, text_mask

def analyze_uploaded_image(input_image):
    if input_image is None:
        return None, {"error": "Please upload an image first."}, None, None

    pil_img = input_image.convert("RGB")
    rgb_img = np.array(pil_img)
    cv_img = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2BGR)
    gray_img = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
    annotated_img = rgb_img.copy()

    height, width, _ = rgb_img.shape

    # ১. কালার প্যালেট বিশ্লেষণ (Color Analysis)
    pixels = rgb_img.reshape(-1, 3)
    sample_count = min(10000, pixels.shape[0])
    sample_pixels = pixels[np.random.choice(pixels.shape[0], sample_count, replace=False)]
    n_clusters = min(5, len(sample_pixels)) if len(sample_pixels) > 0 else 1

    palette = []
    if len(sample_pixels) > 0:
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10).fit(sample_pixels)
        counts = np.bincount(kmeans.labels_)
        sorted_indices = np.argsort(-counts)

        for idx in sorted_indices:
            rgb = kmeans.cluster_centers_[idx].astype(int)
            palette.append({
                "hex": '#{:02x}{:02x}{:02x}'.format(*rgb),
                "rgb": rgb.tolist(),
                "dominance_percent": round((counts[idx] / len(sample_pixels)) * 100, 2)
            })

    # ২. টেক্সট ও লেআউট বিশ্লেষণ (PaddleOCR 3.x predict API)
    raw_result = ocr_engine.predict(cv_img)
    text_regions, text_mask = parse_paddle_result(raw_result, width, height)

    for reg in text_regions:
        bbox = reg["bbox"]
        if bbox["width"] > 0 and bbox["height"] > 0:
            x1, y1 = bbox["x"], bbox["y"]
            x2, y2 = x1 + bbox["width"], y1 + bbox["height"]
            cv2.rectangle(annotated_img, (x1, y1), (x2, y2), (0, 255, 0), 2)

    # ৩. গ্রাফিক ও গিলোশ প্যাটার্ন বিশ্লেষণ (Graphics & Guilloché)
    edges = cv2.Canny(gray_img, 50, 150)
    dilated_text_mask = cv2.dilate(text_mask, np.ones((5, 5), np.uint8), iterations=1)
    graphic_edges = cv2.bitwise_and(edges, cv2.bitwise_not(dilated_text_mask))
    contours, _ = cv2.findContours(graphic_edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    graphic_regions = []
    for idx, cnt in enumerate(contours):
        x, y, w, h = cv2.boundingRect(cnt)
        area = cv2.contourArea(cnt)
        if w > 20 and h > 20:
            perimeter = cv2.arcLength(cnt, True)
            complexity = (perimeter ** 2) / (area + 1e-5)
            el_type = "guilloche_or_complex_pattern" if complexity > 80 else "geometric_shape_or_border"

            cv2.rectangle(annotated_img, (x, y), (x + w, y + h), (255, 0, 0), 2)

            graphic_regions.append({
                "id": f"graphic_{idx}",
                "type": el_type,
                "bbox": {"x": int(x), "y": int(y), "width": int(w), "height": int(h)}
            })

    # ৪. কোয়ালিটি চেক (Quality Metrics)
    laplacian_var = cv2.Laplacian(gray_img, cv2.CV_64F).var()

    report = {
        "image_info": {
            "width": width,
            "height": height,
            "aspect_ratio": round(width / height, 3) if height else 0,
            "color_mode": input_image.mode
        },
        "quality_report": {
            "sharpness_score": round(float(laplacian_var), 2),
            "status": "Sharp" if laplacian_var > 100 else "Blurry"
        },
        "colors": palette,
        "text_regions": text_regions,
        "graphic_regions": graphic_regions,
        "layers": ["background", "decorative_pattern", "borders_shapes", "typography"]
    }

    timestamp = time.time_ns()
    output_dir = os.path.abspath("outputs")
    os.makedirs(output_dir, exist_ok=True)

    json_path = os.path.join(output_dir, f"analysis_report_{timestamp}.json")
    image_path = os.path.join(output_dir, f"marked_image_{timestamp}.png")

    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2, ensure_ascii=False)

    Image.fromarray(annotated_img).save(image_path, format="PNG")

    return annotated_img, report, json_path, image_path

auto_download_js = """
<script>
(function() {
    const lastHrefs = new Map();
    const observer = new MutationObserver(() => {
        for (const id of ["auto_json_download_btn", "auto_image_download_btn"]) {
            const btn = document.getElementById(id);
            if (!btn) continue;

            const link = btn.tagName === "A" ? btn : btn.querySelector("a");
            if (!link || !link.href || link.href.endsWith("#")) continue;

            if (lastHrefs.get(id) !== link.href) {
                lastHrefs.set(id, link.href);
                setTimeout(() => link.click(), 250);
            }
        }
    });
    observer.observe(document.body, { childList: true, subtree: true, attributes: true });
})();
</script>
"""

with gr.Blocks(title="Decorative Artwork Analyzer") as demo:
    gr.Markdown("## 🎨 Decorative Artwork & Template Analysis Pipeline")
    gr.Markdown("ছবি আপলোড করলেই স্বয়ংক্রিয়ভাবে অ্যানালাইসিস হবে এবং JSON রিপোর্ট ও মার্ক করা ছবি ডাউনলোড হবে।")

    with gr.Row():
        with gr.Column():
            img_input = gr.Image(type="pil", label="Upload Artwork Image")
        with gr.Column():
            img_output = gr.Image(type="numpy", label="Detected Regions (Green: Text, Blue: Graphics)")

    with gr.Row():
        json_output = gr.JSON(label="Auto-Generated Analysis Report (JSON)")
        with gr.Column():
            json_download = gr.DownloadButton(
                label="Auto-Downloading JSON Report...",
                elem_id="auto_json_download_btn",
                interactive=True
            )
            image_download = gr.DownloadButton(
                label="Auto-Downloading Marked Image...",
                elem_id="auto_image_download_btn",
                interactive=True
            )

    img_input.change(
        fn=analyze_uploaded_image,
        inputs=img_input,
        outputs=[img_output, json_output, json_download, image_download]
    )

if __name__ == "__main__":
    demo.launch(
        allowed_paths=[os.path.abspath("outputs")],
        head=auto_download_js
    )
