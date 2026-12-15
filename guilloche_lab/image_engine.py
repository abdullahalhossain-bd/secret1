import cv2
import json
import numpy as np
from pathlib import Path

def analyze_image(image_path):
    path = Path(image_path)

    if not path.exists():
        raise FileNotFoundError(path)

    image = cv2.imread(str(path))

    if image is None:
        raise ValueError("Unsupported or unreadable image")

    height, width = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    edges = cv2.Canny(gray, 80, 160)
    contours, _ = cv2.findContours(
        edges,
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE
    )

    pixels = cv2.cvtColor(
        image, cv2.COLOR_BGR2RGB
    ).reshape(-1, 3)

    sample = pixels[::max(1, len(pixels)//10000)]

    colors = np.mean(sample, axis=0).round(2).tolist()

    result = {
        "status": "success",
        "image": {
            "width": width,
            "height": height,
            "channels": image.shape[2]
        },
        "processing": {
            "grayscale": True,
            "edge_detection": True,
            "contour_count": len(contours),
            "sample_mean_rgb": colors
        }
    }

    return result

if __name__ == "__main__":
    print("Image Processing Engine ready.")
    print("Use analyze_image(image_path) with a permitted artwork image.")
