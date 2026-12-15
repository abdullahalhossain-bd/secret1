# ReDesign/ReDesign/tools/vtracer_tool.py
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict
import vtracer


def run_vtracer(
    src_rgba_path: str,
    out_svg_path: str,
) -> Dict[str, Any]:
    """
    Vectorize an ordinary artwork layer with the installed VTracer 1.x API.

    Returns: {"svg_uri": output_path, "args": used_args}
    """
    source = Path(src_rgba_path)
    output = Path(out_svg_path)
    if not source.is_file():
        raise FileNotFoundError(f"VTracer source image not found: {source}")

    output.parent.mkdir(parents=True, exist_ok=True)
    args = {
        "clustering": "color-cluster",
        "hierarchical": "stacked",
        "mode": "spline",
        "filter_speckle": 4,
        "color_precision": 6,
        "layer_difference": 16,
    }
    config = vtracer.Config(**args)
    vtracer.convert_file(str(source), str(output), config=config)

    if not output.is_file() or output.stat().st_size == 0:
        raise RuntimeError("VTracer completed without creating a non-empty SVG file.")

    return {
        "svg_uri": str(output),
        "args": args,
        "svg_size_bytes": output.stat().st_size,
    }
