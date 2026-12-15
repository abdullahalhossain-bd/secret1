from pathlib import Path
import vtracer

def run_vtracer(src_rgba_path: str, out_svg_path: str):
    source = Path(src_rgba_path)
    output = Path(out_svg_path)

    if not source.is_file():
        raise FileNotFoundError(source)

    output.parent.mkdir(parents=True, exist_ok=True)

    config = vtracer.Config(
        clustering="color-cluster",
        hierarchical="stacked",
        mode="pixel",
        filter_speckle=0,
        color_precision=8,
        layer_difference=34
    )

    vtracer.convert_file(
        str(source),
        str(output),
        config=config
    )

    return {
        "svg_uri": str(output.resolve()),
        "args": {
            "hierarchical": "stacked",
            "mode": "pixel",
            "filter_speckle": 0,
            "color_precision": 8,
            "layer_difference": 34
        }
    }
