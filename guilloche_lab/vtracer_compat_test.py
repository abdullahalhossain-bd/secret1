from pathlib import Path
import vtracer

source = Path("vtracer_test_artwork.png")
output = Path("vtracer_compat_test.svg")

if not source.exists():
    raise FileNotFoundError(source)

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

print("COMPATIBILITY TEST: SUCCESS")
print("SVG exists:", output.exists())
print("SVG size:", output.stat().st_size)
print("Config API: SUCCESS")
