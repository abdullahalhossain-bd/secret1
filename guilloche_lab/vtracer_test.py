from PIL import Image, ImageDraw
import vtracer
from pathlib import Path

root = Path.cwd()
image_path = root / "vtracer_test_artwork.png"
svg_path = root / "vtracer_test_output.svg"

img = Image.new("RGB", (800, 500), "#f4eee2")
draw = ImageDraw.Draw(img)

draw.rounded_rectangle((35, 35, 765, 465), radius=35, fill="#243b53")
draw.rounded_rectangle((65, 65, 735, 435), radius=25, fill="#f4eee2")
draw.ellipse((280, 100, 520, 340), fill="#d69e36")
draw.ellipse((325, 145, 475, 295), fill="#243b53")
draw.polygon([(400, 165), (430, 240), (400, 225), (370, 240)], fill="#f4eee2")
draw.rectangle((200, 365, 600, 385), fill="#d69e36")

img.save(image_path)

config = vtracer.Config(
    hierarchical="stacked",
    mode="spline"
)

vtracer.convert_file(
    str(image_path),
    str(svg_path),
    config=config
)

print("SOURCE:", image_path.name)
print("SVG:", svg_path.name)
print("SVG EXISTS:", svg_path.exists())

if svg_path.exists():
    print("SVG SIZE:", svg_path.stat().st_size, "bytes")
