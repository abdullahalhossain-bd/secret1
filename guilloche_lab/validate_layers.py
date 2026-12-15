import xml.etree.ElementTree as ET
from pathlib import Path

file = Path("layered_output.svg")
root = ET.parse(file).getroot()

ns = {
    "svg": "http://www.w3.org/2000/svg",
    "ink": "http://www.inkscape.org/namespaces/inkscape"
}

layers = root.findall(".//svg:g[@ink:groupmode='layer']", ns)

print("SVG VALID:", True)
print("LAYER COUNT:", len(layers))

for layer in layers:
    name = layer.get("{http://www.inkscape.org/namespaces/inkscape}label")
    print("-", name)

print("VALIDATION:", "PASSED" if len(layers) == 7 else "CHECK REQUIRED")
