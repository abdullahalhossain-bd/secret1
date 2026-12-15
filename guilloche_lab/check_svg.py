from pathlib import Path
import xml.etree.ElementTree as ET

path = Path("vtracer_test_output.svg")

root = ET.parse(path).getroot()

tags = {}
for element in root.iter():
    tag = element.tag.split("}")[-1]
    tags[tag] = tags.get(tag, 0) + 1

print("SVG VALID: YES")
print("SVG ELEMENTS:", tags)
print("PATH COUNT:", tags.get("path", 0))
print("GROUP COUNT:", tags.get("g", 0))
