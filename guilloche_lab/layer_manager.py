import xml.etree.ElementTree as ET
from pathlib import Path

SVG_NS = "http://www.w3.org/2000/svg"
INK_NS = "http://www.inkscape.org/namespaces/inkscape"

ET.register_namespace("", SVG_NS)
ET.register_namespace("inkscape", INK_NS)

INPUT = Path("vtracer_test_output.svg")
OUTPUT = Path("layered_output.svg")

def create_layers():
    if not INPUT.exists():
        raise FileNotFoundError(INPUT)

    tree = ET.parse(INPUT)
    root = tree.getroot()

    paths = [
        element for element in list(root)
        if element.tag == f"{{{SVG_NS}}}path"
    ]

    if not paths:
        raise ValueError("No direct SVG paths found.")

    for index, path in enumerate(paths, start=1):
        layer_name = f"Vector Layer {index:03d}"

        group = ET.Element(
            f"{{{SVG_NS}}}g",
            {
                "id": f"layer_{index:03d}",
                f"{{{INK_NS}}}groupmode": "layer",
                f"{{{INK_NS}}}label": layer_name
            }
        )

        position = list(root).index(path)
        root.remove(path)
        group.append(path)
        root.insert(position, group)

    tree.write(
        OUTPUT,
        encoding="utf-8",
        xml_declaration=True
    )

    print("LAYER MANAGEMENT: SUCCESS")
    print("Original paths:", len(paths))
    print("Created layers:", len(paths))
    print("Output:", OUTPUT.resolve())

if __name__ == "__main__":
    create_layers()
