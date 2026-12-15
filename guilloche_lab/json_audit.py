import json
from pathlib import Path
from collections.abc import Mapping

INPUT = Path("analysis_report.json")
OUTPUT = Path("analysis_summary.json")

def count_items(value):
    if isinstance(value, (list, tuple)):
        return len(value)
    if isinstance(value, Mapping):
        return len(value)
    return 1 if value is not None else 0

def main():
    if not INPUT.exists():
        raise FileNotFoundError(f"Missing input: {INPUT}")

    with INPUT.open("r", encoding="utf-8") as f:
        report = json.load(f)

    if not isinstance(report, dict):
        raise ValueError("Expected a JSON object at the top level.")

    summary = {
        "status": "valid",
        "section_count": len(report),
        "sections": {}
    }

    for key, value in report.items():
        summary["sections"][key] = {
            "type": type(value).__name__,
            "item_count": count_items(value)
        }

    OUTPUT.write_text(
        json.dumps(summary, indent=2, ensure_ascii=False),
        encoding="utf-8"
    )

    print("JSON analysis completed.")
    print(f"Sections checked: {len(report)}")
    print(f"Private text values: not exported")
    print(f"Summary saved: {OUTPUT.resolve()}")

if __name__ == "__main__":
    main()
