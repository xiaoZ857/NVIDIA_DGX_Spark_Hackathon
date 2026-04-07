#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from gemma4_vision import analyze_image_safe


ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "data" / "demo_images_manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gemma 4 vision demo over local instrument images.")
    parser.add_argument("--model", default="gemma4:e4b")
    args = parser.parse_args()

    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    outputs = []
    for item in manifest["images"]:
        image_path = ROOT / item["file"]
        analysis = analyze_image_safe(image_path, args.model)
        outputs.append(
            {
                "file": item["file"],
                "expected_instrument_type": item["instrument_type"],
                "expected_label": item["label"],
                "note": item["note"],
                "analysis": analysis,
            }
        )
    print(json.dumps({"model": args.model, "results": outputs}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
