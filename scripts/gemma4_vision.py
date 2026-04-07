#!/usr/bin/env python3
import argparse
import json
import subprocess
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent

PROMPT = """你是化工巡检视觉子模型。请只根据输入图片做视觉分析，并输出严格JSON，不要输出markdown，不要输出解释性前言。

输出字段必须包含：
- instrument_type: 字符串。可选值优先使用：弹簧管压力计、转子流量计、BIO-RAD PowerPac Basic 数字电源仪、数字仪表、unknown
- status_hint: 字符串。可选值：normal、abnormal、unknown
- reading_text: 字符串。若能看清数字、报码、文本则填写；看不清则填 unknown
- qr_code: 字符串。若识别不到则填 unknown
- visual_evidence: 字符串数组。列出2到5条你从图中直接观察到的依据
- confidence: 0到1之间的小数

要求：
1. 不要臆造图中不存在的信息
2. 如果图像里主要是仪表外观，就重点判断仪表类型和外观状态
3. 如果图像里有数字屏或报码，要尽量提取 reading_text
4. 如果图中出现明显报码、字母错误码、异常字符、黑屏、破损、裂纹、明显外观异常，应优先给出 status_hint=abnormal
4. 输出必须是可被 json.loads 解析的单个 JSON 对象
"""


def extract_json(raw: str) -> dict:
    raw = raw.strip()
    start = raw.find("{")
    end = raw.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError(f"No JSON object found in model output: {raw[:400]}")
    payload = raw[start : end + 1]
    try:
        return json.loads(payload)
    except json.JSONDecodeError:
        repaired = payload
        repaired = repaired.replace("'", '"')
        repaired = repaired.replace("\n", " ")
        repaired = repaired.replace(",}", "}")
        repaired = repaired.replace(",]", "]")
        return json.loads(repaired)


def analyze_image(image_path: Path, model: str = "gemma4:e4b") -> dict:
    full_prompt = (
        PROMPT
        + "\n\n请再次确认：如果屏幕显示类似 E1、E:、Error、告警码、字母报码，请判定为 abnormal。"
    )
    cmd = ["ollama", "run", model, full_prompt, str(image_path)]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    result = extract_json(proc.stdout)
    result["_meta"] = {
        "model": model,
        "image": str(image_path),
    }
    return result


def analyze_image_safe(image_path: Path, model: str = "gemma4:e4b") -> dict:
    try:
        return analyze_image(image_path, model)
    except Exception as exc:
        cmd = ["ollama", "run", model, PROMPT, str(image_path)]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        return {
            "instrument_type": "unknown",
            "status_hint": "unknown",
            "reading_text": "unknown",
            "qr_code": "unknown",
            "visual_evidence": [],
            "confidence": 0.0,
            "_meta": {
                "model": model,
                "image": str(image_path),
                "error": str(exc),
                "raw_output": proc.stdout[:2000],
            },
        }


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze one instrument image with Gemma 4.")
    parser.add_argument("image")
    parser.add_argument("--model", default="gemma4:e4b")
    args = parser.parse_args()

    image_path = Path(args.image).resolve()
    result = analyze_image(image_path, args.model)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
