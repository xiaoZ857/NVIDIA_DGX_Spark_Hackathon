#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from inspection_rag import plan_inspection, query_text_rag


ROOT = Path(__file__).resolve().parent.parent


def summarize_standard(content: str) -> dict:
    normal = []
    abnormal = []
    current = None
    for raw_line in content.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        if "正常合格标准" in line:
            current = "normal"
            continue
        if "异常不合格标准" in line:
            current = "abnormal"
            continue
        if line.startswith("- "):
            item = line[2:].strip()
            if current == "normal":
                normal.append(item)
            elif current == "abnormal":
                abnormal.append(item)
    return {
        "normal": normal[:4],
        "abnormal": abnormal[:4],
    }


def build_workflow(task: str, top_k: int) -> dict:
    plan = plan_inspection(task, top_k)
    enriched_points = []

    for point in plan["points"]:
        text_result = query_text_rag(point["instrument_query"], top_k=1)
        standard = text_result["results"][0] if text_result["matched"] and text_result["results"] else None
        enriched_points.append(
            {
                "point_id": point["point_id"],
                "equipment_name": point["equipment_name"],
                "equipment_type": point["equipment_type"],
                "instrument_type": point["instrument_type"],
                "risk_level": point["risk_level"],
                "risk_score": point.get("risk_score"),
                "history_anomaly_score": point.get("history_anomaly_score"),
                "priority_score": point.get("priority_score"),
                "coords": point["coords"],
                "qr_code": point["qr_code"],
                "inspection_priority": point["inspection_priority"],
                "standard": {
                    "matched": bool(standard),
                    "name": standard["name"] if standard else None,
                    "source": standard["path"] if standard else None,
                    "summary": summarize_standard(standard["content"]) if standard else None,
                },
                "recommended_action": (
                    "到达点位后采集仪表图像，依据正常/异常标准判定；若命中异常标准则立即告警并请求人工复检。"
                ),
            }
        )

    return {
        "task": task,
        "matched": plan["matched"],
        "target_points": enriched_points,
        "route": plan["route"],
        "execution_checklist": [
            "确认本次巡检目标点位和优先级",
            "按规划顺序逐点位采集仪表图像",
            "对每个点位调用对应仪表标准进行判定",
            "记录正常/异常结果及依据",
            "异常时触发人工介入并保留复检入口",
            "汇总生成巡检报告",
        ],
        "planning_strategy": {
            "name": "risk_priority_first",
            "description": "结合语义匹配、设备风险分值和历史异常分值，对巡检点位进行风险优先级排序。",
        },
        "decision_strategy": {
            "name": "rule_constrained_multimodal_inspection",
            "description": "视觉模型输出结构化结果，结合文本RAG中的巡检规则完成最终判定。",
        },
        "current_stage_note": "当前为演示环境，移动和拍照接口可替换为后续真实导航与采集模块。",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Single-entry workflow for chemical inspection planning.")
    parser.add_argument("task", help="High-level inspection task")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    result = build_workflow(args.task, args.top_k)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
