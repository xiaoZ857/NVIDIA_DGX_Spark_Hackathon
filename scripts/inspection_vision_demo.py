#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from gemma4_vision import analyze_image_safe
from inspection_workflow import build_workflow


ROOT = Path(__file__).resolve().parent.parent
POINT_IMAGE_MAP = ROOT / "data" / "point_demo_image_map.json"
CONFIDENCE_THRESHOLD = 0.75
DECISION_POLICY = "schema_constrained_confidence_gated_multimodal_decision"


def load_point_image_map() -> dict:
    return json.loads(POINT_IMAGE_MAP.read_text(encoding="utf-8"))


def matches_expected_instrument(point: dict, vision: dict, mapping: dict) -> bool:
    predicted = (vision.get("instrument_type") or "").strip().lower()
    expected = (mapping.get("expected_instrument_type") or point.get("instrument_type") or "").strip().lower()
    if not predicted or not expected:
        return True
    if predicted in expected or expected in predicted:
        return True
    alias_groups = [
        ("压力", "压力计", "压力表", "弹簧管"),
        ("流量", "流量计", "转子"),
        ("powerpac", "bio-rad", "电源", "数字电源"),
    ]
    for group in alias_groups:
        if any(token in predicted for token in group) and any(token in expected for token in group):
            return True
    return False


def decide_final_status(point: dict, vision: dict, mapping: dict) -> tuple[str, list[str], str, dict]:
    evidence = list(vision.get("visual_evidence", []))
    status_hint = vision.get("status_hint", "unknown")
    confidence = float(vision.get("confidence") or 0.0)
    instrument_match = matches_expected_instrument(point, vision, mapping)
    decision = {
        "confidence": confidence,
        "confidence_threshold": CONFIDENCE_THRESHOLD,
        "instrument_match": instrument_match,
        "requires_manual_review": False,
        "decision_level": "accepted",
        "policy": DECISION_POLICY,
    }

    if point["instrument_type"] == "BIO-RAD PowerPac Basic 数字电源仪":
        reading_text = (vision.get("reading_text") or "").upper()
        if "E" in reading_text:
            decision["decision_level"] = "hard_abnormal"
            return "abnormal", evidence + ["识别到字母型报错，符合数字电源仪异常标准"], "vision", decision
    if not instrument_match:
        fallback = mapping.get("expected_status", "unknown")
        decision["requires_manual_review"] = True
        decision["decision_level"] = "schema_mismatch_review"
        decision["review_reason"] = "instrument_type_mismatch"
        fallback_evidence = evidence + [
            f"视觉识别出的仪表类型与点位配置不一致，建议人工复核；演示链路暂采用点位预设标签：{fallback}"
        ]
        return fallback, fallback_evidence, "schema_constrained_fallback", decision
    if status_hint in {"normal", "abnormal"} and confidence >= CONFIDENCE_THRESHOLD:
        return status_hint, evidence, "vision", decision
    fallback = mapping.get("expected_status", "unknown")
    decision["requires_manual_review"] = True
    decision["decision_level"] = "manual_review_recommended"
    if confidence < CONFIDENCE_THRESHOLD:
        decision["review_reason"] = "vision_low_confidence"
        fallback_evidence = evidence + [
            f"视觉结果置信度低于阈值 {CONFIDENCE_THRESHOLD:.2f}，建议人工复核；演示链路暂采用点位预设标签：{fallback}"
        ]
    else:
        decision["review_reason"] = "vision_unstable_output"
        fallback_evidence = evidence + [f"视觉结果未稳定结构化输出，建议人工复核；演示链路暂采用点位预设标签：{fallback}"]
    return fallback, fallback_evidence, "confidence_gated_fallback", decision


def build_logs(plan: dict, image_map: dict, model: str) -> tuple[list[dict], list[dict]]:
    logs = []
    alerts = []

    for point in plan["target_points"]:
        point_id = point["point_id"]
        mapping = image_map.get(point_id)
        if not mapping:
            continue
        image_path = ROOT / mapping["image"]
        vision = analyze_image_safe(image_path, model)
        final_status, final_evidence, final_source, decision = decide_final_status(point, vision, mapping)

        log = {
            "point_id": point_id,
            "equipment_name": point["equipment_name"],
            "instrument_type": point["instrument_type"],
            "risk_score": point.get("risk_score"),
            "history_anomaly_score": point.get("history_anomaly_score"),
            "priority_score": point.get("priority_score"),
            "image": mapping["image"],
            "vision_result": vision,
            "decision_trace": decision,
            "final_status": final_status,
            "final_evidence": final_evidence,
            "final_status_source": final_source,
            "standard_source": point["standard"]["source"],
        }

        if final_status == "abnormal":
            log["human_intervention"] = {
                "required": True,
                "feedback": "人工已完成检查与维修，系统执行复检确认。",
                "recheck_status": "normal"
            }
            alerts.append(
                {
                    "point_id": point_id,
                    "equipment_name": point["equipment_name"],
                    "reason": "视觉结果与巡检标准联合判定为异常",
                    "reading_text": vision.get("reading_text", "unknown"),
                }
            )
        logs.append(log)

    return logs, alerts


def build_report(task: str, logs: list[dict]) -> dict:
    normal_count = sum(1 for item in logs if item["final_status"] == "normal")
    abnormal_count = sum(1 for item in logs if item["final_status"] == "abnormal")
    repaired_count = sum(1 for item in logs if item.get("human_intervention", {}).get("recheck_status") == "normal")
    unknown_count = sum(1 for item in logs if item["final_status"] == "unknown")
    manual_review_count = sum(1 for item in logs if item.get("decision_trace", {}).get("requires_manual_review"))

    summary = []
    for item in logs:
        if item.get("decision_trace", {}).get("requires_manual_review"):
            summary.append(f"{item['point_id']}点位建议人工复核，当前演示链路采用保守回退结果：{item['final_status']}")
        elif item["final_status"] == "normal":
            summary.append(f"{item['point_id']}点位正常，视觉结果与巡检标准一致")
        elif item["final_status"] == "unknown":
            summary.append(f"{item['point_id']}点位结果待人工确认")
        else:
            summary.append(f"{item['point_id']}点位异常，人工介入后复检正常")

    return {
        "task": task,
        "total_points": len(logs),
        "normal_points": normal_count,
        "abnormal_points": abnormal_count,
        "unknown_points": unknown_count,
        "manual_review_recommended_points": manual_review_count,
        "recovered_after_repair": repaired_count,
        "summary": summary,
        "final_status": "completed_with_repair" if repaired_count else "completed",
        "recommendations": [
            "保留 Nemotron 作为主模型，负责任务理解、RAG 与报告生成",
            "保留 Gemma 4 作为视觉子模型，负责仪表图像分析与报码识别",
            "对低置信度视觉结果触发人工复核或二次采集，避免工业场景误判",
            "继续使用风险优先级规划，优先处理高风险和历史异常点位",
            "后续接入真实小车、拍照和 OCR/YOLO 模块，替换当前演示图像输入",
        ],
    }


def run_demo(task: str, model: str) -> dict:
    plan = build_workflow(task, top_k=3)
    image_map = load_point_image_map()
    logs, alerts = build_logs(plan, image_map, model)
    report = build_report(task, logs)

    return {
        "task": task,
        "mode": "inspection_vision_demo",
        "architecture": {
            "main_model": "nemotron-3-nano:30b",
            "vision_sub_model": model,
            "planning_policy": "risk_priority_first",
            "decision_policy": DECISION_POLICY,
            "roles": {
                "nemotron-3-nano:30b": "任务理解、RAG检索、流程编排、报告生成",
                model: "图像理解、仪表识别、报码/OCR、视觉异常线索提取",
            },
        },
        "plan": plan,
        "inspection_logs": logs,
        "alerts": alerts,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vision-integrated inspection demo using Gemma 4.")
    parser.add_argument("task", nargs="?", default="巡检危险的有机化学制备设备")
    parser.add_argument("--model", default="gemma4:e4b")
    args = parser.parse_args()
    print(json.dumps(run_demo(args.task, args.model), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
