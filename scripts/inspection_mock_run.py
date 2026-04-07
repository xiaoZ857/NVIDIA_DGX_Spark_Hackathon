#!/usr/bin/env python3
import argparse
import json
from pathlib import Path

from inspection_workflow import build_workflow


ROOT = Path(__file__).resolve().parent.parent
MOCK_RESULTS_PATH = ROOT / "data" / "mock_inspection_results.json"


def load_mock_results() -> dict:
    return json.loads(MOCK_RESULTS_PATH.read_text(encoding="utf-8"))


def build_point_log(point: dict, mock: dict) -> dict:
    log = {
        "point_id": point["point_id"],
        "equipment_name": point["equipment_name"],
        "instrument_type": point["instrument_type"],
        "capture_file": mock["capture_file"],
        "reading": mock["reading"],
        "status": mock["status"],
        "evidence": mock["evidence"],
        "action": "记录正常结果并继续下一个点位" if mock["status"] == "normal" else "触发异常告警并等待人工处理",
    }
    if mock["status"] == "abnormal" and mock.get("recheck"):
        log["human_intervention"] = {
            "required": True,
            "feedback": mock.get("repair_feedback", "人工已完成处理"),
            "recheck": {
                "capture_file": mock["recheck"]["capture_file"],
                "reading": mock["recheck"]["reading"],
                "status": mock["recheck"]["status"],
                "evidence": mock["recheck"]["evidence"],
            },
        }
    return log


def generate_report(task: str, logs: list[dict]) -> dict:
    total_points = len(logs)
    abnormal_points = [item for item in logs if item["status"] == "abnormal"]
    repaired_points = [item for item in abnormal_points if item.get("human_intervention", {}).get("recheck", {}).get("status") == "normal"]

    summary_lines = []
    for item in logs:
        if item["status"] == "normal":
            summary_lines.append(f"{item['point_id']}点位正常，读数{item['reading']}")
        else:
            recheck = item["human_intervention"]["recheck"]
            summary_lines.append(
                f"{item['point_id']}点位初检异常（读数{item['reading']}），人工处理后复检正常（读数{recheck['reading']}）"
            )

    return {
        "task": task,
        "total_points": total_points,
        "normal_points": total_points - len(abnormal_points),
        "abnormal_points": len(abnormal_points),
        "recovered_after_repair": len(repaired_points),
        "summary": summary_lines,
        "recommendations": [
            "继续保留高风险点位A/B/C为优先巡检对象",
            "对数字电源仪类设备增加异常码专项检查",
            "接入真实拍照与OCR后，将mock结果替换为现场判定结果",
        ],
        "final_status": "completed_with_repair" if repaired_points else "completed",
    }


def run_mock(task: str, top_k: int) -> dict:
    workflow = build_workflow(task, top_k)
    mock_results = load_mock_results()

    logs = []
    alerts = []

    for point in workflow["target_points"]:
        mock = mock_results.get(point["point_id"])
        if not mock:
            continue
        log = build_point_log(point, mock)
        logs.append(log)
        if mock["status"] == "abnormal":
            alerts.append(
                {
                    "point_id": point["point_id"],
                    "equipment_name": point["equipment_name"],
                    "reason": "命中异常判定标准，需要人工介入",
                    "initial_reading": mock["reading"],
                    "repair_feedback": mock.get("repair_feedback"),
                }
            )

    report = generate_report(task, logs)

    return {
        "task": task,
        "mode": "mock_inspection_run",
        "plan": workflow,
        "inspection_logs": logs,
        "alerts": alerts,
        "report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a mock chemical inspection loop.")
    parser.add_argument("task", help="High-level inspection task")
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps(run_mock(args.task, args.top_k), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

