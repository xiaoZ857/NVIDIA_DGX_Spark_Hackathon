#!/usr/bin/env python3
import argparse
import json
import math
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
TEXT_DIR = ROOT / "Instrument_Inspection_Trolley"
SPATIAL_PATH = ROOT / "data" / "spatial_points.json"

TEXT_DOCS = [
    {
        "id": "pressure_gauge",
        "name": "弹簧管压力计",
        "aliases": ["弹簧管压力计", "压力计", "压力表", "弹簧管压力表"],
        "path": TEXT_DIR / "chunk1_spring_pressure.md",
    },
    {
        "id": "flowmeter",
        "name": "转子流量计",
        "aliases": ["转子流量计", "流量计", "流量表"],
        "path": TEXT_DIR / "chunk2_flowmeter.md",
    },
    {
        "id": "digital_power",
        "name": "BIO-RAD PowerPac Basic 数字电源仪",
        "aliases": ["数字电源仪", "BIO-RAD", "PowerPac", "电源仪", "数字仪表"],
        "path": TEXT_DIR / "chunk3_digital_power.md",
    },
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", "", text).lower()


def extract_terms(text: str) -> set[str]:
    compact = normalize(text)
    terms = set()
    for token in re.findall(r"[\u4e00-\u9fff]{1,8}|[a-zA-Z0-9_.:-]+", text.lower()):
        token = token.strip()
        if token:
            terms.add(token.lower())
    for i in range(max(len(compact) - 1, 0)):
        terms.add(compact[i : i + 2])
    return {term for term in terms if term}


def score_query(query: str, candidates: list[str], content: str = "") -> float:
    query_norm = normalize(query)
    query_terms = extract_terms(query)
    score = 0.0

    for candidate in candidates:
        candidate_norm = normalize(candidate)
        if candidate_norm and candidate_norm in query_norm:
            score += 8.0
        candidate_terms = extract_terms(candidate)
        score += len(query_terms & candidate_terms) * 2.0

    if content:
        content_terms = extract_terms(content[:1200])
        score += len(query_terms & content_terms) * 0.2

    return score


def load_text_docs() -> list[dict]:
    docs = []
    for item in TEXT_DOCS:
        content = item["path"].read_text(encoding="utf-8")
        docs.append({**item, "content": content})
    return docs


def query_text_rag(query: str, top_k: int) -> dict:
    docs = load_text_docs()
    ranked = []
    for doc in docs:
        score = score_query(query, [doc["name"], *doc["aliases"]], doc["content"])
        ranked.append(
            {
                "id": doc["id"],
                "name": doc["name"],
                "score": round(score, 3),
                "path": str(doc["path"].relative_to(ROOT)),
                "content": doc["content"],
            }
        )
    ranked.sort(key=lambda item: item["score"], reverse=True)
    best = ranked[:top_k]
    return {
        "mode": "text",
        "query": query,
        "matched": bool(best and best[0]["score"] > 0),
        "results": best,
    }


def load_spatial_points() -> list[dict]:
    return json.loads(SPATIAL_PATH.read_text(encoding="utf-8"))


def score_point(query: str, point: dict) -> float:
    candidates = [
        point["point_id"],
        point["equipment_name"],
        point["equipment_type"],
        point["instrument_type"],
        point["instrument_query"],
        point["description"],
        *point["scene_tags"],
    ]
    score = score_query(query, candidates)
    risk_bonus = {"high": 1.5, "medium": 0.7, "low": 0.3}.get(point["risk_level"], 0.0)
    risk_score_bonus = point.get("risk_score", 0.0) * 0.35
    history_bonus = point.get("history_anomaly_score", 0.0) * 1.5
    return score + risk_bonus + risk_score_bonus + history_bonus


def query_spatial_rag(query: str, top_k: int) -> dict:
    points = load_spatial_points()
    ranked = []
    for point in points:
        item = dict(point)
        item["score"] = round(score_point(query, point), 3)
        item["priority_score"] = round(
            item["score"] + point.get("risk_score", 0.0) * 0.25 + point.get("history_anomaly_score", 0.0),
            3,
        )
        ranked.append(item)
    ranked.sort(key=lambda item: (-item["priority_score"], item["inspection_priority"]))
    best = ranked[:top_k]
    return {
        "mode": "spatial",
        "query": query,
        "matched": bool(best and best[0]["score"] > 0),
        "results": best,
    }


def plan_route(points: list[dict]) -> list[dict]:
    ordered = sorted(
        points,
        key=lambda item: (
            -item.get("priority_score", item.get("score", 0.0)),
            item["coords"]["row"],
            item["coords"]["col"],
        ),
    )
    route = []
    last_x, last_y = 0, 0
    total_distance = 0.0
    for point in ordered:
        x = point["coords"]["x"]
        y = point["coords"]["y"]
        step_distance = abs(x - last_x) + abs(y - last_y)
        total_distance += step_distance
        route.append(
            {
                "point_id": point["point_id"],
                "equipment_name": point["equipment_name"],
                "coords": point["coords"],
                "priority_score": point.get("priority_score"),
                "step_distance": step_distance,
            }
        )
        last_x, last_y = x, y
    return {"route": route, "estimated_manhattan_distance": total_distance}


def plan_inspection(query: str, top_k: int) -> dict:
    spatial = query_spatial_rag(query, top_k)
    results = spatial["results"]
    route = plan_route(results) if results else {"route": [], "estimated_manhattan_distance": 0}
    return {
        "mode": "plan",
        "query": query,
        "matched": spatial["matched"],
        "points": results,
        "route": route,
    }


def emit(result: dict) -> None:
    print(json.dumps(result, ensure_ascii=False, indent=2))


def main() -> None:
    parser = argparse.ArgumentParser(description="Local retrieval tools for chemical inspection OpenClaw.")
    sub = parser.add_subparsers(dest="command", required=True)

    text_cmd = sub.add_parser("text", help="Query instrument inspection standards.")
    text_cmd.add_argument("query")
    text_cmd.add_argument("--top-k", type=int, default=1)

    spatial_cmd = sub.add_parser("spatial", help="Query inspection points and spatial metadata.")
    spatial_cmd.add_argument("query")
    spatial_cmd.add_argument("--top-k", type=int, default=3)

    plan_cmd = sub.add_parser("plan", help="Plan inspection points for a high-level task.")
    plan_cmd.add_argument("query")
    plan_cmd.add_argument("--top-k", type=int, default=3)

    args = parser.parse_args()
    if args.command == "text":
        emit(query_text_rag(args.query, args.top_k))
    elif args.command == "spatial":
        emit(query_spatial_rag(args.query, args.top_k))
    else:
        emit(plan_inspection(args.query, args.top_k))


if __name__ == "__main__":
    main()
