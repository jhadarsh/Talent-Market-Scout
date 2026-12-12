"""Command-line runner.

  python run_cli.py --query "Data Analyst, Bangalore"
  python run_cli.py --generate-samples            (live APIs)
  python run_cli.py --generate-samples --offline  (synthetic, no keys)
"""
from __future__ import annotations

import argparse
import json
import sys
import uuid
from pathlib import Path

from langgraph.types import Command

from src import config, nodes, offline
from src.graph import build_graph, pending_interrupt, run_config

SAMPLES = Path(__file__).parent / "samples"
SCENARIOS = [("clear_run", "Data Analyst, Bangalore", ""),
             ("ambiguous_run", "Engineer, Texas",
              "Software engineer, mid-level, Austin only, report pay in USD")]


def ask_user(payload: dict):
    """Turn an interrupt payload into a resume value from the terminal."""
    if payload["type"] == "plan_review":
        print("\nSearch plan:\n" + json.dumps(payload["plan"], indent=2))
        raw = input("Press Enter to approve, or paste JSON with fields to change: ").strip()
        try:
            return json.loads(raw) if raw else "approve"
        except json.JSONDecodeError:
            print("Not valid JSON; keeping the drafted plan.")
            return "approve"
    print("\nI need a little more detail:")
    for n, question in enumerate(payload["questions"], 1):
        print(f"  {n}. {question}")
    answer = ""
    while not answer:
        answer = input("> ").strip()
    return answer


def run(graph, query: str, scripted_answer: str = "", approve_plan: bool = False,
        currency: str = "") -> tuple[dict, list[str]]:
    cfg = run_config(str(uuid.uuid4()))
    step: object = {"request": query, "approve_plan": approve_plan, "pref_currency": currency}
    qa_log: list[str] = []
    while True:
        for update in graph.stream(step, cfg, stream_mode="updates"):
            for name in update:
                if name != "__interrupt__":
                    print(f"  done: {name}")
        payload = pending_interrupt(graph, cfg)
        if payload is None:
            return graph.get_state(cfg).values, qa_log
        if scripted_answer and payload["type"] == "clarification":
            answer = scripted_answer
            print(f"Questions: {payload['questions']}\nScripted answer: {answer}")
        else:
            answer = ask_user(payload)
        qa_log += [f"Q: {q}" for q in payload.get("questions", [])] + [f"A: {answer}"]
        step = Command(resume=answer)


def save(folder: Path, state: dict, qa_log: list[str], is_offline: bool) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    data = state["final_brief_json"]
    if is_offline:
        data["run_notes"]["data_source"] = offline.BANNER
    (folder / "brief.json").write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", "utf-8")
    (folder / "brief.md").write_text(nodes.render_markdown(data), "utf-8")
    if qa_log:
        header = [offline.BANNER] if is_offline else []
        (folder / "qa_log.txt").write_text("\n".join(header + qa_log) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description="Talent Market Scout")
    parser.add_argument("--query")
    parser.add_argument("--currency", default="", help="preferred reporting currency, e.g. INR")
    parser.add_argument("--approve-plan", action="store_true", help="pause to review the search plan")
    parser.add_argument("--generate-samples", action="store_true")
    parser.add_argument("--offline", action="store_true", help="synthetic data, no API keys")
    args = parser.parse_args()
    if not (args.query or args.generate_samples):
        parser.error("pass --query or --generate-samples")
    if args.offline:
        offline.install()
        print(offline.BANNER)
    elif config.missing_keys():
        sys.exit(f"Missing in .env: {', '.join(config.missing_keys())} (copy .env.example to .env)")

    graph = build_graph()
    if args.generate_samples:
        for name, query, answer in SCENARIOS:
            print(f"\n=== {name}: {query}")
            state, qa_log = run(graph, query, scripted_answer=answer or "Use your best assumption")
            market = state["final_brief_json"]["market"]
            if not market["postings_analysed"]:
                sys.exit(f"No postings for {name}: {state.get('api_errors')}. Sample not saved.")
            save(SAMPLES / name, state, qa_log, args.offline)
            print(f"Saved to samples/{name}/")
    else:
        state, _ = run(graph, args.query, approve_plan=args.approve_plan, currency=args.currency)
        print("\n" + state["final_brief_md"])


if __name__ == "__main__":
    main()
