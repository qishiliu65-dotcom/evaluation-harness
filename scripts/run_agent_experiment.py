"""Explicit opt-in entry point for the existing paid M4 experiment."""
import argparse
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--allow-paid-api", action="store_true")
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not args.allow_paid_api:
        parser.error("Real API calls require --allow-paid-api (may incur charges)")
    if args.output.exists():
        parser.error("Output exists; choose a new filename")

    from eval_harness.agent_experiment import (
        load_agent_cases, run_agent_experiment, save_agent_experiment,
    )
    from eval_harness.reproducibility import compute_file_sha256
    from eval_harness.systems import LLMSystem

    dataset = "data/agent_cases_v0.1.jsonl"
    sha256 = compute_file_sha256(dataset)
    if sha256 != "0abd00c7d717a44331d79a7b4fd23c38b44098c7d80b77512a3ebeaf030f8718":
        parser.error("Dataset SHA-256 mismatch")
    cases = load_agent_cases(dataset)
    llm = LLMSystem(args.model)
    report = run_agent_experiment(cases=cases, llm=llm)
    report["metadata"] = {
        "dataset_version": "agent_cases_v0.1",
        "dataset_sha256": sha256,
        "model": llm.model,
        "case_count": len(cases),
        "evaluation_protocol": "explicit_tool_instruction_baseline",
        "argument_matching": "case_level_strict_json",
    }
    save_agent_experiment(report, str(args.output))
    print(report["summary"])


if __name__ == "__main__":
    main()
