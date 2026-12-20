"""Audit recorded M1/M3/M4/M6 evidence locally. Never constructs an API client."""
import json
from pathlib import Path

from eval_harness.agent_experiment import load_agent_cases
from eval_harness.agent_metrics import (
    compute_argument_accuracy, compute_tool_selection_accuracy,
)
from eval_harness.claims.experiment import run_experiment
from eval_harness.reproducibility import compute_file_sha256


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def check_hash(path, expected):
    require(compute_file_sha256(path) == expected, f"SHA-256 mismatch: {path}")


def verify_claims():
    for version in ("v0.1", "v0.2"):
        dataset = Path(f"data/claims/review_dev_{version}.jsonl")
        recorded = read(f"results/claims/{dataset.stem}_mock.json")
        require(run_experiment(dataset) == recorded, f"Offline review mismatch: {dataset}")
    for path, digest in read("results/claims/zh_bm25_v0.1.json")["inputs_sha256"].items():
        check_hash(path, digest)
    replay = read("results/claims/claims_field_replay.json")
    baseline = replay["baseline"]
    check_hash(baseline["report"], baseline["sha256"])
    check_hash("data/claims/review_dev_v0.2.jsonl", replay["dataset_sha256"])
    live = read(baseline["report"])
    require(live["dataset_sha256"] == replay["dataset_sha256"]
            and live["case_id"] == replay["case_id"], "Replay input mismatch")
    require([q["tool_record"] for q in live["queries"]]
            == [q["tool_record"] for q in replay["replay"]["queries"]], "Replay tool mismatch")
    print("PASS: M6 offline reviews, retrieval inputs and replay provenance")


def main():
    verify_claims()
    for mode in ("exact", "normalized"):
        report = read(f"results/eval_v0.1_{mode}.json")
        check_hash("data/eval_cases.jsonl", report["dataset_sha256"])
    rag = read("results/rag_experiment_qwen_v0.1.json")["summary"]
    check_hash("data/retrieval_cases_v0.1.jsonl", rag["dataset_sha256"])
    for document_id, expected in rag["document_sha256"].items():
        check_hash(f"data/rag_docs/{document_id}.txt", expected)

    report = read("results/agent_experiment_qwen_v0.1.json")
    check_hash("data/agent_cases_v0.1.jsonl", report["metadata"]["dataset_sha256"])
    cases = load_agent_cases("data/agent_cases_v0.1.jsonl")
    results = report["case_results"]
    require([c["case_id"] for c in cases] == [r["case_id"] for r in results],
            "Agent case IDs/order mismatch")
    n = len(cases)
    require(n == report["metadata"]["case_count"] == report["summary"]["case_count"],
            "Agent case count mismatch")
    for case, result in zip(cases, results):
        if result["status"] == "completed":
            selection = compute_tool_selection_accuracy(case["expected_tool_calls"], result["tool_calls"])
            arguments = compute_argument_accuracy(case["expected_tool_calls"], result["tool_calls"])
        else:
            require(result["status"] == "failed", "Unknown Agent status")
            selection = arguments = 0.0
        require(selection == result["tool_selection_accuracy"], "Tool score mismatch")
        require(arguments == result["argument_accuracy"], "Argument score mismatch")
    summary = report["summary"]
    completed = sum(r["status"] == "completed" for r in results)
    require(completed == summary["completed_count"], "Completion count mismatch")
    require(n - completed == summary["failed_count"], "Failure count mismatch")
    require(completed / n == summary["completion_rate"], "Completion rate mismatch")
    for metric in ("tool_selection_accuracy", "argument_accuracy"):
        require(sum(r[metric] for r in results) / n == summary[metric], f"Summary mismatch: {metric}")
    print("PASS: M1/M3/M4 input SHA-256; M4 case IDs, counts and existing metrics")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Recorded-run audit only; final-answer correctness is not evaluated.")


if __name__ == "__main__":
    main()
