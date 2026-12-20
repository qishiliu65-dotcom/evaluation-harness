"""从仓库根目录运行 python -m eval_harness.claims.retrieval_experiment。"""

import argparse
import json
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from ..dataset import load_retrieval_cases
from ..models import RetrievalCase
from ..reproducibility import compute_file_sha256
from ..retrieval_metrics import compute_mrr, compute_recall_at_k, compute_reciprocal_rank
from .rule_retrieval import Mode, RuleRetriever, positive_hits


RULES = Path("data/claims/zh_rules_v0.1.json")
CASES = Path("data/claims/zh_retrieval_cases_v0.1.jsonl")
K = 3


def _metrics(rankings: list[list[str]], gold: list[list[str]]) -> dict:
    """只用于确有对应条款的提问。未命中保留在分母中。"""
    return {
        "recall_at_1": mean(compute_recall_at_k(r, g, 1) for r, g in zip(rankings, gold)),
        "recall_at_3": mean(compute_recall_at_k(r, g, K) for r, g in zip(rankings, gold)),
        "mrr_at_3": compute_mrr([r[:K] for r in rankings], gold),
        "mrr": compute_mrr(rankings, gold),
    }


def _run(rules: dict[str, str], cases: list[RetrievalCase], mode: Mode) -> dict:
    retriever = RuleRetriever(rules, mode)
    rows = []
    for case in cases:
        raw = retriever.rank_all(case.query)
        hits = positive_hits(raw)
        ids = [item.chunk.id for item in hits]
        gold = case.relevant_chunk_ids
        row = {
            "id": case.id,
            "query": case.query,
            "tokens": retriever.tokenize(case.query),
            "relevant_ids": gold,
            "raw_ranking": [item.chunk.id for item in raw],
            "scores": {item.chunk.id: item.score for item in raw},
            "all_zero": all(item.score == 0 for item in raw),
            "positive_top_tie": len(hits) > 1 and hits[0].score == hits[1].score,
            "positive_ranking": ids,
        }
        if gold:
            row["recall_at_1"] = compute_recall_at_k(ids, gold, 1)
            row["recall_at_3"] = compute_recall_at_k(ids, gold, K)
            row["rr_at_3"] = compute_reciprocal_rank(ids[:K], gold)
        else:
            row["correct_abstention"] = not ids
        rows.append(row)

    relevant = [row for row in rows if row["relevant_ids"]]
    unrelated = [row for row in rows if not row["relevant_ids"]]
    gold = [row["relevant_ids"] for row in relevant]
    return {
        "mode": mode,
        "rule_order": list(rules),
        "rule_tokens": {key: retriever.tokenize(text) for key, text in rules.items()},
        "summary": {
            "relevant_count": len(relevant),
            "unrelated_count": len(unrelated),
            "all_zero_count": sum(row["all_zero"] for row in rows),
            "correct_abstentions": sum(row["correct_abstention"] for row in unrelated),
            "raw": _metrics([row["raw_ranking"] for row in relevant], gold),
            "positive_only": _metrics([row["positive_ranking"] for row in relevant], gold),
        },
        "queries": rows,
    }


def run_experiment() -> dict:
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    cases = load_retrieval_cases(str(CASES))
    if not any(case.relevant_chunk_ids for case in cases):
        raise ValueError("Need at least one query with a relevant rule")
    if len({case.id for case in cases}) != len(cases):
        raise ValueError("Duplicate query ID")
    for case in cases:
        if set(case.relevant_chunk_ids) - rules.keys():
            raise ValueError(f"Unknown rule ID in {case.id}")
    reversed_rules = dict(reversed(list(rules.items())))
    return {
        "experiment": "M6.7 Chinese BM25 v0.1",
        "rank_bm25_version": version("rank-bm25"),
        "top_k": K,
        "inputs_sha256": {p.as_posix(): compute_file_sha256(str(p)) for p in (RULES, CASES)},
        "evaluation": {
            "raw": "原检索器完整排序，含零分项；同分按输入顺序。",
            "positive_only": "只保留 BM25 分数大于 0 的条款，同分按输入顺序。",
            "metrics": "有对应规则的问题计算平均 Recall@1、Recall@3、MRR@3 和全排名 MRR。",
            "abstention": "无对应规则的问题单独计数；没有返回正分条款才算正确。",
        },
        "rules": rules,
        "runs": [
            _run(order, cases, mode)
            for order in (rules, reversed_rules)
            for mode in ("regex", "bigram")
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, help="保存到新的 JSON 文件；默认只打印摘要")
    args = parser.parse_args()
    report = run_experiment()
    print("Positive scores only | Recall@1 Recall@3 MRR@3 | unrelated abstentions | all-zero")
    for run in report["runs"]:
        summary = run["summary"]
        metrics = summary["positive_only"]
        print(
            f"{run['mode']:7} first={run['rule_order'][0]}  "
            f"{metrics['recall_at_1']:.3f}  {metrics['recall_at_3']:.3f}  "
            f"{metrics['mrr_at_3']:.3f}  "
            f"{summary['correct_abstentions']}/{summary['unrelated_count']} | "
            f"{summary['all_zero_count']}/{len(run['queries'])}"
        )
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as file:
            json.dump(report, file, ensure_ascii=False, indent=2, allow_nan=False)
        print(f"Saved {args.output}")


if __name__ == "__main__":
    main()
