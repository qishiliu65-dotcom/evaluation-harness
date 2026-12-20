import json
from collections import Counter
from itertools import permutations

import pytest

from eval_harness.claims.retrieval_experiment import RULES, run_experiment
from eval_harness.claims.rule_retrieval import RuleRetriever, tokenize_bigrams
from eval_harness.models import Chunk
from eval_harness.retrieval import BM25Retriever, tokenize


QUERY = "门诊缺少费用明细怎么办？"


@pytest.fixture
def rules():
    return json.loads(RULES.read_text(encoding="utf-8"))


def test_bigram_tokens_and_unchanged_original_tokenizer():
    assert tokenize(QUERY) == ["门诊缺少费用明细怎么办"]
    assert tokenize_bigrams(QUERY) == [
        "门诊", "诊缺", "缺少", "少费", "费用", "用明", "明细", "细怎", "怎么", "么办"
    ]
    assert tokenize("HTTP 500 Error!") == ["http", "500", "error"]


def test_no_bigrams_across_punctuation_whitespace_or_numbers():
    assert tokenize_bigrams("门诊，费用 明细。A12住院") == ["门诊", "费用", "明细", "a12", "住院"]
    assert tokenize_bigrams("费，明！") == []


@pytest.mark.parametrize("reverse", [False, True])
def test_baseline_reproduces_zero_score_input_order(rules, reverse):
    if reverse:
        rules = dict(reversed(list(rules.items())))
    chunks = [Chunk(id=key, document_id=key, text=text) for key, text in rules.items()]
    original = BM25Retriever(chunks)
    wrapper = RuleRetriever(rules, "regex")
    raw = wrapper.rank_all(QUERY)
    assert raw == original.retrieve(QUERY, 4)
    assert [item.chunk.id for item in raw] == list(rules)
    assert all(item.score == 0 for item in raw)
    assert wrapper.retrieve(QUERY) == []


@pytest.mark.parametrize("reverse", [False, True])
def test_bigram_finds_outpatient_rule_without_zero_score_padding(rules, reverse):
    if reverse:
        rules = dict(reversed(list(rules.items())))
    hits = RuleRetriever(rules, "bigram").retrieve(QUERY, top_k=3)
    assert len(hits) == 1
    assert hits[0].chunk.id == "ZH-R4"
    assert hits[0].chunk.text == "门诊申请需提供费用明细。"
    assert hits[0].score > 0


def test_all_24_orders_distinguish_unique_hit_from_positive_tie(rules):
    queries = [
        (QUERY, "ZH-R4"),
        ("因突发外伤申请理赔，要写清事发经过吗？", "ZH-R2"),
    ]
    counts = {query: Counter() for query, _ in queries}
    for order in permutations(rules.items()):
        retriever = RuleRetriever(dict(order), "bigram")
        for query, target in queries:
            ids = [item.chunk.id for item in retriever.retrieve(query)]
            counts[query][ids.index(target) + 1] += 1
    assert counts[QUERY] == {1: 24}
    assert counts[queries[1][0]] == {1: 8, 2: 8, 3: 8}


@pytest.mark.parametrize("mode", ["regex", "bigram"])
def test_unrelated_and_empty_query_do_not_return_zero_score_rules(rules, mode):
    retriever = RuleRetriever(rules, mode)
    assert retriever.retrieve("今天上海天气怎么样？") == []
    assert retriever.retrieve("") == []
    with pytest.raises(ValueError):
        retriever.retrieve(QUERY, top_k=0)


def test_invalid_inputs_are_rejected(rules):
    with pytest.raises(ValueError):
        RuleRetriever(rules, "typo")
    with pytest.raises(ValueError):
        RuleRetriever({}, "bigram")
    with pytest.raises(ValueError):
        RuleRetriever({"empty": "？"}, "bigram")


def test_experiment_keeps_no_gold_queries_out_of_ranking_metrics():
    report = run_experiment()
    assert len(report["runs"]) == 4
    for run in report["runs"]:
        summary = run["summary"]
        assert summary["relevant_count"] == 9
        assert summary["unrelated_count"] == 3
        rows = run["queries"]
        gold = [row for row in rows if row["relevant_ids"]]
        unrelated = [row for row in rows if not row["relevant_ids"]]
        assert all("rr_at_3" not in row for row in unrelated)
        assert summary["correct_abstentions"] == sum(
            not row["positive_ranking"] for row in unrelated
        )
        metrics = summary["positive_only"]
        assert metrics["mrr_at_3"] == pytest.approx(sum(r["rr_at_3"] for r in gold) / 9)
        if run["mode"] == "regex":
            assert summary["all_zero_count"] == 12
            assert summary["raw"]["recall_at_3"] > 0
            assert metrics["recall_at_3"] == metrics["mrr"] == 0
        else:
            assert metrics["recall_at_1"] == pytest.approx(7 / 9)
            assert metrics["recall_at_3"] == pytest.approx(8 / 9)
            assert metrics["mrr_at_3"] == pytest.approx((7 + 0.5) / 9)
            assert summary["correct_abstentions"] == 2
