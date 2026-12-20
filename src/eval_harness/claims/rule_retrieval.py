"""中文模拟条款的 BM25 分词实验，不改变通用检索器或预审规则。"""

import re
from typing import Literal

from ..models import Chunk, RetrievedChunk
from ..retrieval import BM25Retriever, tokenize


Mode = Literal["regex", "bigram"]


def tokenize_bigrams(text: str) -> list[str]:
    """连续汉字按相邻双字切分，不跨标点或空白；英文和数字保留为词。"""
    tokens = []
    for part in re.findall(r"[\u3400-\u4dbf\u4e00-\u9fff]+|[a-z0-9_]+", text.lower()):
        if part.isascii():
            tokens.append(part)
        else:
            tokens.extend(part[i:i + 2] for i in range(len(part) - 1))
    return tokens


class RuleRetriever:
    """使用同一个 BM25 实现，只有送入索引及查询的分词方式不同。"""

    def __init__(self, rules: dict[str, str], mode: Mode):
        if mode not in ("regex", "bigram"):
            raise ValueError("Unknown tokenizer")
        self.mode = mode
        self.tokenize = tokenize if mode == "regex" else tokenize_bigrams
        self.rules = {
            key: Chunk(id=key, document_id=key, text=text)
            for key, text in rules.items()
        }
        # 只给索引副本插入空格，原检索器的 \w+ 会把每个双字当作一个词。
        chunks = []
        for rule in self.rules.values():
            tokens = self.tokenize(rule.text)
            if not tokens:
                raise ValueError(f"No indexable tokens in {rule.id}")
            text = rule.text if mode == "regex" else " ".join(tokens)
            chunks.append(rule.model_copy(update={"text": text}))
        self._index = BM25Retriever(chunks)

    def rank_all(self, query: str) -> list[RetrievedChunk]:
        """实验保留所有分数，以便发现并列和零分排序。"""
        prepared = query if self.mode == "regex" else " ".join(self.tokenize(query))
        ranked = self._index.retrieve(prepared, len(self.rules))
        return [
            RetrievedChunk(chunk=self.rules[item.chunk.id], score=item.score)
            for item in ranked
        ]

    def retrieve(self, query: str, top_k: int = 3) -> list[RetrievedChunk]:
        """没有正分条款时返回空列表，不用零分项补足 top_k。"""
        if top_k <= 0:
            raise ValueError("top_k must be greater than 0")
        return positive_hits(self.rank_all(query))[:top_k]


def positive_hits(ranked: list[RetrievedChunk]) -> list[RetrievedChunk]:
    return [item for item in ranked if item.score > 0]
