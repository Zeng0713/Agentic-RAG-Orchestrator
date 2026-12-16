import math
import re
from collections import Counter

DEFAULT_BM25_K1 = 1.5
DEFAULT_BM25_B = 0.75
DEFAULT_RRF_K = 60

# 仅过滤极高频语法虚词，避免误伤业务术语和专有名词
_STOPWORDS = frozenset({
    "的", "了", "是", "在", "和", "与", "或", "吗", "呢", "吧",
    "啊", "呀", "么", "什", "什么", "这", "那", "有", "之", "中",
    "为", "对", "把", "被", "从", "到", "就", "也", "都", "而",
    "及", "着", "过",
})

_TOKEN_PATTERN = re.compile(r"[a-z0-9]+(?:[-_][a-z0-9]+)*|[\u4e00-\u9fff]+")


def tokenize(text):
    """
    中英文混合分词：
    - 英文、数字、报错码/型号（如 BGE-M3、ERR-4091）保留完整小写词，
      含连字符或下划线时同时拆出子词，便于前缀或部分匹配。
    - 连续中文片段先去除常见单字虚词，再生成 2-gram 双字词与单字，
      零外部词典依赖即可兼顾精确词组与短词召回。
    """
    if not text:
        return []

    tokens = []
    for match in _TOKEN_PATTERN.findall(text.lower()):
        if match[0].isascii():
            tokens.append(match)
            if "-" in match or "_" in match:
                parts = [part for part in re.split(r"[-_]+", match) if part]
                tokens.extend(parts)
            continue

        # 过滤高频虚词，再按相邻连续段切分 2-gram 与单字
        segment = []
        for ch in match:
            if ch in _STOPWORDS:
                _emit_cjk_tokens(segment, tokens)
                segment = []
            else:
                segment.append(ch)
        _emit_cjk_tokens(segment, tokens)

    return tokens


def _emit_cjk_tokens(chars, output):
    if not chars:
        return
    if len(chars) >= 2:
        for index in range(len(chars) - 1):
            output.append(chars[index] + chars[index + 1])
    output.extend(chars)


class BM25Index:
    """
    轻量级纯 Python Okapi BM25 全文检索索引。
    使用 Lucene 平滑 IDF：log(1 + (N - df + 0.5) / (df + 0.5))，
    保证在小规模知识库上也不会出现负数 IDF。
    """

    def __init__(self, documents, k1=DEFAULT_BM25_K1, b=DEFAULT_BM25_B):
        self.documents = list(documents)
        self.k1 = k1
        self.b = b
        self._doc_term_freqs = []
        self._doc_lengths = []
        self._doc_freqs = Counter()

        for doc in self.documents:
            terms = tokenize(doc.page_content)
            term_freq = Counter(terms)
            self._doc_term_freqs.append(term_freq)
            self._doc_lengths.append(len(terms))
            for term in term_freq:
                self._doc_freqs[term] += 1

        self._corpus_size = len(self.documents)
        self._avgdl = (
            sum(self._doc_lengths) / self._corpus_size
            if self._corpus_size > 0
            else 0.0
        )

    def _idf(self, term):
        df = self._doc_freqs.get(term, 0)
        if df == 0 or self._corpus_size == 0:
            return 0.0
        return math.log(
            1.0 + (self._corpus_size - df + 0.5) / (df + 0.5)
        )

    def score(self, query_terms, doc_index):
        if not query_terms or self._avgdl == 0.0:
            return 0.0

        term_freq = self._doc_term_freqs[doc_index]
        doc_len = self._doc_lengths[doc_index]
        norm = 1.0 - self.b + self.b * (doc_len / self._avgdl)

        total = 0.0
        for term in query_terms:
            tf = term_freq.get(term, 0)
            if tf == 0:
                continue
            idf = self._idf(term)
            total += idf * (tf * (self.k1 + 1.0)) / (tf + self.k1 * norm)
        return total

    def search(self, question, k=4):
        """
        返回 BM25 得分大于 0 的前 k 条 (Document, score) 结果。
        """
        if not self.documents or k <= 0:
            return []

        query_terms = tokenize(question)
        if not query_terms:
            return []

        scored = []
        for index, doc in enumerate(self.documents):
            doc_score = self.score(query_terms, index)
            if doc_score > 0.0:
                scored.append((doc, doc_score))

        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:k]


def find_title_match(question, documents):
    """
    根据用户问题中的关键词，
    寻找标题最匹配的 Markdown 片段。
    """
    question_lower = question.lower().strip()

    best_doc = None
    best_score = 0

    for doc in documents:
        lines = doc.page_content.splitlines()
        if not lines:
            continue
        title = lines[0].strip()

        if not title.startswith("## "):
            continue

        clean_title = title.replace("## ", "", 1).strip()
        topic = clean_title.replace("什么是", "", 1).strip()
        topic_lower = topic.lower()
        keywords = topic_lower.split("的")

        score = 0
        for keyword in keywords:
            keyword = keyword.strip()
            if keyword and keyword in question_lower:
                score += len(keyword)

        if score > best_score:
            best_score = score
            best_doc = doc

    return best_doc


def reciprocal_rank_fusion(
    ranked_lists,
    rrf_k=DEFAULT_RRF_K,
    max_results=3,
    bm25_scores=None,
):
    """
    倒数排名融合（Reciprocal Rank Fusion, RRF）：
    对多路检索结果按 1 / (rrf_k + rank) 累加排名分，
    避免直接相加不同量纲的原始相似度分数，并自动去重。
    """
    bm25_scores = bm25_scores or {}
    rrf_totals = {}
    docs_by_key = {}
    first_seen = {}

    for doc_list in ranked_lists:
        seen_in_list = set()
        rank = 0
        for doc in doc_list:
            key = doc.page_content
            if key in seen_in_list:
                continue
            seen_in_list.add(key)
            rank += 1

            if key not in docs_by_key:
                docs_by_key[key] = doc
                first_seen[key] = len(first_seen)
                rrf_totals[key] = 0.0

            rrf_totals[key] += 1.0 / (rrf_k + rank)

    ordered_keys = sorted(
        rrf_totals.keys(),
        key=lambda key: (
            rrf_totals[key],
            bm25_scores.get(key, 0.0),
            -first_seen[key],
        ),
        reverse=True,
    )

    return [docs_by_key[key] for key in ordered_keys[:max_results]]


def retrieve_documents(
    question,
    documents,
    vector_store,
    k=4,
    max_results=3,
    bm25_index=None,
    rrf_k=DEFAULT_RRF_K,
):
    """
    BM25 全文关键词检索 + 向量语义检索 + 标题精确匹配，
    通过 RRF（倒数排名融合）合并去重后返回最终参考片段。
    """
    # Web wraps retrieval to keep BM25/title and vector reads consistent during writes.
    retrieve = getattr(vector_store, "retrieve", None)
    if callable(retrieve):
        return retrieve(question, k=k, max_results=max_results)

    # 1. BM25 全文关键词检索
    index = bm25_index if bm25_index is not None else BM25Index(documents)
    bm25_results = index.search(question, k=k)
    bm25_docs = [doc for doc, _score in bm25_results]
    bm25_scores = {doc.page_content: doc_score for doc, doc_score in bm25_results}

    # 2. 向量语义相似度检索
    vector_results = vector_store.similarity_search_with_score(
        question,
        k=k,
    )
    vector_docs = [doc for doc, _score in vector_results]

    # 3. 精确标题匹配信号（命中 Markdown 章节标题时增强排序权重）
    matched_doc = find_title_match(question, documents)

    ranked_lists = [vector_docs, bm25_docs]
    if matched_doc is not None:
        ranked_lists.append([matched_doc])

    # 4. RRF 倒数排名融合与去重截断
    return reciprocal_rank_fusion(
        ranked_lists,
        rrf_k=rrf_k,
        max_results=max_results,
        bm25_scores=bm25_scores,
    )
