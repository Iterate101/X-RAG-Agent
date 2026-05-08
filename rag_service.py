import re
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Iterable, List, Optional

from database import (
    ensure_knowledge_storage,
    get_knowledge_chunk_by_index,
    query_all_knowledge_chunks_for_search,
)
from knowledge_service import search_chunks_from_chroma
from schemas import (
    KnowledgeDebugSearchResponse,
    KnowledgeSearchItem,
    KnowledgeVectorSearchItem,
    RagSourceItem,
)


VECTOR_STRONG_MATCH_DISTANCE = 0.55
VECTOR_GUARD_MIN_TERM_HIT_RATE = 0.5
VECTOR_GUARD_MIN_TERM_HIT_COUNT = 2
RAG_NEXT_CHUNK_EXPAND_COUNT = 1
KEYWORD_FALLBACK_MIN_ASCII_TERM_LENGTH = 3
HYBRID_KEYWORD_SCORE_WEIGHT = 1200
HYBRID_VECTOR_SCORE_WEIGHT = 1000
QUESTION_TYPE_CONCEPT = "concept"
QUESTION_TYPE_EXACT_FACT = "exact_fact"
QUESTION_TYPE_SUMMARY = "summary"
QUESTION_TYPE_GENERAL = "general"
QUESTION_TYPE_LABELS = {
    QUESTION_TYPE_CONCEPT: "概念解释",
    QUESTION_TYPE_EXACT_FACT: "精确事实",
    QUESTION_TYPE_SUMMARY: "总结归纳",
    QUESTION_TYPE_GENERAL: "普通问题",
}
VECTOR_STRICT_GUARD_TERMS = [
    "IP",
    "云服务器",
    "生产环境",
    "薪资",
    "内部",
    "公司",
]
VECTOR_GUARD_TERMS = [
    "AI 服务",
    "API Key",
    "Chroma",
    "Embedding",
    "FastAPI",
    "HTTP API",
    "IP",
    "LLM",
    "RAG",
    "README",
    "SQLite",
    "WebSocket",
    "chunks",
    "source_hit_rate",
    "keyword_hit_rate",
    "avg_latency_ms",
    "no_answer_accuracy",
    "云服务器",
    "内部",
    "公司",
    "关键词检索",
    "删除",
    "前端",
    "后端",
    "向量",
    "大模型",
    "接口",
    "日志",
    "流式输出",
    "生产环境",
    "索引",
    "薪资",
    "评测",
    "鉴权",
    "限流",
]
EXACT_FACT_TERMS = [
    "API Key",
    "IP",
    "token",
    "云服务器",
    "内部",
    "公司",
    "地址",
    "密码",
    "生产环境",
    "端口",
    "账号",
    "负责人",
    "薪资",
]
EXACT_FACT_HINTS = [
    "多少",
    "哪一个",
    "哪个",
    "什么时候",
    "谁负责",
    "截止时间",
    "具体值",
]
CONCEPT_HINTS = [
    "是什么",
    "什么是",
    "介绍",
    "解释",
    "含义",
    "概念",
    "原理",
    "作用",
    "用途",
    "为什么",
    "区别",
    "关系",
]
SUMMARY_HINTS = [
    "总结",
    "归纳",
    "概括",
    "梳理",
    "列出",
    "有哪些",
    "步骤",
    "流程",
    "方案",
    "设计",
    "怎么做",
    "如何",
]


@dataclass
class RagHybridSearchResult:
    # 这个类只在服务内部使用，用来把混合检索的中间状态带到调试接口。
    keyword_items: List[KnowledgeSearchItem]
    vector_items: List[KnowledgeVectorSearchItem]
    final_items: List[KnowledgeSearchItem]
    decision: str
    decision_label: str
    vector_has_evidence: Optional[bool] = None
    fallback_to_keyword: bool = False
    vector_error: Optional[str] = None
    question_type: str = QUESTION_TYPE_GENERAL
    question_type_label: str = QUESTION_TYPE_LABELS[QUESTION_TYPE_GENERAL]
    evidence_rule: str = ""
    evidence_reason: str = ""


@dataclass
class EvidenceCheckResult:
    # 证据检查结果不仅告诉我们“能不能答”，还解释“为什么这样判断”。
    has_evidence: bool
    question_type: str
    question_type_label: str
    evidence_rule: str
    evidence_reason: str
    guard_terms: List[str]
    strict_terms: List[str]
    matched_terms: List[str]
    missing_terms: List[str]


def retrieve_rag_items(
    question: str,
    top_k: int,
    scope_type: str = "global",
    scope_id: str = "",
) -> List[KnowledgeSearchItem]:
    # RAG 的第一步是“召回资料”。现在这里使用混合检索：
    # 关键词检索负责命中 Netty、API、文件名这类精确词；
    # 向量检索负责命中表达不同但语义相近的问题。
    ensure_knowledge_storage()
    result = run_hybrid_rag_search(
        question=question,
        top_k=top_k,
        scope_type=scope_type,
        scope_id=scope_id,
    )
    return result.final_items


def try_retrieve_rag_items_from_vector_search(
    question: str,
    top_k: int,
    scope_type: str = "global",
    scope_id: str = "",
) -> Optional[List[KnowledgeSearchItem]]:
    try:
        vector_items = search_chunks_from_chroma(
            query=question,
            top_k=top_k,
            scope_type=scope_type,
            scope_id=scope_id,
        )
    except Exception:
        # 这里故意不抛错：/rag/ask 是用户问答入口，向量检索暂时不可用时可以退回关键词检索。
        # 真正排查向量库问题时，应该直接调用 /knowledge/vector-search 看明确错误。
        return None

    if not vector_items:
        # 没有向量结果通常表示还没建索引，或向量库为空；此时可以回退关键词检索。
        return None

    if not vector_items_have_enough_evidence(question=question, items=vector_items):
        # 向量检索已经找到了“最相似”的片段，但证据仍不足。
        # 对普通泛词问题，不应该再退回关键词检索，否则容易误答。
        # 但如果问题里有 Netty、Chroma 这类明确英文技术词，关键词兜底反而更可靠。
        if should_fallback_to_keyword_after_vector_rejection(question):
            return None
        return []

    rag_items = [convert_vector_item_to_rag_item(item) for item in vector_items]
    return expand_rag_items_with_next_chunks(rag_items)


def retrieve_rag_items_from_keyword_search(
    question: str,
    top_k: int,
    scope_type: str = "global",
    scope_id: str = "",
) -> List[KnowledgeSearchItem]:
    rows = query_all_knowledge_chunks_for_search(scope_type=scope_type, scope_id=scope_id)
    ranked_items = rank_chunks_by_keyword(query=question, rows=rows)
    return ranked_items[:top_k]


def run_hybrid_rag_search(
    question: str,
    top_k: int,
    scope_type: str = "global",
    scope_id: str = "",
) -> RagHybridSearchResult:
    # 这是真正的“混合检索”主流程：
    # 1. 先查 SQLite 关键词结果；
    # 2. 再查 Chroma 向量结果；
    # 3. 如果向量证据足够，就把两路结果合并排序；
    # 4. 如果向量不可用或证据不足，则只在关键词证据足够时兜底。
    keyword_items = retrieve_rag_items_from_keyword_search(
        question=question,
        top_k=top_k,
        scope_type=scope_type,
        scope_id=scope_id,
    )
    vector_items: List[KnowledgeVectorSearchItem] = []
    vector_error = None

    try:
        vector_items = search_chunks_from_chroma(
            query=question,
            top_k=top_k,
            scope_type=scope_type,
            scope_id=scope_id,
        )
    except Exception as exc:
        vector_error = str(exc)

    keyword_evidence = evaluate_search_items_evidence(question, keyword_items)
    keyword_has_evidence = keyword_evidence.has_evidence
    if vector_error:
        final_items = keyword_items if keyword_has_evidence else []
        return RagHybridSearchResult(
            keyword_items=keyword_items,
            vector_items=[],
            final_items=final_items,
            decision="vector_error_keyword_fallback" if final_items else "vector_error_no_answer",
            decision_label=(
                "向量检索失败，已使用关键词检索兜底"
                if final_items
                else "向量检索失败，关键词也没有足够依据"
            ),
            fallback_to_keyword=bool(final_items),
            vector_error=vector_error,
            question_type=keyword_evidence.question_type,
            question_type_label=keyword_evidence.question_type_label,
            evidence_rule=keyword_evidence.evidence_rule,
            evidence_reason=keyword_evidence.evidence_reason,
        )

    if not vector_items:
        final_items = keyword_items if keyword_has_evidence else []
        return RagHybridSearchResult(
            keyword_items=keyword_items,
            vector_items=[],
            final_items=final_items,
            decision="no_vector_keyword_fallback" if final_items else "no_vector_no_answer",
            decision_label=(
                "向量检索没有结果，已使用关键词检索兜底"
                if final_items
                else "向量检索没有结果，关键词也没有足够依据"
            ),
            fallback_to_keyword=bool(final_items),
            question_type=keyword_evidence.question_type,
            question_type_label=keyword_evidence.question_type_label,
            evidence_rule=keyword_evidence.evidence_rule,
            evidence_reason=keyword_evidence.evidence_reason,
        )

    vector_evidence = evaluate_vector_items_evidence(question=question, items=vector_items)
    vector_has_evidence = vector_evidence.has_evidence
    if vector_has_evidence:
        vector_rag_items = expand_rag_items_with_next_chunks(
            [convert_vector_item_to_rag_item(item) for item in vector_items]
        )
        final_items = merge_keyword_and_vector_items(
            keyword_items=keyword_items,
            vector_items=vector_rag_items,
            top_k=top_k,
        )
        return RagHybridSearchResult(
            keyword_items=keyword_items,
            vector_items=vector_items,
            final_items=final_items,
            decision="hybrid",
            decision_label="关键词检索和向量检索均可用，已合并排序后采用最终片段",
            vector_has_evidence=True,
            question_type=vector_evidence.question_type,
            question_type_label=vector_evidence.question_type_label,
            evidence_rule=vector_evidence.evidence_rule,
            evidence_reason=vector_evidence.evidence_reason,
        )

    if keyword_has_evidence:
        return RagHybridSearchResult(
            keyword_items=keyword_items,
            vector_items=vector_items,
            final_items=keyword_items,
            decision="vector_rejected_keyword_fallback",
            decision_label="向量结果证据不足，但关键词结果有明确依据，最终采用关键词结果",
            vector_has_evidence=False,
            fallback_to_keyword=True,
            question_type=keyword_evidence.question_type,
            question_type_label=keyword_evidence.question_type_label,
            evidence_rule=keyword_evidence.evidence_rule,
            evidence_reason=keyword_evidence.evidence_reason,
        )

    return RagHybridSearchResult(
        keyword_items=keyword_items,
        vector_items=vector_items,
        final_items=[],
        decision="hybrid_rejected_no_answer",
        decision_label="关键词和向量结果都没有足够依据，不进入回答阶段",
        vector_has_evidence=False,
        question_type=vector_evidence.question_type,
        question_type_label=vector_evidence.question_type_label,
        evidence_rule=vector_evidence.evidence_rule,
        evidence_reason=vector_evidence.evidence_reason,
    )


def merge_keyword_and_vector_items(
    keyword_items: List[KnowledgeSearchItem],
    vector_items: List[KnowledgeSearchItem],
    top_k: int,
) -> List[KnowledgeSearchItem]:
    # 同一个 chunk 可能同时被关键词和向量命中。
    # 合并时按 chunk_id 去重，并把两路分数相加；这能让“双路都命中”的片段排得更靠前。
    merged_items: dict[str, KnowledgeSearchItem] = {}

    for item in vector_items:
        add_or_update_hybrid_item(
            merged_items=merged_items,
            item=item,
            score=normalize_vector_score(item.score),
        )

    for item in keyword_items:
        add_or_update_hybrid_item(
            merged_items=merged_items,
            item=item,
            score=item.score * HYBRID_KEYWORD_SCORE_WEIGHT,
        )

    ranked_items = sorted(
        merged_items.values(),
        key=lambda item: (-item.score, item.source, item.chunk_index, item.chunk_id),
    )
    return ranked_items[:top_k]


def add_or_update_hybrid_item(
    merged_items: dict[str, KnowledgeSearchItem],
    item: KnowledgeSearchItem,
    score: int,
) -> None:
    existing_item = merged_items.get(item.chunk_id)
    if existing_item is None:
        merged_items[item.chunk_id] = KnowledgeSearchItem(
            chunk_id=item.chunk_id,
            doc_id=item.doc_id,
            chunk_index=item.chunk_index,
            content=item.content,
            source=item.source,
            score=score,
            metadata=item.metadata,
        )
        return

    existing_item.score += score


def normalize_vector_score(raw_vector_score: int) -> int:
    # convert_vector_item_to_rag_item 会把 distance 转成一个较大的整数。
    # 这里再压缩到 0~1000 左右，避免向量分数天然压过关键词分数。
    return max(1, min(raw_vector_score // 10, HYBRID_VECTOR_SCORE_WEIGHT))


def search_items_have_enough_text_evidence(question: str, items: List[KnowledgeSearchItem]) -> bool:
    return evaluate_search_items_evidence(question=question, items=items).has_evidence


def evaluate_search_items_evidence(question: str, items: List[KnowledgeSearchItem]) -> EvidenceCheckResult:
    if not items:
        return build_evidence_check_result(
            question=question,
            combined_content="",
            has_evidence=False,
            evidence_reason="没有检索到候选片段",
        )

    combined_content = "\n".join(item.content for item in items).lower()
    return evaluate_text_evidence(question=question, combined_content=combined_content)


def evaluate_vector_items_evidence(question: str, items: List[KnowledgeVectorSearchItem]) -> EvidenceCheckResult:
    if not items:
        return build_evidence_check_result(
            question=question,
            combined_content="",
            has_evidence=False,
            evidence_reason="没有向量检索候选片段",
        )

    combined_content = "\n".join(item.content for item in items).lower()
    text_evidence = evaluate_text_evidence(question=question, combined_content=combined_content)
    if text_evidence.has_evidence:
        return text_evidence

    best_distance = min(item.distance for item in items)
    if (
        best_distance <= VECTOR_STRONG_MATCH_DISTANCE
        and text_evidence.question_type in {QUESTION_TYPE_SUMMARY, QUESTION_TYPE_GENERAL}
    ):
        return EvidenceCheckResult(
            has_evidence=True,
            question_type=text_evidence.question_type,
            question_type_label=text_evidence.question_type_label,
            evidence_rule=text_evidence.evidence_rule,
            evidence_reason=f"向量距离 {best_distance:.4f} 足够接近，普通/总结类问题允许语义证据通过",
            guard_terms=text_evidence.guard_terms,
            strict_terms=text_evidence.strict_terms,
            matched_terms=text_evidence.matched_terms,
            missing_terms=text_evidence.missing_terms,
        )

    return text_evidence


def evaluate_text_evidence(question: str, combined_content: str) -> EvidenceCheckResult:
    question_type = classify_question_type(question)
    guard_terms = extract_vector_guard_terms(question)
    strict_terms = extract_strict_vector_guard_terms(question)
    exact_terms = extract_exact_fact_terms(question)
    required_terms = (exact_terms or guard_terms) if question_type == QUESTION_TYPE_EXACT_FACT else guard_terms
    matched_terms = [term for term in required_terms if term.lower() in combined_content]
    missing_terms = [term for term in required_terms if term.lower() not in combined_content]

    if question_type == QUESTION_TYPE_EXACT_FACT:
        has_evidence = bool(required_terms) and not missing_terms
        return build_evidence_check_result(
            question=question,
            combined_content=combined_content,
            has_evidence=has_evidence,
            evidence_reason=(
                "精确事实问题要求关键字段全部出现在资料中"
                if has_evidence
                else f"精确事实问题缺少关键字段：{format_terms(missing_terms)}"
            ),
            guard_terms=guard_terms,
            strict_terms=strict_terms,
            matched_terms=matched_terms,
            missing_terms=missing_terms,
            question_type=question_type,
        )

    if question_type in {QUESTION_TYPE_CONCEPT, QUESTION_TYPE_SUMMARY}:
        has_evidence = bool(matched_terms) if guard_terms else bool(combined_content.strip())
        return build_evidence_check_result(
            question=question,
            combined_content=combined_content,
            has_evidence=has_evidence,
            evidence_reason=(
                f"{QUESTION_TYPE_LABELS[question_type]}问题已命中核心词：{format_terms(matched_terms)}"
                if has_evidence and matched_terms
                else f"{QUESTION_TYPE_LABELS[question_type]}问题缺少核心词：{format_terms(missing_terms)}"
                if guard_terms
                else f"{QUESTION_TYPE_LABELS[question_type]}问题没有抽取到核心词，已有候选片段"
            ),
            guard_terms=guard_terms,
            strict_terms=strict_terms,
            matched_terms=matched_terms,
            missing_terms=missing_terms,
            question_type=question_type,
        )

    if not guard_terms:
        return build_evidence_check_result(
            question=question,
            combined_content=combined_content,
            has_evidence=bool(combined_content.strip()),
            evidence_reason="普通问题没有抽取到核心词，已有候选片段",
            guard_terms=guard_terms,
            strict_terms=strict_terms,
            matched_terms=matched_terms,
            missing_terms=missing_terms,
            question_type=question_type,
        )

    required_count = max(
        VECTOR_GUARD_MIN_TERM_HIT_COUNT,
        int(len(guard_terms) * VECTOR_GUARD_MIN_TERM_HIT_RATE + 0.999),
    )
    required_count = min(required_count, len(guard_terms))
    has_evidence = len(matched_terms) >= required_count
    return build_evidence_check_result(
        question=question,
        combined_content=combined_content,
        has_evidence=has_evidence,
        evidence_reason=(
            f"普通问题命中 {len(matched_terms)}/{len(guard_terms)} 个核心词，达到阈值 {required_count}"
            if has_evidence
            else f"普通问题只命中 {len(matched_terms)}/{len(guard_terms)} 个核心词，未达到阈值 {required_count}"
        ),
        guard_terms=guard_terms,
        strict_terms=strict_terms,
        matched_terms=matched_terms,
        missing_terms=missing_terms,
        question_type=question_type,
    )


def build_evidence_check_result(
    question: str,
    combined_content: str,
    has_evidence: bool,
    evidence_reason: str,
    guard_terms: Optional[List[str]] = None,
    strict_terms: Optional[List[str]] = None,
    matched_terms: Optional[List[str]] = None,
    missing_terms: Optional[List[str]] = None,
    question_type: Optional[str] = None,
) -> EvidenceCheckResult:
    resolved_question_type = question_type or classify_question_type(question)
    return EvidenceCheckResult(
        has_evidence=has_evidence,
        question_type=resolved_question_type,
        question_type_label=QUESTION_TYPE_LABELS[resolved_question_type],
        evidence_rule=build_evidence_rule(resolved_question_type),
        evidence_reason=evidence_reason,
        guard_terms=guard_terms if guard_terms is not None else extract_vector_guard_terms(question),
        strict_terms=strict_terms if strict_terms is not None else extract_strict_vector_guard_terms(question),
        matched_terms=matched_terms or [],
        missing_terms=missing_terms or [],
    )


def build_rag_debug_report(
    question: str,
    top_k: int,
    scope_type: str = "global",
    scope_id: str = "",
) -> KnowledgeDebugSearchResponse:
    # 调试报告直接复用混合检索结果。
    # 这样问答接口和调试面板看到的是同一套决策逻辑，不会出现“面板命中但聊天不命中”。
    ensure_knowledge_storage()
    result = run_hybrid_rag_search(
        question=question,
        top_k=top_k,
        scope_type=scope_type,
        scope_id=scope_id,
    )

    return KnowledgeDebugSearchResponse(
        query=question,
        scope_type=scope_type,
        scope_id=scope_id,
        top_k=top_k,
        keyword_terms=split_search_terms(question),
        guard_terms=extract_vector_guard_terms(question),
        strict_terms=extract_strict_vector_guard_terms(question),
        question_type=result.question_type,
        question_type_label=result.question_type_label,
        evidence_rule=result.evidence_rule,
        evidence_reason=result.evidence_reason,
        keyword_items=result.keyword_items,
        vector_items=result.vector_items,
        final_items=result.final_items,
        decision=result.decision,
        decision_label=result.decision_label,
        has_answer=bool(result.final_items),
        vector_has_evidence=result.vector_has_evidence,
        fallback_to_keyword=result.fallback_to_keyword,
        vector_error=result.vector_error,
    )


def expand_rag_items_with_next_chunks(items: List[KnowledgeSearchItem]) -> List[KnowledgeSearchItem]:
    # 向量检索命中的 chunk 可能只包含答案的一半，例如 Markdown 表格被切到了下一段。
    # 学习版先补充“后一个 chunk”，让 RAG 上下文更完整，同时避免一次扩太多导致噪声变大。
    expanded_items = []
    seen_chunk_ids = set()

    for item in items:
        append_rag_item_if_new(expanded_items, seen_chunk_ids, item)
        for offset in range(1, RAG_NEXT_CHUNK_EXPAND_COUNT + 1):
            neighbor = get_knowledge_chunk_by_index(
                doc_id=item.doc_id,
                chunk_index=item.chunk_index + offset,
            )
            if neighbor is None:
                continue

            append_rag_item_if_new(
                expanded_items,
                seen_chunk_ids,
                KnowledgeSearchItem(
                    chunk_id=neighbor.chunk_id,
                    doc_id=item.doc_id,
                    chunk_index=neighbor.chunk_index,
                    content=neighbor.content,
                    source=neighbor.source,
                    # 相邻 chunk 是补充上下文，不是直接命中，所以分数略低于原始命中。
                    score=max(item.score - offset, 0),
                    metadata=neighbor.metadata,
                ),
            )

    return expanded_items


def append_rag_item_if_new(
    items: List[KnowledgeSearchItem],
    seen_chunk_ids: set,
    item: KnowledgeSearchItem,
) -> None:
    if item.chunk_id in seen_chunk_ids:
        return

    items.append(item)
    seen_chunk_ids.add(item.chunk_id)


def vector_items_have_enough_evidence(question: str, items: List[KnowledgeVectorSearchItem]) -> bool:
    return evaluate_vector_items_evidence(question=question, items=items).has_evidence


def classify_question_type(question: str) -> str:
    # 分类顺序很重要：精确事实优先级最高。
    # 例如“生产环境 IP 是什么”虽然包含“是什么”，但它本质上是精确事实，不是概念解释。
    normalized_question = question.lower()
    if extract_exact_fact_terms(question) or has_any_hint(normalized_question, EXACT_FACT_HINTS):
        return QUESTION_TYPE_EXACT_FACT

    if has_any_hint(normalized_question, SUMMARY_HINTS):
        return QUESTION_TYPE_SUMMARY

    if has_any_hint(normalized_question, CONCEPT_HINTS):
        return QUESTION_TYPE_CONCEPT

    return QUESTION_TYPE_GENERAL


def build_evidence_rule(question_type: str) -> str:
    rules = {
        QUESTION_TYPE_EXACT_FACT: "精确事实：必须命中问题中的关键字段，不能只靠语义相似",
        QUESTION_TYPE_CONCEPT: "概念解释：命中至少一个核心概念词即可进入回答阶段",
        QUESTION_TYPE_SUMMARY: "总结归纳：命中主题词即可综合多个片段，没有主题词时允许基于候选片段总结",
        QUESTION_TYPE_GENERAL: "普通问题：按核心词命中比例判断，避免泛词误召回",
    }
    return rules.get(question_type, rules[QUESTION_TYPE_GENERAL])


def has_any_hint(normalized_question: str, hints: List[str]) -> bool:
    return any(hint.lower() in normalized_question for hint in hints)


def extract_exact_fact_terms(question: str) -> List[str]:
    normalized_question = question.lower()
    terms = []
    for term in EXACT_FACT_TERMS:
        if term.lower() in normalized_question and term not in terms:
            terms.append(term)

    for term in extract_strict_vector_guard_terms(question):
        if term not in terms:
            terms.append(term)

    return terms


def format_terms(terms: List[str]) -> str:
    return "、".join(terms) if terms else "无"


def extract_strict_vector_guard_terms(question: str) -> List[str]:
    # 精确字段类术语比普通术语更严格，因为缺少这些词时答案很容易变成“看似相关但无依据”。
    normalized_question = question.lower()
    return [term for term in VECTOR_STRICT_GUARD_TERMS if term.lower() in normalized_question]


def extract_vector_guard_terms(question: str) -> List[str]:
    # 证据门禁只抽取“比较有信息量”的词，例如 Chroma、Embedding、IP、薪资。
    # 像“什么、哪些、项目”这类泛词不参与判断，否则会把无依据问题误判成可回答。
    normalized_question = question.lower()
    terms = []
    for term in VECTOR_GUARD_TERMS:
        if term.lower() in normalized_question:
            terms.append(term)

    for term in extract_ascii_search_terms(question):
        if len(term) >= KEYWORD_FALLBACK_MIN_ASCII_TERM_LENGTH and term not in terms:
            terms.append(term)

    return terms


def convert_vector_item_to_rag_item(item: KnowledgeVectorSearchItem) -> KnowledgeSearchItem:
    # Chroma 的 distance 越小越相似；现有 sources 字段叫 score，所以这里把 distance 转成一个“越大越相关”的整数分数。
    # 这个分数主要用于展示和排序理解，不等同于百分制准确率。
    score = int(10000 / (1 + max(item.distance, 0.0)))
    return KnowledgeSearchItem(
        chunk_id=item.chunk_id,
        doc_id=item.doc_id,
        chunk_index=item.chunk_index,
        content=item.content,
        source=item.source,
        score=score,
        metadata=item.metadata,
    )


def rank_chunks_by_keyword(query: str, rows: List[dict]) -> List[KnowledgeSearchItem]:
    # 这是学习版关键词打分：帮助你理解“召回相关片段并排序”的基本思想。
    terms = split_search_terms(query)
    matched_items = []
    for row in rows:
        content = row["content"]
        score = calculate_keyword_score(query=query, terms=terms, content=content)
        if score <= 0:
            continue

        matched_items.append(
            KnowledgeSearchItem(
                chunk_id=row["chunk_id"],
                doc_id=row["doc_id"],
                chunk_index=row["chunk_index"],
                content=content,
                source=row["source"],
                score=score,
                metadata=row.get("metadata", {}),
            )
        )

    # score 越高越相关；score 相同时用 chunk_id 保持排序稳定，方便测试和调试。
    return sorted(matched_items, key=lambda item: (-item.score, item.chunk_id))


def split_search_terms(query: str) -> List[str]:
    # 关键词兜底要能处理“知识库中netty是什么？”这类中英文混合问题。
    # 如果只把整句当成一个词，就匹配不到文档里的 Netty。
    normalized_query = query.strip().lower()
    terms = [term.strip().lower() for term in query.split() if term.strip()]
    english_terms = extract_ascii_search_terms(query)

    merged_terms = []
    for term in [normalized_query, *terms, *english_terms]:
        normalized_term = term.strip().lower()
        if normalized_term and normalized_term not in merged_terms:
            merged_terms.append(normalized_term)

    return merged_terms or [normalized_query]


def extract_ascii_search_terms(query: str) -> List[str]:
    return [term.lower() for term in re.findall(r"[a-zA-Z][a-zA-Z0-9_.+-]*", query)]


def should_fallback_to_keyword_after_vector_rejection(question: str) -> bool:
    # 精确字段类问题仍然保持严格，例如“生产环境 IP 是什么”。
    # 如果向量证据不足，不靠简单关键词强行回答。
    if extract_strict_vector_guard_terms(question):
        return False

    return any(
        len(term) >= KEYWORD_FALLBACK_MIN_ASCII_TERM_LENGTH
        for term in extract_ascii_search_terms(question)
    )


def calculate_keyword_score(query: str, terms: List[str], content: str) -> int:
    # 这里统一转小写，英文搜索时不区分大小写；中文不受影响。
    normalized_query = query.lower()
    normalized_content = content.lower()

    score = 0
    if normalized_query in normalized_content:
        score += 2

    for term in terms:
        if term in normalized_content:
            score += 1

    return score


def build_learning_rag_answer(items: List[KnowledgeSearchItem]) -> str:
    # 学习版回答直接拼接检索到的 chunk，让你先看清楚答案依据来自哪里。
    lines = ["根据知识库资料，可能相关的信息如下："]
    for index, item in enumerate(items, start=1):
        lines.append(f"{index}. {item.content}")

    lines.append("以上内容来自知识库检索结果，后续接入大模型后会改成更自然的回答。")
    return "\n".join(lines)


def build_rag_sources(items: List[KnowledgeSearchItem]) -> List[RagSourceItem]:
    # sources 是 RAG 可解释性的关键：回答不是凭空生成，而是能追溯到具体 chunk。
    return [
        RagSourceItem(
            chunk_id=item.chunk_id,
            doc_id=item.doc_id,
            source=item.source,
            chunk_index=item.chunk_index,
            score=item.score,
            source_type=get_source_type(item),
            source_label=build_source_label(item),
            page_number=get_page_number(item),
            section_title=get_section_title(item),
        )
        for item in items
    ]


def get_source_type(item: KnowledgeSearchItem) -> str:
    metadata_source_type = item.metadata.get("source_type")
    if metadata_source_type:
        return str(metadata_source_type)

    return infer_source_type(item.source)


def get_page_number(item: KnowledgeSearchItem) -> Optional[int]:
    metadata_page_number = item.metadata.get("page_number")
    if metadata_page_number is not None:
        try:
            return int(metadata_page_number)
        except (TypeError, ValueError):
            pass

    return extract_pdf_page_number(item.content)


def get_section_title(item: KnowledgeSearchItem) -> Optional[str]:
    metadata_section_title = item.metadata.get("section_title")
    if metadata_section_title:
        return str(metadata_section_title)

    return extract_section_title(item.content)


def infer_source_type(source: str) -> str:
    suffix = Path(source).suffix.lower()
    if suffix == ".md":
        return "markdown"
    if suffix == ".pdf":
        return "pdf"
    if suffix == ".csv":
        return "csv"
    if suffix == ".txt":
        return "text"
    return "unknown"


def build_source_label(item: KnowledgeSearchItem) -> str:
    # source_label 是前端最容易直接展示的来源文本，尽量比单纯文件名更具体。
    page_number = get_page_number(item)
    if page_number is not None:
        return f"{item.source} 第 {page_number} 页"

    section_title = get_section_title(item)
    if section_title:
        return f"{item.source} / {section_title}"

    source_type = get_source_type(item)
    if source_type == "csv":
        return f"{item.source} 表格 chunk {item.chunk_index}"

    return f"{item.source} chunk {item.chunk_index}"


def extract_pdf_page_number(content: str) -> Optional[int]:
    # PDF 学习版解析会把“第 N 页”写进 chunk 文本，这里先从文本中提取页码。
    match = re.search(r"第\s*(\d+)\s*页", content)
    if match is None:
        return None

    return int(match.group(1))


def extract_section_title(content: str) -> Optional[str]:
    # Markdown 标题行通常以 # 开头，例如 ## 安装说明。
    for line in content.splitlines():
        stripped_line = line.strip()
        if not stripped_line.startswith("#"):
            continue

        title = stripped_line.lstrip("#").strip()
        if title:
            return title

    return None


def build_rag_prompt(question: str, items: List[KnowledgeSearchItem]) -> str:
    # Prompt 里只放模型回答需要的信息；真实引用来源仍由后端 sources 字段返回。
    context = format_rag_context(items)
    return (
        "你是 X-RAG Agent 的知识库问答助手。请严格基于给定资料回答用户问题。\n"
        "回答规则：\n"
        "1. 只能使用“知识库资料”中的信息回答。\n"
        "2. 如果资料不足，请明确说明“知识库中未找到足够依据”，不要编造。\n"
        "3. 用简洁中文回答，优先给出直接结论。\n"
        "4. 不要编造文件名、页码、chunk_id；引用来源由系统后端单独返回。\n\n"
        f"用户问题：{question}\n\n"
        f"知识库资料：\n{context}\n\n"
        "请给出回答："
    )


def format_rag_context(items: List[KnowledgeSearchItem]) -> str:
    rows = []
    for index, item in enumerate(items, start=1):
        rows.append(
            f"[资料{index}] 来源文件：{item.source}；"
            f"chunk_index：{item.chunk_index}；"
            f"匹配分数：{item.score}\n"
            f"{item.content}"
        )

    return "\n\n".join(rows)


def call_llm_with_prompt(prompt: str) -> str:
    # 大模型依赖比较重，所以放在函数内部导入，避免影响上传、解析、检索等基础接口。
    from model.factory import chat_model

    response = chat_model.invoke(prompt)
    return extract_llm_text(response)


@lru_cache(maxsize=1)
def get_rag_stream_agent():
    # 流式 RAG 当前复用已有 ReactAgent 的流式输出能力。
    # 单独放在 rag_service 里，可以避免 service 反向导入 api.py 造成循环依赖。
    from agent.react_agent import ReactAgent

    return ReactAgent()


def stream_llm_with_prompt(prompt: str) -> Iterable[str]:
    # 第一版流式 RAG 复用已有 ReactAgent 的 execute_stream，和 /chat/stream 保持相同输出习惯。
    for delta in get_rag_stream_agent().execute_stream(prompt):
        if delta:
            yield str(delta)


def extract_llm_text(response) -> str:
    # LangChain ChatModel 通常返回带 content 的消息对象；这里做兼容，方便后续换模型。
    content = getattr(response, "content", response)
    if isinstance(content, list):
        content = "".join(str(item) for item in content)

    text = str(content).strip()
    if not text:
        raise RuntimeError("大模型返回内容为空")

    return text
