"""
X-RAG Agent 第一版 RAG 评测脚本。

运行前提：
1. 先启动 FastAPI 服务，例如：uvicorn api:app --reload
2. 知识库里已经上传并解析了相关文档
3. 再运行本脚本批量调用 /rag/ask 接口
"""

import argparse
import json
import re
import time
from datetime import datetime
from pathlib import Path
from typing import Optional
from urllib import error, request


CURRENT_DIR = Path(__file__).resolve().parent
DEFAULT_CASES_FILE = CURRENT_DIR / "rag_cases.json"
DEFAULT_REPORT_DIR = CURRENT_DIR / "reports"
SUMMARY_METRICS = [
    ("case_pass_rate", "case 通过率"),
    ("answerability_accuracy", "可回答判断准确率"),
    ("keyword_hit_rate", "关键词命中率"),
    ("source_hit_rate", "来源命中率"),
    ("no_answer_accuracy", "无依据拒答准确率"),
    ("avg_latency_ms", "平均耗时"),
]
METRIC_DIRECTIONS = {
    "case_pass_rate": "越高越好",
    "answerability_accuracy": "越高越好",
    "keyword_hit_rate": "越高越好",
    "source_hit_rate": "越高越好",
    "no_answer_accuracy": "越高越好",
    "avg_latency_ms": "越低越好",
}


def load_eval_cases(cases_file: Path) -> list[dict]:
    """读取评测集，并做最基础的格式检查。"""
    with cases_file.open("r", encoding="utf-8") as file:
        data = json.load(file)

    cases = data.get("cases", [])
    if not isinstance(cases, list) or not cases:
        raise ValueError("评测集里必须包含非空的 cases 数组")

    for index, case in enumerate(cases, start=1):
        # 这里提前检查必填字段，是为了让错误尽早暴露，而不是等调用接口时才失败。
        for field in ["case_id", "question", "should_answer", "expected_keywords", "expected_sources"]:
            if field not in case:
                raise ValueError(f"第 {index} 条 case 缺少字段：{field}")

    return cases


def call_rag_api(base_url: str, question: str, top_k: int, timeout: int) -> tuple[dict, float]:
    """调用 /rag/ask 接口，并返回接口结果和耗时。"""
    url = f"{base_url.rstrip('/')}/rag/ask"
    payload = json.dumps({"question": question, "top_k": top_k}).encode("utf-8")
    http_request = request.Request(
        url=url,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )

    start_time = time.perf_counter()
    try:
        with request.urlopen(http_request, timeout=timeout) as response:
            response_body = response.read().decode("utf-8")
    except error.HTTPError as exc:
        # HTTPError 表示服务收到了请求，但返回了 4xx/5xx。
        error_body = exc.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"接口返回 HTTP {exc.code}：{error_body}") from exc
    except error.URLError as exc:
        # URLError 通常表示服务没有启动、地址写错，或者网络不可达。
        raise RuntimeError(f"无法连接 RAG 服务：{exc.reason}") from exc

    latency_ms = (time.perf_counter() - start_time) * 1000
    return json.loads(response_body), latency_ms


def collect_source_names(sources: list[dict]) -> list[str]:
    """从接口返回的 sources 里提取文件名，方便后面判断来源是否命中。"""
    names = []
    for source in sources:
        source_name = str(source.get("source", ""))
        if source_name:
            names.append(source_name)
    return names


def match_keywords(answer: str, expected_keywords: list[str]) -> list[str]:
    """检查回答文本里命中了哪些关键词。"""
    answer_lower = answer.lower()
    return [keyword for keyword in expected_keywords if keyword.lower() in answer_lower]


def match_sources(actual_sources: list[str], expected_sources: list[str]) -> list[str]:
    """检查检索来源里命中了哪些预期文档。"""
    actual_text = "\n".join(actual_sources).lower()
    return [source for source in expected_sources if source.lower() in actual_text]


def judge_case_pass(
    should_answer: bool,
    answerability_hit: bool,
    keyword_hit: bool,
    source_hit: bool,
    matched_keywords: list[str],
    expected_keywords: list[str],
) -> bool:
    """判断单条 case 是否整体通过。"""
    if should_answer:
        # 可回答题必须同时满足：系统确实回答、关键词够、来源对。
        return answerability_hit and keyword_hit and source_hit

    # 无依据题的重点是“拒答干净”：系统不回答、没有引用来源，并且回答里出现拒答语义。
    no_answer_text_hit = bool(matched_keywords) if expected_keywords else True
    return answerability_hit and source_hit and no_answer_text_hit


def evaluate_one_case(case: dict, api_result: dict, latency_ms: float) -> dict:
    """评估单条 case，输出后续统计需要的结构化结果。"""
    answer = str(api_result.get("answer", ""))
    has_answer = bool(api_result.get("has_answer", False))
    sources = collect_source_names(api_result.get("sources", []))

    expected_keywords = case["expected_keywords"]
    expected_sources = case["expected_sources"]
    matched_keywords = match_keywords(answer, expected_keywords)
    matched_sources = match_sources(sources, expected_sources)

    # 关键词不要求 100% 全中，因为学习版回答可能表达比较粗糙；先要求至少命中一半。
    min_keyword_count = max(1, (len(expected_keywords) + 1) // 2)
    keyword_hit = len(matched_keywords) >= min_keyword_count

    if expected_sources:
        # expected_sources 表示“可接受来源”，命中其中一个就算来源正确。
        source_hit = bool(matched_sources)
    else:
        # 无依据问题不应该返回来源；如果 sources 为空，说明拒答更干净。
        source_hit = not sources

    answerability_hit = has_answer == bool(case["should_answer"])
    case_pass = judge_case_pass(
        should_answer=bool(case["should_answer"]),
        answerability_hit=answerability_hit,
        keyword_hit=keyword_hit,
        source_hit=source_hit,
        matched_keywords=matched_keywords,
        expected_keywords=expected_keywords,
    )

    return {
        "case_id": case["case_id"],
        "category": case.get("category", "uncategorized"),
        "question": case["question"],
        "should_answer": case["should_answer"],
        "has_answer": has_answer,
        "answerability_hit": answerability_hit,
        "case_pass": case_pass,
        "keyword_hit": keyword_hit,
        "source_hit": source_hit,
        "matched_keywords": matched_keywords,
        "matched_sources": matched_sources,
        "actual_sources": sources,
        "latency_ms": round(latency_ms, 2),
        "answer_preview": answer[:120].replace("\n", " "),
    }


def summarize_results(results: list[dict]) -> dict:
    """把每条 case 的结果汇总成整体指标。"""
    total = len(results)
    no_answer_results = [result for result in results if not result["should_answer"]]
    answerable_results = [result for result in results if result["should_answer"]]

    def rate(hit_count: int, count: int) -> float:
        # 避免 count 为 0 时出现除零错误。
        return round(hit_count / count, 4) if count else 0.0

    return {
        "total_cases": total,
        "case_pass_rate": rate(sum(result["case_pass"] for result in results), total),
        "answerability_accuracy": rate(sum(result["answerability_hit"] for result in results), total),
        "keyword_hit_rate": rate(sum(result["keyword_hit"] for result in results), total),
        "source_hit_rate": rate(sum(result["source_hit"] for result in answerable_results), len(answerable_results)),
        "no_answer_accuracy": rate(
            sum((not result["has_answer"]) for result in no_answer_results),
            len(no_answer_results),
        ),
        "avg_latency_ms": round(sum(result["latency_ms"] for result in results) / total, 2),
    }


def find_latest_report(report_dir: Path) -> Optional[Path]:
    """找到上一份评测报告，用来和本次结果做对比。"""
    if not report_dir.exists():
        return None

    reports = sorted(
        report_dir.glob("rag_eval_report_*.md"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    return reports[0] if reports else None


def parse_report_summary(report_file: Path) -> dict:
    """从 Markdown 报告里解析核心指标。"""
    text = report_file.read_text(encoding="utf-8")
    summary = {"report_file": report_file}

    total_match = re.search(r"- 总 case 数：([0-9]+)", text)
    if total_match:
        summary["total_cases"] = int(total_match.group(1))

    for key, label in SUMMARY_METRICS:
        # 报告里的平均耗时后面有 ms，其它指标没有单位；这里统一只抓数字部分。
        match = re.search(rf"- {re.escape(label)}：([0-9.]+)", text)
        if match:
            summary[key] = float(match.group(1))

    return summary


def build_summary_comparison(previous_summary: Optional[dict], current_summary: dict) -> list[dict]:
    """计算本次评测相对上一份报告的变化量。"""
    if not previous_summary:
        return []

    comparison = []
    for key, label in SUMMARY_METRICS:
        if key not in previous_summary or key not in current_summary:
            continue

        previous_value = previous_summary[key]
        current_value = current_summary[key]
        delta = round(current_value - previous_value, 4)
        comparison.append(
            {
                "key": key,
                "label": label,
                "previous": previous_value,
                "current": current_value,
                "delta": delta,
            }
        )

    return comparison


def format_metric_value(key: str, value: float) -> str:
    """把指标格式化成适合报告阅读的文本。"""
    if key == "avg_latency_ms":
        return f"{value:.2f} ms"
    return f"{value:.4f}".rstrip("0").rstrip(".")


def format_delta_value(key: str, delta: float) -> str:
    """格式化变化量，让提升和下降更容易被看出来。"""
    sign = "+" if delta > 0 else ""
    if key == "avg_latency_ms":
        return f"{sign}{delta:.2f} ms"
    return f"{sign}{delta:.4f}".rstrip("0").rstrip(".")


def metric_direction(key: str) -> str:
    """说明指标方向，避免把耗时增加误读成提升。"""
    return METRIC_DIRECTIONS.get(key, "-")


def write_markdown_report(
    report_dir: Path,
    summary: dict,
    results: list[dict],
    previous_summary: Optional[dict],
    comparison: list[dict],
) -> Path:
    """把评测结果写成 Markdown，方便放进 README 或简历项目说明。"""
    report_dir.mkdir(parents=True, exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    report_file = report_dir / f"rag_eval_report_{timestamp}.md"

    lines = [
        "# X-RAG Agent RAG 评测报告",
        "",
        f"- 评测时间：{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"- 总 case 数：{summary['total_cases']}",
        f"- case 通过率：{summary['case_pass_rate']}",
        f"- 可回答判断准确率：{summary['answerability_accuracy']}",
        f"- 关键词命中率：{summary['keyword_hit_rate']}",
        f"- 来源命中率：{summary['source_hit_rate']}",
        f"- 无依据拒答准确率：{summary['no_answer_accuracy']}",
        f"- 平均耗时：{summary['avg_latency_ms']} ms",
        "",
    ]

    if comparison:
        previous_report = previous_summary.get("report_file") if previous_summary else None
        previous_report_name = previous_report.name if isinstance(previous_report, Path) else "未知报告"
        lines.extend(
            [
                "## 与上一份报告对比",
                "",
                f"- 上一份报告：{previous_report_name}",
                "",
                "| 指标 | 方向 | 上次 | 本次 | 变化 |",
                "| --- | --- | ---: | ---: | ---: |",
            ]
        )
        for item in comparison:
            lines.append(
                "| {label} | {direction} | {previous} | {current} | {delta} |".format(
                    label=item["label"],
                    direction=metric_direction(item["key"]),
                    previous=format_metric_value(item["key"], item["previous"]),
                    current=format_metric_value(item["key"], item["current"]),
                    delta=format_delta_value(item["key"], item["delta"]),
                )
            )
        lines.append("")

    lines.extend(
        [
            "## 明细",
            "",
            "| case_id | 整体通过 | 是否应答 | 实际应答 | 关键词命中 | 来源命中 | 耗时(ms) | 命中关键词 | 命中来源 |",
            "| --- | --- | --- | --- | --- | --- | ---: | --- | --- |",
        ]
    )

    for result in results:
        lines.append(
            "| {case_id} | {case_pass} | {should_answer} | {has_answer} | {keyword_hit} | {source_hit} | "
            "{latency_ms} | {matched_keywords} | {matched_sources} |".format(
                case_id=result["case_id"],
                case_pass=result["case_pass"],
                should_answer=result["should_answer"],
                has_answer=result["has_answer"],
                keyword_hit=result["keyword_hit"],
                source_hit=result["source_hit"],
                latency_ms=result["latency_ms"],
                matched_keywords=", ".join(result["matched_keywords"]) or "-",
                matched_sources=", ".join(result["matched_sources"]) or "-",
            )
        )

    report_file.write_text("\n".join(lines), encoding="utf-8")
    return report_file


def run_eval(args: argparse.Namespace) -> None:
    """评测入口：读取 case、调用接口、统计指标、写入报告。"""
    cases = load_eval_cases(args.cases_file)

    if args.dry_run:
        print(f"评测集格式正常，共 {len(cases)} 条 case。")
        return

    results = []
    for case in cases:
        api_result, latency_ms = call_rag_api(
            base_url=args.base_url,
            question=case["question"],
            top_k=args.top_k,
            timeout=args.timeout,
        )
        result = evaluate_one_case(case, api_result, latency_ms)
        results.append(result)
        print(
            f"{result['case_id']} 完成："
            f"整体通过={result['case_pass']}，"
            f"可回答判断={result['answerability_hit']}，"
            f"关键词={result['keyword_hit']}，"
            f"来源={result['source_hit']}，"
            f"耗时={result['latency_ms']}ms"
        )

    summary = summarize_results(results)
    latest_report = find_latest_report(args.report_dir)
    previous_summary = parse_report_summary(latest_report) if latest_report else None
    comparison = build_summary_comparison(previous_summary, summary)
    report_file = write_markdown_report(
        report_dir=args.report_dir,
        summary=summary,
        results=results,
        previous_summary=previous_summary,
        comparison=comparison,
    )

    print("\n评测完成：")
    print(json.dumps(summary, ensure_ascii=False, indent=2))
    if comparison:
        print("\n与上一份报告对比：")
        for item in comparison:
            print(
                f"- {item['label']}："
                f"{metric_direction(item['key'])}，"
                f"{format_metric_value(item['key'], item['previous'])} -> "
                f"{format_metric_value(item['key'], item['current'])} "
                f"({format_delta_value(item['key'], item['delta'])})"
            )
    print(f"报告已生成：{report_file}")


def parse_args() -> argparse.Namespace:
    """解析命令行参数，让脚本可以灵活指定服务地址和评测文件。"""
    parser = argparse.ArgumentParser(description="运行 X-RAG Agent RAG 评测")
    parser.add_argument("--base-url", default="http://127.0.0.1:8000", help="FastAPI 服务地址")
    parser.add_argument("--cases-file", type=Path, default=DEFAULT_CASES_FILE, help="评测集 JSON 文件路径")
    parser.add_argument("--report-dir", type=Path, default=DEFAULT_REPORT_DIR, help="评测报告输出目录")
    parser.add_argument("--top-k", type=int, default=3, help="每个问题最多使用几个检索结果")
    parser.add_argument("--timeout", type=int, default=30, help="单次接口请求超时时间，单位秒")
    parser.add_argument("--dry-run", action="store_true", help="只检查评测集格式，不调用 RAG 接口")
    return parser.parse_args()


if __name__ == "__main__":
    run_eval(parse_args())
