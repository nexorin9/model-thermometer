#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Analyze script for Model Thermometer
分析 benchmark 数据并生成报告

用法:
    python scripts/analyze.py
    python scripts/analyze.py --data-dir data/benchmark --output reports/
"""

import os
import sys
import json
import argparse
from pathlib import Path
from datetime import datetime
from typing import Dict, Any, List, Optional
import csv

# 添加 src 目录到 Python 路径
script_dir = Path(__file__).parent.resolve()
src_path = script_dir.parent / "src"
sys.path.insert(0, str(src_path))

from model_thermometer.core.statistics import (
    RepeatabilityCalculator,
    PerplexityCalculator,
    TopicDiversityCalculator,
)


def load_benchmark_data(data_dir: Path) -> List[Dict[str, Any]]:
    """
    从 data_dir 目录加载所有 benchmark JSON 文件

    Args:
        data_dir: benchmark 数据目录路径

    Returns:
        包含所有加载数据的列表
    """
    if not data_dir.exists():
        raise ValueError(f"Data directory does not exist: {data_dir}")

    json_files = list(data_dir.glob("benchmark_*.json"))
    if not json_files:
        print(f"No benchmark JSON files found in {data_dir}")
        return []

    all_data = []
    for json_file in json_files:
        try:
            with open(json_file, "r", encoding="utf-8") as f:
                data = json.load(f)
                data["_source_file"] = str(json_file)
                all_data.append(data)
        except json.JSONDecodeError as e:
            print(f"Warning: Failed to parse {json_file}: {e}")
        except Exception as e:
            print(f"Warning: Failed to load {json_file}: {e}")

    return all_data


def extract_statistics(data: Dict[str, Any]) -> Dict[str, Any]:
    """
    从 benchmark 数据中提取统计指标

    Args:
        data: 单个 benchmark 结果

    Returns:
        提取的统计指标字典
    """
    results = data.get("results", {})

    # 收集所有温度的结果
    temp_data = {}

    for temp_str, temp_result in results.items():
        if temp_str == "metadata" or not temp_result.get("results"):
            continue

        temperature = float(temp_str)
        results_list = temp_result["results"]

        # 统计每个 prompt 的指标
        repeatability_scores = []
        perplexity_scores = []
        topic_diversity_scores = []

        for result in results_list:
            # 提取重复性
            if result.get("repeatability"):
                rep = result["repeatability"]
                if "mean_similarity" in rep:
                    repeatability_scores.append(rep["mean_similarity"])

            # 提取困惑度
            if result.get("perplexity"):
                ppl = result["perplexity"]
                if "perplexity" in ppl:
                    perplexity_scores.append(ppl["perplexity"])

            # 提取主题分散度
            if result.get("topic_diversity"):
                td = result["topic_diversity"]
                if "diversity_score" in td:
                    topic_diversity_scores.append(td["diversity_score"])

        temp_data[temperature] = {
            "repeatability_mean": (
                sum(repeatability_scores) / len(repeatability_scores)
                if repeatability_scores else None
            ),
            "repeatability_std": (
                (max(repeatability_scores) - min(repeatability_scores)) / 2
                if len(repeatability_scores) > 1 else 0
            ),
            "perplexity_mean": (
                sum(perplexity_scores) / len(perplexity_scores)
                if perplexity_scores else None
            ),
            "perplexity_std": (
                (max(perplexity_scores) - min(perplexity_scores)) / 2
                if len(perplexity_scores) > 1 else 0
            ),
            "topic_diversity_mean": (
                sum(topic_diversity_scores) / len(topic_diversity_scores)
                if topic_diversity_scores else None
            ),
            "topic_diversity_std": (
                (max(topic_diversity_scores) - min(topic_diversity_scores)) / 2
                if len(topic_diversity_scores) > 1 else 0
            ),
            "num_prompts": len(results_list),
        }

    return temp_data


def analyze_trends(temp_data: Dict[float, Dict]) -> Dict[str, Any]:
    """
    分析温度与统计指标之间的趋势

    Args:
        temp_data: 按温度组织的数据

    Returns:
        趋势分析结果
    """
    trends = {
        "temperature": [],
        "repeatability": [],
        "perplexity": [],
        "topic_diversity": [],
    }

    for temp in sorted(temp_data.keys()):
        data = temp_data[temp]
        trends["temperature"].append(temp)

        if data.get("repeatability_mean") is not None:
            trends["repeatability"].append(data["repeatability_mean"])
        else:
            trends["repeatability"].append(None)

        if data.get("perplexity_mean") is not None:
            trends["perplexity"].append(data["perplexity_mean"])
        else:
            trends["perplexity"].append(None)

        if data.get("topic_diversity_mean") is not None:
            trends["topic_diversity"].append(data["topic_diversity_mean"])
        else:
            trends["topic_diversity"].append(None)

    # 计算相关性
    import math

    # 重复性 vs 温度
    temp_RE = []
    rep_RE = []
    for t, r in zip(trends["temperature"], trends["repeatability"]):
        if r is not None:
            temp_RE.append(t)
            rep_RE.append(r)

    rep_corr = None
    if len(temp_RE) >= 2:
        # 简单皮尔逊相关系数
        n = len(temp_RE)
        mean_temp = sum(temp_RE) / n
        mean_rep = sum(rep_RE) / n

        numerator = sum((t - mean_temp) * (r - mean_rep) for t, r in zip(temp_RE, rep_RE))
        denom_temp = math.sqrt(sum((t - mean_temp) ** 2 for t in temp_RE))
        denom_rep = math.sqrt(sum((r - mean_rep) ** 2 for r in rep_RE))

        if denom_temp * denom_rep > 0:
            rep_corr = numerator / (denom_temp * denom_rep)

    # 困惑度 vs 温度
    temp_PP = []
    ppl_PP = []
    for t, p in zip(trends["temperature"], trends["perplexity"]):
        if p is not None:
            temp_PP.append(t)
            ppl_PP.append(p)

    ppl_corr = None
    if len(temp_PP) >= 2:
        n = len(temp_PP)
        mean_temp = sum(temp_PP) / n
        mean_ppl = sum(ppl_PP) / n

        numerator = sum((t - mean_temp) * (p - mean_ppl) for t, p in zip(temp_PP, ppl_PP))
        denom_temp = math.sqrt(sum((t - mean_temp) ** 2 for t in temp_PP))
        denom_ppl = math.sqrt(sum((p - mean_ppl) ** 2 for p in ppl_PP))

        if denom_temp * denom_ppl > 0:
            ppl_corr = numerator / (denom_temp * denom_ppl)

    # 分散度 vs 温度
    temp_TD = []
    div_TD = []
    for t, d in zip(trends["temperature"], trends["topic_diversity"]):
        if d is not None:
            temp_TD.append(t)
            div_TD.append(d)

    div_corr = None
    if len(temp_TD) >= 2:
        n = len(temp_TD)
        mean_temp = sum(temp_TD) / n
        mean_div = sum(div_TD) / n

        numerator = sum((t - mean_temp) * (d - mean_div) for t, d in zip(temp_TD, div_TD))
        denom_temp = math.sqrt(sum((t - mean_temp) ** 2 for t in temp_TD))
        denom_div = math.sqrt(sum((d - mean_div) ** 2 for d in div_TD))

        if denom_temp * denom_div > 0:
            div_corr = numerator / (denom_temp * denom_div)

    trends["correlations"] = {
        "repeatability_vs_temp": rep_corr,
        "perplexity_vs_temp": ppl_corr,
        "topic_diversity_vs_temp": div_corr,
    }

    return trends


def generate_markdown_report(
    all_data: List[Dict[str, Any]],
    output_path: Path,
    provider: Optional[str] = None,
    model: Optional[str] = None,
) -> str:
    """
    生成 Markdown 格式的分析报告

    Args:
        all_data: 所有加载的 benchmark 数据
        output_path: 输出文件路径
        provider: API 提供商（可选）
        model: 模型名称（可选）

    Returns:
        生成的文件路径
    """
    # 汇总所有数据
    combined_results = {}

    for data in all_data:
        metadata = data.get("metadata", {})
        source_provider = metadata.get("provider", provider or "unknown")
        source_model = metadata.get("model", model or "unknown")
        source_file = data.get("_source_file", "unknown")

        # 合并结果
        results = data.get("results", {})
        for temp_str, temp_result in results.items():
            if temp_str == "metadata":
                continue

            temperature = float(temp_str)
            if temperature not in combined_results:
                combined_results[temperature] = {
                    "prompts": [],
                    "repeatability": [],
                    "perplexity": [],
                    "topic_diversity": [],
                    "sources": set(),
                }

            for result in temp_result.get("results", []):
                prompt = result.get("prompt", "")
                combined_results[temperature]["prompts"].append(prompt)

                if result.get("repeatability"):
                    combined_results[temperature]["repeatability"].append(
                        result["repeatability"]
                    )

                if result.get("perplexity"):
                    combined_results[temperature]["perplexity"].append(
                        result["perplexity"]
                    )

                if result.get("topic_diversity"):
                    combined_results[temperature]["topic_diversity"].append(
                        result["topic_diversity"]
                    )

                combined_results[temperature]["sources"].add(source_file)

    # 生成报告
    report = []
    report.append("# Model Thermometer - Benchmark Analysis Report")
    report.append("")
    report.append(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")

    # 描述
    report.append("## Overview")
    report.append("")
    report.append(f"Total benchmark files analyzed: {len(all_data)}")
    report.append(f"Unique temperatures tested: {len(combined_results)}")
    report.append(f"Temperature range: {min(combined_results.keys()):.1f} - {max(combined_results.keys()):.1f}")
    report.append("")

    # 提取统计
    temp_data = extract_statistics_from_combined(combined_results)
    trends = analyze_trends_from_combined(temp_data)

    # 温度趋势表
    report.append("## Temperature Trends")
    report.append("")
    report.append("### Metrics Summary")
    report.append("")
    report.append("| Temperature | Repeatability (avg) | Perplexity (avg) | Topic Diversity (avg) |")
    report.append("|-------------|---------------------|------------------|-----------------------|")
    for temp in sorted(temp_data.keys()):
        data = temp_data[temp]
        rep = f"{data['repeatability_mean']:.4f}" if data['repeatability_mean'] else "N/A"
        ppl = f"{data['perplexity_mean']:.2f}" if data['perplexity_mean'] else "N/A"
        div = f"{data['topic_diversity_mean']:.4f}" if data['topic_diversity_mean'] else "N/A"
        report.append(f"| {temp:.1f} | {rep} | {ppl} | {div} |")
    report.append("")

    # 趋势分析
    report.append("## Correlation Analysis")
    report.append("")
    report.append("### Temperature vs Metrics Correlation")
    report.append("")
    correlations = trends.get("correlations", {})
    report.append("| Metric | Correlation with Temperature |")
    report.append("|--------|-------------------------------|")
    report.append(f"| Repeatability | {correlations.get('repeatability_vs_temp', 'N/A')} |")
    report.append(f"| Perplexity | {correlations.get('perplexity_vs_temp', 'N/A')} |")
    report.append(f"| Topic Diversity | {correlations.get('topic_diversity_vs_temp', 'N/A')} |")
    report.append("")

    # 解释
    report.append("### Interpretation")
    report.append("")
    rep_corr = correlations.get('repeatability_vs_temp', 0)
    if rep_corr is not None:
        if rep_corr > 0.5:
            report.append("- **Repeatability vs Temperature**: Positive correlation - higher temperature tends to produce more diverse outputs (lower repeatability)")
        elif rep_corr < -0.5:
            report.append("- **Repeatability vs Temperature**: Negative correlation - higher temperature tends to produce more consistent outputs")
        else:
            report.append("- **Repeatability vs Temperature**: Weak correlation - temperature has minimal effect on output consistency")
    else:
        report.append("- **Repeatability vs Temperature**: Insufficient data for correlation analysis")

    report.append("")
    report.append("## Detailed Results by Temperature")
    report.append("")

    for temp in sorted(combined_results.keys()):
        data = combined_results[temp]
        report.append(f"### Temperature = {temp:.1f}")
        report.append("")

        # 统计信息
        reps = data["repeatability"]
        ppls = data["perplexity"]
        divs = data["topic_diversity"]

        if reps:
            rep_means = [r.get("mean_similarity", 0) for r in reps if "mean_similarity" in r]
            if rep_means:
                report.append(f"- **Average Repeatability**: {sum(rep_means)/len(rep_means):.4f}")
                report.append(f"- **Min Similarity**: {min(rep_means):.4f}")
                report.append(f"- **Max Similarity**: {max(rep_means):.4f}")

        if ppls:
            ppl_values = [p.get("perplexity", 0) for p in ppls if "perplexity" in p]
            if ppl_values:
                report.append(f"- **Average Perplexity**: {sum(ppl_values)/len(ppl_values):.2f}")

        if divs:
            div_values = [d.get("diversity_score", 0) for d in divs if "diversity_score" in d]
            if div_values:
                report.append(f"- **Average Topic Diversity**: {sum(div_values)/len(div_values):.4f}")

        report.append("")
        report.append(f"- **Number of prompts tested**: {len(set(data['prompts']))}")
        report.append("")

    # Prompt-level 分析
    report.append("## Prompt-level Analysis")
    report.append("")

    # 找出最高和最低重复性的 prompts
    prompt_reps = {}
    for temp, data in combined_results.items():
        reps = data["repeatability"]
        if reps:
            for i, prompt in enumerate(data["prompts"]):
                if i < len(reps):
                    rep = reps[i].get("mean_similarity", 0)
                    if prompt not in prompt_reps:
                        prompt_reps[prompt] = []
                    prompt_reps[prompt].append((temp, rep))

    if prompt_reps:
        # 按平均重复性排序
        prompt_avg = {p: sum(r for _, r in rs) / len(rs) for p, rs in prompt_reps.items()}
        sorted_prompts = sorted(prompt_avg.items(), key=lambda x: x[1], reverse=True)

        report.append("### Highest Repeatability Prompts")
        report.append("")
        for prompt, avg in sorted_prompts[:5]:
            report.append(f"- {prompt}")
            report.append(f"  - Average repeatability: {avg:.4f}")
        report.append("")

        report.append("### Lowest Repeatability Prompts")
        report.append("")
        for prompt, avg in sorted_prompts[-5:]:
            report.append(f"- {prompt}")
            report.append(f"  - Average repeatability: {avg:.4f}")
        report.append("")

    # 来源信息
    report.append("## Data Sources")
    report.append("")
    sources = set()
    for data in all_data:
        source = data.get("_source_file", "unknown")
        metadata = data.get("metadata", {})
        provider = metadata.get("provider", "unknown")
        model = metadata.get("model", "unknown")
        timestamp = metadata.get("timestamp", "unknown")
        sources.add((source, provider, model, timestamp))

    for source, provider, model, timestamp in sorted(sources):
        report.append(f"- **File**: {source}")
        report.append(f"  - Provider: {provider}")
        report.append(f"  - Model: {model}")
        report.append(f"  - Timestamp: {timestamp}")
    report.append("")

    # Write report
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        f.write("\n".join(report))

    return str(output_path)


def generate_csv_export(
    all_data: List[Dict[str, Any]],
    output_path: Path,
) -> str:
    """
    生成 CSV 格式的数据导出

    Args:
        all_data: 所有加载的 benchmark 数据
        output_path: 输出文件路径

    Returns:
        生成的文件路径
    """
    rows = []

    for data in all_data:
        metadata = data.get("metadata", {})
        provider = metadata.get("provider", "unknown")
        model = metadata.get("model", "unknown")
        timestamp = metadata.get("timestamp", "unknown")
        source_file = data.get("_source_file", "unknown")

        results = data.get("results", {})
        for temp_str, temp_result in results.items():
            if temp_str == "metadata":
                continue

            temperature = float(temp_str)
            results_list = temp_result.get("results", [])

            for idx, result in enumerate(results_list):
                row = {
                    "source_file": source_file,
                    "provider": provider,
                    "model": model,
                    "timestamp": timestamp,
                    "temperature": temperature,
                    "prompt_index": idx,
                    "prompt": result.get("prompt", ""),
                    "num_iterations": result.get("num_iterations", 0),
                    "successful_iterations": result.get("successful_iterations", 0),
                    "repeatability_mean_similarity": "",
                    "repeatability_min_similarity": "",
                    "repeatability_max_similarity": "",
                    "repeatability_std_similarity": "",
                    "perplexity_perplexity": "",
                    "perplexity_avg_logprob": "",
                    "perplexity_token_count": "",
                    "topic_diversity_diversity_score": "",
                    "topic_diversity_mean_pairwise_distance": "",
                }

                if result.get("repeatability"):
                    rep = result["repeatability"]
                    if "mean_similarity" in rep:
                        row["repeatability_mean_similarity"] = rep["mean_similarity"]
                    if "min_similarity" in rep:
                        row["repeatability_min_similarity"] = rep["min_similarity"]
                    if "max_similarity" in rep:
                        row["repeatability_max_similarity"] = rep["max_similarity"]
                    if "std_similarity" in rep:
                        row["repeatability_std_similarity"] = rep["std_similarity"]

                if result.get("perplexity"):
                    ppl = result["perplexity"]
                    if "perplexity" in ppl:
                        row["perplexity_perplexity"] = ppl["perplexity"]
                    if "avg_logprob" in ppl:
                        row["perplexity_avg_logprob"] = ppl["avg_logprob"]
                    if "token_count" in ppl:
                        row["perplexity_token_count"] = ppl["token_count"]

                if result.get("topic_diversity"):
                    td = result["topic_diversity"]
                    if "diversity_score" in td:
                        row["topic_diversity_diversity_score"] = td["diversity_score"]
                    if "mean_pairwise_distance" in td:
                        row["topic_diversity_mean_pairwise_distance"] = td["mean_pairwise_distance"]

                rows.append(row)

    # Write CSV
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = rows[0].keys() if rows else []
    with open(output_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    return str(output_path)


def extract_statistics_from_combined(
    combined_results: Dict[float, Dict]
) -> Dict[float, Dict]:
    """从合并结果中提取统计指标"""
    temp_data = {}

    for temp, data in combined_results.items():
        reps = data.get("repeatability", [])
        ppls = data.get("perplexity", [])
        divs = data.get("topic_diversity", [])

        rep_means = [r.get("mean_similarity", 0) for r in reps if "mean_similarity" in r]
        ppl_values = [p.get("perplexity", 0) for p in ppls if "perplexity" in p]
        div_values = [d.get("diversity_score", 0) for d in divs if "diversity_score" in d]

        temp_data[temp] = {
            "repeatability_mean": (
                sum(rep_means) / len(rep_means) if rep_means else None
            ),
            "repeatability_std": (
                (max(rep_means) - min(rep_means)) / 2 if len(rep_means) > 1 else 0
            ),
            "perplexity_mean": (
                sum(ppl_values) / len(ppl_values) if ppl_values else None
            ),
            "perplexity_std": (
                (max(ppl_values) - min(ppl_values)) / 2 if len(ppl_values) > 1 else 0
            ),
            "topic_diversity_mean": (
                sum(div_values) / len(div_values) if div_values else None
            ),
            "topic_diversity_std": (
                (max(div_values) - min(div_values)) / 2 if len(div_values) > 1 else 0
            ),
            "num_prompts": len(set(data["prompts"])),
        }

    return temp_data


def analyze_trends_from_combined(
    temp_data: Dict[float, Dict]
) -> Dict[str, Any]:
    """从温度数据中分析趋势"""
    import math

    trends = {
        "temperature": [],
        "repeatability": [],
        "perplexity": [],
        "topic_diversity": [],
    }

    for temp in sorted(temp_data.keys()):
        data = temp_data[temp]
        trends["temperature"].append(temp)

        if data.get("repeatability_mean") is not None:
            trends["repeatability"].append(data["repeatability_mean"])
        else:
            trends["repeatability"].append(None)

        if data.get("perplexity_mean") is not None:
            trends["perplexity"].append(data["perplexity_mean"])
        else:
            trends["perplexity"].append(None)

        if data.get("topic_diversity_mean") is not None:
            trends["topic_diversity"].append(data["topic_diversity_mean"])
        else:
            trends["topic_diversity"].append(None)

    # 计算相关性
    def calc_corr(temp_values, metric_values):
        temp_clean = []
        metric_clean = []
        for t, m in zip(temp_values, metric_values):
            if m is not None:
                temp_clean.append(t)
                metric_clean.append(m)

        if len(temp_clean) < 2:
            return None

        n = len(temp_clean)
        mean_temp = sum(temp_clean) / n
        mean_metric = sum(metric_clean) / n

        numerator = sum((t - mean_temp) * (m - mean_metric) for t, m in zip(temp_clean, metric_clean))
        denom_temp = math.sqrt(sum((t - mean_temp) ** 2 for t in temp_clean))
        denom_metric = math.sqrt(sum((m - mean_metric) ** 2 for m in metric_clean))

        if denom_temp * denom_metric > 0:
            return numerator / (denom_temp * denom_metric)
        return None

    trends["correlations"] = {
        "repeatability_vs_temp": calc_corr(trends["temperature"], trends["repeatability"]),
        "perplexity_vs_temp": calc_corr(trends["temperature"], trends["perplexity"]),
        "topic_diversity_vs_temp": calc_corr(trends["temperature"], trends["topic_diversity"]),
    }

    return trends


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Model Thermometer Analysis Script"
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=None,
        help="Benchmark data directory (default: data/benchmark/)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for reports (default: reports/)",
    )
    parser.add_argument(
        "--provider",
        type=str,
        default=None,
        help="Override provider name",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="Override model name",
    )
    parser.add_argument(
        "--no-markdown",
        action="store_true",
        help="Skip markdown report generation",
    )
    parser.add_argument(
        "--no-csv",
        action="store_true",
        help="Skip CSV export generation",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Enable verbose output",
    )

    args = parser.parse_args()

    # 确定数据目录
    if args.data_dir:
        data_dir = Path(args.data_dir)
    else:
        data_dir = Path(__file__).parent.parent / "data" / "benchmark"

    if args.verbose:
        print(f"Data directory: {data_dir}")

    # 加载数据
    print("Loading benchmark data...")
    all_data = load_benchmark_data(data_dir)

    if not all_data:
        print("No data to analyze. Exiting.")
        return

    print(f"Loaded {len(all_data)} benchmark file(s)")

    # 确定输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent.parent / "reports"

    output_dir.mkdir(parents=True, exist_ok=True)

    # 生成报告
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    if not args.no_markdown:
        report_path = output_dir / f"analysis_report_{timestamp}.md"
        print(f"Generating markdown report: {report_path}")
        generate_markdown_report(all_data, report_path, args.provider, args.model)
        print("  Done.")

    if not args.no_csv:
        csv_path = output_dir / f"analysis_data_{timestamp}.csv"
        print(f"Generating CSV export: {csv_path}")
        generate_csv_export(all_data, csv_path)
        print("  Done.")

    # 打印摘要
    print("\n" + "=" * 60)
    print("ANALYSIS SUMMARY")
    print("=" * 60)

    # 汇总数据
    combined_results = {}
    for data in all_data:
        results = data.get("results", {})
        for temp_str, temp_result in results.items():
            if temp_str == "metadata" or not temp_result.get("results"):
                continue
            temperature = float(temp_str)
            if temperature not in combined_results:
                combined_results[temperature] = {
                    "prompts": set(),
                    "repeatability": [],
                    "perplexity": [],
                    "topic_diversity": [],
                }
            for result in temp_result["results"]:
                combined_results[temperature]["prompts"].add(result.get("prompt", ""))
                if result.get("repeatability"):
                    combined_results[temperature]["repeatability"].append(result["repeatability"])
                if result.get("perplexity"):
                    combined_results[temperature]["perplexity"].append(result["perplexity"])
                if result.get("topic_diversity"):
                    combined_results[temperature]["topic_diversity"].append(result["topic_diversity"])

    temp_data = extract_statistics_from_combined(combined_results)

    print("\nTemperature | Repet. | Perp.  | Div.")
    print("-" * 45)
    for temp in sorted(temp_data.keys()):
        data = temp_data[temp]
        rep = f"{data['repeatability_mean']:.3f}" if data['repeatability_mean'] else "N/A"
        ppl = f"{data['perplexity_mean']:.1f}" if data['perplexity_mean'] else "N/A"
        div = f"{data['topic_diversity_mean']:.3f}" if data['topic_diversity_mean'] else "N/A"
        print(f"    {temp:.1f}   |  {rep}  |  {ppl}  |  {div}")

    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETED")
    print("=" * 60)


if __name__ == "__main__":
    main()
