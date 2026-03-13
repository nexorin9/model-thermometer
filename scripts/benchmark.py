#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Benchmark script for Model Thermometer
批量测试不同 temperature 下的输出统计特征

用法:
    python scripts/benchmark.py
    python scripts/benchmark.py --provider openai --num-iterations 3
"""

import os
import sys
import json
import argparse
import time
from datetime import datetime
from typing import List, Dict, Any, Optional
from pathlib import Path
import random

# 添加 src 目录到 Python 路径
script_dir = Path(__file__).parent.resolve()
src_path = script_dir.parent / "src"
sys.path.insert(0, str(src_path))

from model_thermometer.core.config import Config, load_config
from model_thermometer.core.api_clients import (
    get_client,
    APIProvider,
    APIResponse,
)
from model_thermometer.core.statistics import (
    RepeatabilityCalculator,
    PerplexityCalculator,
    TopicDiversityCalculator,
)


# 预定义的基准 prompt 集合
DEFAULT_PROMPTS = [
    "请用三句话解释量子纠缠的概念。",
    "Write a short poem about the sea.",
    "What is the capital of France?",
    " explain the concept of 'supply and demand' in economics.",
    "Write a function to calculate the factorial of a number.",
    "Describe the concept of natural selection in Evolution.",
    "如果温度升高，水的体积会如何变化？",
    "What are the main differences between Python and JavaScript?",
    "请讲述一个关于时间旅行的小故事。",
    "Explain the greenhouse effect and its causes.",
]


def get_temperature_values() -> List[float]:
    """返回测试用的温度值列表"""
    # 温度范围从 0.1 到 2.0，覆盖低、中、高温度
    return [0.1, 0.5, 1.0, 1.5, 2.0]


def run_benchmark_for_prompt(
    client,
    prompt: str,
    temperature: float,
    num_iterations: int = 3,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    对单个 prompt 和 temperature 执行多次调用并收集统计信息

    Args:
        client: API 客户端实例
        prompt: 输入 prompt
        temperature: 温度值
        num_iterations: 重复调用次数
        max_tokens: 最大生成 token 数

    Returns:
        包含结果的字典
    """
    responses = []
    logprobs_data = []

    for i in range(num_iterations):
        try:
            response = client.call(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                top_logprobs=5 if temperature > 0 else 0,  # 只在温度 > 0 时获取 logprobs
            )
            responses.append(response)

            if response.logprobs:
                logprobs_data.append(response.logprobs)

        except Exception as e:
            print(f"  Warning: Iteration {i+1} failed: {e}")
            continue

    # 计算统计指标
    results = {
        "prompt": prompt,
        "temperature": temperature,
        "num_iterations": num_iterations,
        "successful_iterations": len(responses),
        "responses": [r.text for r in responses],
        "tokens": {
            "prompt": sum(r.prompt_tokens for r in responses),
            "completion": sum(r.completion_tokens for r in responses),
        },
    }

    # 计算重复性（如果有多次成功响应）
    if len(responses) >= 2:
        try:
            repeatability_calc = RepeatabilityCalculator()
            repeatability = repeatability_calc.calculate_repeatability(responses)
            results["repeatability"] = {
                "mean_similarity": repeatability.mean_similarity,
                "min_similarity": repeatability.min_similarity,
                "max_similarity": repeatability.max_similarity,
                "std_similarity": repeatability.std_similarity,
            }
        except Exception as e:
            results["repeatability"] = {"error": str(e)}

    # 计算困惑度（如果有 logprobs）
    if logprobs_data:
        try:
            perplexity_calc = PerplexityCalculator()
            # 合并所有 logprobs 进行计算
            all_logprobs = []
            for lp_list in logprobs_data:
                all_logprobs.extend(lp_list)

            if all_logprobs:
                perplexity = perplexity_calc.calculate_perplexity_from_logprobs(
                    all_logprobs
                )
                results["perplexity"] = {
                    "perplexity": perplexity.perplexity,
                    "avg_logprob": perplexity.avg_logprob,
                    "token_count": perplexity.token_count,
                }
        except Exception as e:
            results["perplexity"] = {"error": str(e)}

    # 计算主题分散度（如果有多次成功响应）
    if len(responses) >= 2:
        try:
            topic_div_calc = TopicDiversityCalculator()
            diversity = topic_div_calc.calculate_topic_diversity(responses)
            results["topic_diversity"] = {
                "diversity_score": diversity.diversity_score,
                "mean_pairwise_distance": diversity.mean_pairwise_distance,
            }
        except Exception as e:
            results["topic_diversity"] = {"error": str(e)}

    return results


def benchmark_temperature(
    client,
    prompts: List[str],
    temperature: float,
    num_iterations: int = 3,
    max_tokens: Optional[int] = None,
) -> Dict[str, Any]:
    """
    对单个温度值测试所有 prompts

    Args:
        client: API 客户端实例
        prompts: Prompt 列表
        temperature: 温度值
        num_iterations: 每个 prompt 的重复次数
        max_tokens: 最大生成 token 数

    Returns:
        包含所有结果的字典
    """
    print(f"  Testing temperature: {temperature}")

    results = []
    for i, prompt in enumerate(prompts):
        print(f"    [{i+1}/{len(prompts)}] Prompt: {prompt[:50]}...")
        result = run_benchmark_for_prompt(
            client, prompt, temperature, num_iterations, max_tokens
        )
        results.append(result)

    return {"temperature": temperature, "results": results}


def save_results(
    all_results: Dict[float, Dict],
    output_dir: Path,
    provider: str,
    model: str,
) -> Path:
    """
    保存 benchmark 结果到 JSON 文件

    Args:
        all_results: 所有温度的结果字典
        output_dir: 输出目录
        provider: API 提供商
        model: 模型名称

    Returns:
        生成的文件路径
    """
    # 创建输出目录
    output_dir.mkdir(parents=True, exist_ok=True)

    # 构建文件名
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"benchmark_{provider}_{model}_{timestamp}.json"
    filepath = output_dir / filename

    # 构建完整保存数据
    save_data = {
        "metadata": {
            "provider": provider,
            "model": model,
            "timestamp": timestamp,
            "num_temperatures": len(all_results),
            "temperatures_tested": sorted(all_results.keys()),
        },
        "results": {
            str(temp): all_results[temp] for temp in sorted(all_results.keys())
        },
    }

    # 保存到文件
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(save_data, f, ensure_ascii=False, indent=2)

    return filepath


def print_summary(all_results: Dict[float, Dict]):
    """打印基准测试摘要"""
    print("\n" + "=" * 60)
    print("BENCHMARK SUMMARY")
    print("=" * 60)

    for temp in sorted(all_results.keys()):
        temp_results = all_results[temp]
        print(f"\nTemperature: {temp}")

        for result in temp_results["results"]:
            prompt_short = result["prompt"][:40]
            print(f"  Prompt: {prompt_short}...")

            if result.get("repeatability"):
                rep = result["repeatability"]
                if "mean_similarity" in rep:
                    print(f"    Repeatability: mean={rep['mean_similarity']:.3f}")

            if result.get("perplexity"):
                ppl = result["perplexity"]
                if "perplexity" in ppl:
                    print(f"    Perplexity: {ppl['perplexity']:.2f}")

            if result.get("topic_diversity"):
                td = result["topic_diversity"]
                if "diversity_score" in td:
                    print(f"    Topic Diversity: {td['diversity_score']:.3f}")


def main():
    """主函数"""
    parser = argparse.ArgumentParser(
        description="Model Thermometer Benchmark Script"
    )
    parser.add_argument(
        "--provider",
        type=str,
        choices=["openai", "anthropic", "huggingface", "ollama"],
        default=None,
        help="API provider (default: from environment)",
    )
    parser.add_argument(
        "--num-iterations",
        type=int,
        default=3,
        help="Number of iterations per prompt (default: 3)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=None,
        help="Maximum tokens to generate (default: None)",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory for results (default: data/benchmark/)",
    )
    parser.add_argument(
        "--prompts-file",
        type=str,
        default=None,
        help="Path to custom prompts file (JSON array)",
    )
    parser.add_argument(
        "--temperature-range",
        type=str,
        default=None,
        help="Temperature range as comma-separated values (e.g., '0.1,0.5,1.0,1.5,2.0')",
    )

    args = parser.parse_args()

    # 加载配置
    print("Loading configuration...")
    config = load_config()

    # 确定 provider
    provider_str = args.provider or config.provider
    provider = APIProvider(provider_str.upper())
    print(f"Using provider: {provider.value}")

    # 获取模型名称
    model = config.get_model(provider_str)
    print(f"Using model: {model}")

    # 加载 prompts
    if args.prompts_file:
        with open(args.prompts_file, "r", encoding="utf-8") as f:
            prompts = json.load(f)
        print(f"Loaded {len(prompts)} prompts from {args.prompts_file}")
    else:
        prompts = DEFAULT_PROMPTS
        print(f"Using {len(prompts)} default prompts")

    # 确定温度范围
    if args.temperature_range:
        temperatures = [float(x.strip()) for x in args.temperature_range.split(",")]
    else:
        temperatures = get_temperature_values()
    print(f"Testing temperatures: {temperatures}")

    # 确定输出目录
    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = Path(__file__).parent.parent / "data" / "benchmark"
    output_dir.mkdir(parents=True, exist_ok=True)
    print(f"Output directory: {output_dir}")

    # 初始化客户端
    print("\nInitializing API client...")
    client = get_client(provider, config)

    # 执行基准测试
    print("\n" + "=" * 60)
    print("STARTING BENCHMARK")
    print("=" * 60)

    all_results = {}

    for temperature in temperatures:
        try:
            result = benchmark_temperature(
                client,
                prompts,
                temperature,
                num_iterations=args.num_iterations,
                max_tokens=args.max_tokens,
            )
            all_results[temperature] = result
        except Exception as e:
            print(f"  Error at temperature {temperature}: {e}")
            all_results[temperature] = {"temperature": temperature, "results": [], "error": str(e)}

        # 添加小延迟，避免 API 限流
        time.sleep(1)

    # 保存结果
    print("\nSaving results...")
    filepath = save_results(all_results, output_dir, provider_str, model)
    print(f"Results saved to: {filepath}")

    # 打印摘要
    print_summary(all_results)

    print("\n" + "=" * 60)
    print("BENCHMARK COMPLETED")
    print("=" * 60)

    return all_results


if __name__ == "__main__":
    main()
