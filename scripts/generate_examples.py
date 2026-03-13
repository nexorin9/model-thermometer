#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Generate Example Data for Model Thermometer
生成示例 benchmark 数据，用于演示项目功能

此脚本生成模拟数据（无需真实 API 调用），展示项目的数据格式和分析功能。
"""

import os
import sys
import json
import random
from datetime import datetime
from pathlib import Path

# 添加 src 目录到 Python 路径
script_dir = Path(__file__).parent.resolve()
src_path = script_dir.parent / "src"
sys.path.insert(0, str(src_path))


# 预定义的基准 prompts
DEFAULT_PROMPTS = [
    "请用三句话解释量子纠缠的概念。",
    "Write a short poem about the sea.",
    "What is the capital of France?",
    "Explain the concept of 'supply and demand' in economics.",
    "Write a function to calculate the factorial of a number.",
    "Describe the concept of natural selection in Evolution.",
    "如果温度升高，水的体积会如何变化？",
    "What are the main differences between Python and JavaScript?",
    "请讲述一个关于时间旅行的小故事。",
    "Explain the greenhouse effect and its causes.",
]


def generate_mock_response(prompt: str, temperature: float) -> dict:
    """
    生成模拟的 API 响应（包含 logprobs）

    Args:
        prompt: 输入 prompt
        temperature: 温度值

    Returns:
        模拟的 API 响应字典
    """
    # 根据温度调整输出长度和变化
    if temperature <= 0.3:
        # 低温：输出较短、确定性强
        base_length = random.randint(50, 100)
    elif temperature <= 1.0:
        # 中温：中等长度
        base_length = random.randint(100, 200)
    else:
        # 高温：较长、可能更发散
        base_length = random.randint(150, 300)

    # 生成基于温度的文本
    if temperature <= 0.3:
        # 低温：重复性高，内容较确定
        templates = [
            f"基于给定的温度参数 {temperature:.1f}，这是一个确定性的回答。量子纠缠是指...",
            f"温度为 {temperature:.1f} 时，输出是可预测的。答案是：...",
            f"在温度 {temperature:.1f} 下，文本生成具有高确定性。"
        ]
        text = random.choice(templates) + " " + " ".join(["this is a deterministic output."] * (base_length // 10))
    elif temperature <= 1.0:
        # 中温：中等创意
        templates = [
            f"At temperature {temperature:.1f}, there's a balance between creativity and coherence. Quantum entanglement...",
            f"Considering temperature {temperature:.1f}, the response should be... Here's an explanation about supply and demand...",
            f"With a temperature setting of {temperature:.1f}, the model generates balanced output."
        ]
        text = random.choice(templates) + " " + " ".join(["this is a balanced creative output."] * (base_length // 12))
    else:
        # 高温：高创意、更多变化
        variants = [
            "Quantum entanglement is fascinating! It is like two particles are... you know...",
            "The sea at sunset... waves crashing,夕阳染红了海面，wind blowing through...",
            "Supply and demand - it's the fundamental principle of economics. When demand exceeds supply...",
        ]
        text = random.choice(variants) + " " + " ".join([f"creative variation at temp {temperature:.1f}."] * (base_length // 8))

    # 生成 logprobs（模拟数据）
    num_tokens = base_length // 4
    logprobs = []
    for i in range(num_tokens):
        # 低温：logprob 更高（更确定）
        # 高温：logprob 更低（更多不确定性）
        base_logprob = -0.1 - temperature * 0.5
        logprob = base_logprob + random.uniform(-0.1, 0.1)
        logprobs.append({
            "token": f"token_{i}",
            "logprob": round(logprob, 4),
            "top_logprobs": [
                {"token": f"token_{i}_1", "logprob": round(logprob + 0.1, 4)},
                {"token": f"token_{i}_2", "logprob": round(logprob - 0.2, 4)},
                {"token": f"token_{i}_3", "logprob": round(logprob - 0.3, 4)},
                {"token": f"token_{i}_4", "logprob": round(logprob - 0.4, 4)},
                {"token": f"token_{i}_5", "logprob": round(logprob - 0.5, 4)},
            ]
        })

    return {
        "text": text,
        "logprobs": logprobs,
        "prompt_tokens": 10,
        "completion_tokens": num_tokens,
    }


def generate_benchmark_data(
    provider: str = "openai",
    model: str = "gpt-4-turbo",
    num_iterations: int = 3,
    temperatures: list = None,
    prompts: list = None,
) -> dict:
    """
    生成模拟的 benchmark 数据

    Args:
        provider: API provider 名称
        model: 模型名称
        num_iterations: 每个 prompt 的重复次数
        temperatures: 温度值列表
        prompts: prompts 列表

    Returns:
        benchmark 数据字典
    """
    if temperatures is None:
        temperatures = [0.1, 0.5, 1.0, 1.5, 2.0]
    if prompts is None:
        prompts = DEFAULT_PROMPTS

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")

    all_results = {}

    for temperature in temperatures:
        temp_results = []

        for prompt in prompts:
            responses = []
            logprobs_data = []

            for i in range(num_iterations):
                response = generate_mock_response(prompt, temperature)
                responses.append(response)
                if response["logprobs"]:
                    logprobs_data.append(response["logprobs"])

            # 计算模拟的重复性指标
            # 低温重复性高（相似度高），高温重复性低（相似度低）
            base_repeatability = max(0.3, 1.0 - temperature * 0.3)
            repeatability = {
                "mean_similarity": round(base_repeatability + random.uniform(-0.1, 0.1), 4),
                "min_similarity": round(max(0.1, base_repeatability - 0.3), 4),
                "max_similarity": round(min(1.0, base_repeatability + 0.2), 4),
                "std_similarity": round(random.uniform(0.05, 0.15), 4),
            }

            # 计算模拟的困惑度指标
            # 高温通常有更高的困惑度（更低的 logprob）
            base_perplexity = 10 + temperature * 15
            perplexity = {
                "perplexity": round(base_perplexity + random.uniform(-5, 5), 2),
                "avg_logprob": round(-0.1 - temperature * 0.3, 4),
                "token_count": sum(len(lp) for lp in logprobs_data) if logprobs_data else 0,
            }

            # 计算模拟的主题分散度
            # 高温通常有更高的主题分散度
            base_diversity = temperature * 0.4
            topic_diversity = {
                "diversity_score": round(base_diversity + random.uniform(-0.1, 0.2), 4),
                "mean_pairwise_distance": round(base_diversity * 0.8, 4),
            }

            result = {
                "prompt": prompt,
                "temperature": temperature,
                "num_iterations": num_iterations,
                "successful_iterations": num_iterations,
                "responses": [r["text"] for r in responses],
                "tokens": {
                    "prompt": sum(r["prompt_tokens"] for r in responses),
                    "completion": sum(r["completion_tokens"] for r in responses),
                },
                "repeatability": repeatability,
                "perplexity": perplexity,
                "topic_diversity": topic_diversity,
            }

            temp_results.append(result)

        all_results[temperature] = {
            "temperature": temperature,
            "results": temp_results,
        }

    # 构建完整数据
    data = {
        "metadata": {
            "provider": provider,
            "model": model,
            "timestamp": timestamp,
            "num_temperatures": len(temperatures),
            "temperatures_tested": temperatures,
            "num_prompts": len(prompts),
            "num_iterations": num_iterations,
            "generated_by": "generate_examples.py",
        },
        "results": {str(temp): all_results[temp] for temp in sorted(all_results.keys())},
    }

    return data


def save_example_data(output_dir: Path, data: dict, filename: str):
    """保存示例数据到文件"""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / filename

    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    print(f"  Saved: {filepath}")
    return filepath


def generate_example_report(output_dir: Path):
    """生成示例分析报告"""
    report = """# Example Benchmark Data

This directory contains example benchmark data generated by Model Thermometer.

## Data Files

- `benchmark_openai_gpt-4-turbo_example.json` - Example benchmark results for OpenAI GPT-4 Turbo

## Example Data Structure

The benchmark data follows this structure:

```json
{
  "metadata": {
    "provider": "openai",
    "model": "gpt-4-turbo",
    "timestamp": "20260313_120000",
    "num_temperatures": 5,
    "temperatures_tested": [0.1, 0.5, 1.0, 1.5, 2.0],
    "num_prompts": 10,
    "num_iterations": 3
  },
  "results": {
    "0.1": {
      "temperature": 0.1,
      "results": [
        {
          "prompt": "Please explain...",
          "temperature": 0.1,
          "num_iterations": 3,
          "successful_iterations": 3,
          "responses": ["Response 1", "Response 2", "Response 3"],
          "tokens": {"prompt": 10, "completion": 150},
          "repeatability": {
            "mean_similarity": 0.95,
            "min_similarity": 0.92,
            "max_similarity": 0.98,
            "std_similarity": 0.02
          },
          "perplexity": {
            "perplexity": 12.5,
            "avg_logprob": -0.08,
            "token_count": 150
          },
          "topic_diversity": {
            "diversity_score": 0.15,
            "mean_pairwise_distance": 0.12
          }
        }
      ]
    }
  }
}
```

## Expected Trends

Based on the Model Thermometer theory:

| Temperature | Repeatability | Perplexity | Topic Diversity |
|-------------|---------------|------------|-----------------|
| Low (0.1)   | High          | Low        | Low             |
| Medium (1.0)| Medium        | Medium     | Medium          |
| High (2.0)  | Low           | High       | High            |

## Usage

To analyze this data:

```bash
# Run analysis on example data
python scripts/analyze.py --data-dir data/examples

# Generate specific report
python scripts/analyze.py --data-dir data/examples --output-dir reports/examples
```

## Generating Your Own Data

To generate benchmark data using your own API:

```bash
python scripts/benchmark.py --provider openai --num-iterations 3
```
"""
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / "README.md"

    with open(filepath, "w", encoding="utf-8") as f:
        f.write(report)

    print(f"  Saved report: {filepath}")
    return filepath


def main():
    """主函数"""
    print("=" * 60)
    print("Generating Example Benchmark Data")
    print("=" * 60)

    # 确定输出目录
    script_dir = Path(__file__).parent.resolve()
    output_dir = script_dir.parent / "data" / "examples"

    print(f"Output directory: {output_dir}")
    print()

    # 生成示例数据
    print("Generating example data...")
    data = generate_benchmark_data(
        provider="openai",
        model="gpt-4-turbo",
        num_iterations=3,
        temperatures=[0.1, 0.5, 1.0, 1.5, 2.0],
        prompts=DEFAULT_PROMPTS,
    )

    # 保存数据
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    filename = f"benchmark_openai_gpt-4-turbo_example_{timestamp}.json"
    save_example_data(output_dir, data, filename)

    # 生成示例报告
    print()
    print("Generating example report...")
    generate_example_report(output_dir)

    # 打印摘要
    print()
    print("=" * 60)
    print("SUMMARY")
    print("=" * 60)
    print(f"Generated files in: {output_dir}")
    print(f"  - {filename}")
    print(f"  - README.md")
    print()
    print("To view the example data in the Web UI:")
    print("  1. Start the server: cd server && uvicorn main:app --reload")
    print("  2. Open http://localhost:8000")
    print()
    print("=" * 60)

    return data


if __name__ == "__main__":
    main()
