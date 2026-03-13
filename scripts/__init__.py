# Scripts modules
"""
脚本模块 - 批量处理和分析脚本

提供以下功能：
- 基准测试 (benchmark.py): 多温度批量测试
- 数据分析 (analyze.py): 结果报告生成

使用示例:
    python scripts/benchmark.py --provider openai --num-iterations 3
    python scripts/analyze.py --data-dir data/benchmark --output reports/

模块结构:
    benchmark.py  - 批量基准测试脚本
    analyze.py    - 数据分析和报告生成脚本
"""

__version__ = "0.1.0"