#!/usr/bin/env python3
"""
Run all unit tests for Model Thermometer project.

运行所有测试:
    python test_all.py
    python -m pytest tests/test_all.py -v

测试覆盖:
- core.config: 配置管理
- core.api_clients: API 客户端 (OpenAI/Claude/HuggingFace/Ollama)
- core.statistics: 统计计算 (重复性/困惑度/主题分散度/聚类)
- server.history: 历史记录管理
- server.charts: 图表生成
"""

import sys
import os
import pytest

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# 添加 server 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'server'))


def main():
    """运行所有测试"""
    # 确定测试目录
    test_dir = os.path.dirname(os.path.abspath(__file__))

    # 检查 pytest 是否安装
    if not pytest.__file__:
        print("Error: pytest is not installed. Please install it with:")
        print("    pip install pytest")
        return 1

    # 设置 pytest 参数
    pytest_args = [
        __file__,
        "-v",  # 详细输出
        "--tb=short",  # 简短的 traceback
        "--cache-clear"  # 清除缓存
    ]

    # 如果有额外参数，添加到 pytest_args
    if len(sys.argv) > 1:
        pytest_args.extend(sys.argv[1:])

    # 运行 pytest
    exit_code = pytest.main(pytest_args)

    # 总结
    print("\n" + "=" * 60)
    if exit_code == 0:
        print("All tests passed!")
    else:
        print("Some tests failed. See details above.")
    print("=" * 60)

    return exit_code


if __name__ == "__main__":
    sys.exit(main())
