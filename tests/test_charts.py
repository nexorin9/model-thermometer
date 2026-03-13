"""
Unit tests for charts module
测试图表生成功能

测试覆盖:
- ChartsGenerator: 图表生成器类
- generate_temperature_curve_data: 温度曲线数据
- generate_histogram_data: 直方图数据
- generate_box_plot_data: 箱线图数据
- generate_all_charts_data: 所有图表数据
- get_charts_data: 便捷函数
- get_temperature_curve: 温度曲线便捷函数
- get_box_plot_data: 箱线图便捷函数
"""

import sys
import os
import pytest
import json
import tempfile
import shutil
from unittest.mock import patch, Mock

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

# 添加 server 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'server'))

from charts import (
    ChartsGenerator,
    get_charts_data,
    get_temperature_curve,
    get_box_plot_data
)


class TestChartsGenerator:
    """测试 ChartsGenerator 类"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录用于测试"""
        temp = tempfile.mkdtemp()
        yield temp
        shutil.rmtree(temp)

    @pytest.fixture
    def generator(self, temp_dir):
        """创建测试用的 ChartsGenerator"""
        # 创建 benchmark 数据目录
        os.makedirs(os.path.join(temp_dir, "data", "benchmark"), exist_ok=True)
        return ChartsGenerator(data_dir=os.path.join(temp_dir, "data", "benchmark"))

    def test_init_default_data_dir(self):
        """测试默认数据目录"""
        gen = ChartsGenerator()
        # 默认目录应包含 benchmark
        assert "benchmark" in gen.data_dir

    def test_init_custom_data_dir(self, temp_dir):
        """测试自定义数据目录"""
        generator = ChartsGenerator(data_dir=temp_dir)
        assert generator.data_dir == temp_dir

    def test_load_benchmark_data_empty(self, generator):
        """测试加载空的 benchmark 数据"""
        data = generator.load_benchmark_data()
        assert data == {}

    def test_load_benchmark_data_with_files(self, generator, temp_dir):
        """测试加载有文件的 benchmark 数据"""
        data_dir = generator.data_dir
        test_data = {
            "0.5": {
                "repeatability": {"mean_similarity": 0.8},
                "perplexity": {"perplexity": 12.5}
            }
        }

        filepath = os.path.join(data_dir, "OPENAI_gpt4_test_results.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        loaded = generator.load_benchmark_data()
        assert "0.5" in loaded

    def test_load_benchmark_data_with_provider_model(self, generator, temp_dir):
        """测试按提供商和模型加载数据"""
        data_dir = generator.data_dir
        test_data = {"0.5": {}}

        # 文件名格式: PROVIDER_MODEL_results.json
        filepath = os.path.join(data_dir, "OPENAI_gpt4_test_results.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        loaded = generator.load_benchmark_data(provider="OPENAI", model="gpt4-test")
        assert "0.5" in loaded

    def test_generate_temperature_curve_data_empty(self, generator):
        """测试空数据的温度曲线"""
        data = generator.generate_temperature_curve_data()

        assert "temperatures" in data
        assert "repeatability" in data
        assert "perplexity" in data
        assert "topic_diversity" in data
        assert data["metadata"]["empty"] is True

    def test_generate_temperature_curve_data_with_data(self, generator, temp_dir):
        """测试有数据的温度曲线"""
        data_dir = generator.data_dir
        test_data = {
            "0.1": {
                "repeatability": {"mean_similarity": 0.95},
                "perplexity": {"perplexity": 8.5},
                "topic_diversity": {"diversity_score": 0.1}
            },
            "1.0": {
                "repeatability": {"mean_similarity": 0.5},
                "perplexity": {"perplexity": 15.2},
                "topic_diversity": {"diversity_score": 0.6}
            }
        }

        filepath = os.path.join(data_dir, "test_results.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        data = generator.generate_temperature_curve_data()

        assert data["metadata"]["empty"] is False
        assert len(data["temperatures"]) > 0

    def test_generate_temperature_curve_data_sorts_temperatures(self, generator, temp_dir):
        """测试温度值排序"""
        data_dir = generator.data_dir
        # 乱序数据
        test_data = {
            "1.0": {"repeatability": {}, "perplexity": {}, "topic_diversity": {}},
            "0.1": {"repeatability": {}, "perplexity": {}, "topic_diversity": {}},
            "2.0": {"repeatability": {}, "perplexity": {}, "topic_diversity": {}}
        }

        filepath = os.path.join(data_dir, "test_results.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        data = generator.generate_temperature_curve_data()
        temps = data["temperatures"]

        # 检查是否已排序
        assert temps == sorted(temps)

    def test_generate_histogram_data_empty(self, generator):
        """测试空数据的直方图"""
        data = generator.generate_histogram_data(temperature=1.0)

        assert "temperature" in data
        assert "repeatability_histogram" in data
        assert "perplexity_histogram" in data
        assert "topic_diversity_histogram" in data

    def test_generate_histogram_data_with_similarities(self, generator, temp_dir):
        """测试有相似度数据的直方图"""
        data_dir = generator.data_dir
        test_data = {
            "1.0": {
                "repeatability": {
                    "similarity_values": [0.9, 0.85, 0.92, 0.88, 0.91]
                }
            }
        }

        filepath = os.path.join(data_dir, "test_results.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        data = generator.generate_histogram_data(temperature=1.0)

        hist = data["repeatability_histogram"]
        assert "x" in hist
        assert "y" in hist

    def test_generate_box_plot_data_empty(self, generator):
        """测试空数据的箱线图"""
        data = generator.generate_box_plot_data()

        assert "temperatures" in data
        assert "repeatability_boxes" in data
        assert "perplexity_boxes" in data
        assert "topic_diversity_boxes" in data

    def test_compute_histogram_basic(self, generator):
        """测试基本直方图计算"""
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        hist, bin_edges = generator._compute_histogram(data, bins=5)

        assert len(hist) == 5
        assert len(bin_edges) == 6
        assert sum(hist) == 10

    def test_compute_histogram_single_value(self, generator):
        """测试单值直方图"""
        data = [5, 5, 5, 5, 5]
        hist, bin_edges = generator._compute_histogram(data, bins=5)

        assert sum(hist) == 5
        assert bin_edges[0] == 5
        assert bin_edges[-1] == 5

    def test_compute_histogram_empty(self, generator):
        """测试空数据直方图"""
        hist, bin_edges = generator._compute_histogram([])

        assert hist == []
        assert bin_edges == []

    def test_compute_box_stats_basic(self, generator):
        """测试基本箱线图统计"""
        data = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        stats = generator._compute_box_stats(data)

        assert "q1" in stats
        assert "median" in stats
        assert "q3" in stats
        assert "whisker_min" in stats
        assert "whisker_max" in stats

    def test_compute_box_stats_empty(self, generator):
        """测试空数据箱线图统计"""
        stats = generator._compute_box_stats([])
        assert stats == {}

    def test_generate_box_plot_data_with_data(self, generator, temp_dir):
        """测试有数据的箱线图"""
        data_dir = generator.data_dir
        test_data = {
            "0.5": {
                "repeatability": {
                    "similarity_values": [0.9, 0.85, 0.92, 0.88, 0.91, 0.87, 0.93, 0.89, 0.90, 0.86, 0.94]
                }
            }
        }

        filepath = os.path.join(data_dir, "test_results.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        data = generator.generate_box_plot_data()

        assert len(data["temperatures"]) > 0
        assert len(data["repeatability_boxes"]) > 0

    def test_generate_all_charts_data(self, generator, temp_dir):
        """测试生成所有图表数据"""
        data_dir = generator.data_dir
        test_data = {
            "0.5": {
                "repeatability": {"mean_similarity": 0.8},
                "perplexity": {"perplexity": 12.5},
                "topic_diversity": {"diversity_score": 0.6}
            }
        }

        filepath = os.path.join(data_dir, "test_results.json")
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(test_data, f)

        all_data = generator.generate_all_charts_data()

        assert "temperature_curve" in all_data
        assert "box_plot" in all_data
        assert "metadata" in all_data
        assert "provider" in all_data["metadata"]
        assert "generated_at" in all_data["metadata"]


class TestGetChartsDataFunction:
    """测试 get_charts_data 便捷函数"""

    def test_get_charts_data_basic(self):
        """测试 get_charts_data 基本功能"""
        result = get_charts_data()
        assert "temperature_curve" in result
        assert "box_plot" in result
        assert "metadata" in result


class TestGetTemperatureCurveFunction:
    """测试 get_temperature_curve 便捷函数"""

    def test_get_temperature_curve_basic(self):
        """测试 get_temperature_curve 基本功能"""
        result = get_temperature_curve()
        assert "temperatures" in result
        assert "repeatability" in result


class TestGetBoxPlotDataFunction:
    """测试 get_box_plot_data 便捷函数"""

    def test_get_box_plot_basic(self):
        """测试 get_box_plot_data 基本功能"""
        result = get_box_plot_data()
        assert "temperatures" in result
        assert "repeatability_boxes" in result


class TestEmptyDataHandling:
    """测试空数据处理"""

    def test_temperature_curve_handles_no_data(self):
        """测试温度曲线处理空数据"""
        gen = ChartsGenerator()
        data = gen.generate_temperature_curve_data()

        assert data["metadata"]["empty"] is True
        assert len(data["repeatability"]["x"]) == 0

    def test_box_plot_handles_no_data(self):
        """测试箱线图处理空数据"""
        gen = ChartsGenerator()
        data = gen.generate_box_plot_data()

        assert len(data["repeatability_boxes"]) == 0

    def test_histogram_handles_no_data(self):
        """测试直方图处理空数据"""
        gen = ChartsGenerator()
        data = gen.generate_histogram_data(temperature=1.0)

        assert len(data["repeatability_histogram"]["x"]) == 0
