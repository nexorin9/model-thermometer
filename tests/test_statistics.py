"""
Unit tests for statistics module
测试重复性计算、困惑度计算、主题分散度计算

测试覆盖:
- RepeatabilityCalculator: 重复性计算器
- PerplexityCalculator: 困惑度计算器
- TopicDiversityCalculator: 主题分散度计算器
- OutputClusterer: 输出聚类器
- 便捷函数: calculate_repeatability, calculate_perplexity, calculate_topic_diversity, cluster_outputs
"""

import sys
import os
import pytest
import math

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model_thermometer.core.api_clients import APIResponse
from model_thermometer.core.statistics import (
    RepeatabilityCalculator,
    PerplexityCalculator,
    TopicDiversityCalculator,
    OutputClusterer,
    calculate_repeatability,
    calculate_perplexity,
    calculate_topic_diversity,
    cluster_outputs,
    RepeatabilityResult,
    PerplexityResult,
    TopicDiversityResult,
    ClusteringResult
)


class TestRepeatabilityCalculator:
    """测试重复性计算器"""

    def test_init_default_model(self):
        """测试默认模型初始化"""
        calculator = RepeatabilityCalculator()
        assert calculator.model_name == "all-MiniLM-L6-v2"

    def test_init_custom_model(self):
        """测试自定义模型初始化"""
        calculator = RepeatabilityCalculator(model_name="all-mpnet-base-v2")
        assert calculator.model_name == "all-mpnet-base-v2"

    def test_calculate_perplexity_class_exists(self):
        """测试困惑度计算器类存在"""
        calculator = PerplexityCalculator()
        assert calculator is not None

    def test_calculate_topic_diversity_class_exists(self):
        """测试主题分散度计算器类存在"""
        calculator = TopicDiversityCalculator()
        assert calculator.model_name == "all-MiniLM-L6-v2"


class TestPerplexityCalculator:
    """测试困惑度计算器"""

    def test_calculate_perplexity_from_logprobs_basic(self):
        """测试基本的困惑度计算"""
        calculator = PerplexityCalculator()

        # 模拟 logprobs 数据
        logprobs = [
            {"token": "今", "logprob": -0.1, "top_logprobs": []},
            {"token": "天", "logprob": -0.2, "top_logprobs": []},
            {"token": "好", "logprob": -0.15, "top_logprobs": []},
        ]

        result = calculator.calculate_perplexity_from_logprobs(logprobs)

        assert isinstance(result, PerplexityResult)
        assert result.token_count == 3
        # 浮点数比较使用近似比较
        assert abs(result.avg_logprob - (-0.15)) < 1e-9
        # perplexity = exp(-avg_logprob) = exp(0.15) ≈ 1.16
        assert result.perplexity > 1

    def test_calculate_perplexity_from_logprobs_empty(self):
        """测试空 logprobs 应报错"""
        calculator = PerplexityCalculator()

        with pytest.raises(ValueError, match="logprobs 列表为空"):
            calculator.calculate_perplexity_from_logprobs([])

    def test_calculate_perplexity_from_response_with_logprobs(self):
        """测试从有 logprobs 的响应计算困惑度"""
        calculator = PerplexityCalculator()

        response = APIResponse(
            text="你好",
            logprobs=[
                {"token": "你", "logprob": -0.1, "top_logprobs": []},
                {"token": "好", "logprob": -0.2, "top_logprobs": []},
            ]
        )

        result = calculator.calculate_perplexity_from_response(response)

        assert result is not None
        assert isinstance(result, PerplexityResult)
        assert result.token_count == 2

    def test_calculate_perplexity_from_response_without_logprobs(self):
        """测试从没有 logprobs 的响应计算困惑度"""
        calculator = PerplexityCalculator()

        response = APIResponse(
            text="你好",
            logprobs=None
        )

        result = calculator.calculate_perplexity_from_response(response)

        assert result is None

    def test_perplexity_bounds(self):
        """测试困惑度应在合理范围内"""
        calculator = PerplexityCalculator()

        # 高概率（logprob 接近 0）-> 低困惑度
        high_prob_logprobs = [
            {"token": "a", "logprob": -0.01, "top_logprobs": []},
        ]
        result = calculator.calculate_perplexity_from_logprobs(high_prob_logprobs)
        assert 1 <= result.perplexity <= 2

        # 低概率（负的 logprob）-> 高困惑度
        low_prob_logprobs = [
            {"token": "a", "logprob": -5, "top_logprobs": []},
        ]
        result = calculator.calculate_perplexity_from_logprobs(low_prob_logprobs)
        assert result.perplexity > 1

    def test_perplexity_formula(self):
        """测试困惑度公式: perplexity = exp(-avg(logprob))"""
        calculator = PerplexityCalculator()

        # 使用已知 logprob 值测试
        logprobs = [
            {"token": "a", "logprob": -1.0, "top_logprobs": []},
            {"token": "b", "logprob": -1.0, "top_logprobs": []},
        ]

        result = calculator.calculate_perplexity_from_logprobs(logprobs)

        expected_avg_logprob = -1.0
        expected_perplexity = math.exp(-expected_avg_logprob)

        assert abs(result.avg_logprob - expected_avg_logprob) < 1e-9
        assert abs(result.perplexity - expected_perplexity) < 1e-9

    def test_perplexity_clipping_avoids_overflow(self):
        """测试 logprob 被裁剪以避免数值溢出"""
        calculator = PerplexityCalculator()

        # 非常小的 logprob（非常低的概率）
        logprobs = [
            {"token": "a", "logprob": -10, "top_logprobs": []},
            {"token": "b", "logprob": -10, "top_logprobs": []},
        ]

        result = calculator.calculate_perplexity_from_logprobs(logprobs)

        # 应该返回一个有限值，而不是 inf
        assert math.isfinite(result.perplexity)


class TestRepeatabilityResult:
    """测试 RepeatabilityResult 数据类"""

    def test_repeatability_result_dataclass(self):
        """测试 RepeatabilityResult 是有效的数据类"""
        result = RepeatabilityResult(
            mean_similarity=0.95,
            min_similarity=0.90,
            max_similarity=1.0,
            std_similarity=0.02,
            response_texts=["text1", "text2"]
        )

        assert result.mean_similarity == 0.95
        assert result.min_similarity == 0.90
        assert result.max_similarity == 1.0
        assert result.std_similarity == 0.02
        assert len(result.response_texts) == 2


class TestPerplexityResult:
    """测试 PerplexityResult 数据类"""

    def test_perplexity_result_dataclass(self):
        """测试 PerplexityResult 是有效的数据类"""
        result = PerplexityResult(
            perplexity=1.5,
            avg_logprob=-0.4,
            token_count=2,
            logprobs=[-0.3, -0.5]
        )

        assert result.perplexity == 1.5
        assert result.avg_logprob == -0.4
        assert result.token_count == 2
        assert result.logprobs == [-0.3, -0.5]


class TestTopicDiversityResult:
    """测试 TopicDiversityResult 数据类"""

    def test_topic_diversity_result_dataclass(self):
        """测试 TopicDiversityResult 是有效的数据类"""
        result = TopicDiversityResult(
            diversity_score=0.7,
            mean_pairwise_distance=0.35,
            cluster_centers=None
        )

        assert result.diversity_score == 0.7
        assert result.mean_pairwise_distance == 0.35
        assert result.cluster_centers is None


class TestConvenienceFunctions:
    """测试便捷函数"""

    def test_calculate_perplexity_function(self):
        """测试便捷函数 calculate_perplexity"""
        logprobs = [
            {"token": "a", "logprob": -0.1, "top_logprobs": []},
        ]

        result = calculate_perplexity(logprobs)

        assert isinstance(result, PerplexityResult)
        assert result.token_count == 1


class TestOutputClusterer:
    """测试输出聚类器"""

    def test_init_default_model(self):
        """测试默认模型初始化"""
        clusterer = OutputClusterer()
        assert clusterer.model_name == "all-MiniLM-L6-v2"

    def test_init_custom_model(self):
        """测试自定义模型初始化"""
        clusterer = OutputClusterer(model_name="all-mpnet-base-v2")
        assert clusterer.model_name == "all-mpnet-base-v2"

    @pytest.mark.skip(reason="需要sentence_transformers库，存在依赖冲突问题")
    def test_cluster_outputs_kmeans(self):
        """测试 KMeans 聚类方法"""
        clusterer = OutputClusterer()

        # 创建相似的响应
        responses = [
            APIResponse(text="今天天气很好，适合出去玩", logprobs=[]),
            APIResponse(text="今天天气不错，适合外出", logprobs=[]),
            APIResponse(text="天气很好，适合外出活动", logprobs=[]),
            APIResponse(text="编程非常有趣，每天都在学习", logprobs=[]),
            APIResponse(text="编程很有趣，每天都在进步", logprobs=[]),
        ]

        result = clusterer.cluster_outputs(responses, n_clusters=2, method="kmeans")

        assert isinstance(result, ClusteringResult)
        assert result.n_clusters == 2
        assert len(result.cluster_labels) == 5
        assert sum(result.cluster_sizes) == 5

    @pytest.mark.skip(reason="需要sentence_transformers库，存在依赖冲突问题")
    def test_cluster_outputs_hierarchical(self):
        """测试层次聚类方法"""
        clusterer = OutputClusterer()

        responses = [
            APIResponse(text="今天天气很好", logprobs=[]),
            APIResponse(text="今天天气不错", logprobs=[]),
            APIResponse(text="编程很有趣", logprobs=[]),
        ]

        result = clusterer.cluster_outputs(responses, method="hierarchical", threshold=0.5)

        assert isinstance(result, ClusteringResult)
        assert len(result.cluster_labels) == 3

    @pytest.mark.skip(reason="需要sentence_transformers库，存在依赖冲突问题")
    def test_cluster_outputs_auto_n_clusters(self):
        """测试自动确定聚类数量"""
        clusterer = OutputClusterer()

        responses = [
            APIResponse(text="文本1", logprobs=[]),
            APIResponse(text="文本2", logprobs=[]),
            APIResponse(text="文本3", logprobs=[]),
            APIResponse(text="文本4", logprobs=[]),
        ]

        result = clusterer.cluster_outputs(responses, n_clusters=None, method="kmeans")

        assert result.n_clusters >= 2
        assert len(result.cluster_labels) == 4

    def test_cluster_outputs_insufficient_responses(self):
        """测试少于2个响应时应报错"""
        clusterer = OutputClusterer()

        responses = [APIResponse(text="只有一个", logprobs=[])]

        with pytest.raises(ValueError, match="至少需要 2 个响应才能进行聚类"):
            clusterer.cluster_outputs(responses)

    @pytest.mark.skip(reason="需要sentence_transformers库，存在依赖冲突问题")
    def test_outputs_by_cluster(self):
        """测试按簇组织的输出"""
        clusterer = OutputClusterer()

        responses = [
            APIResponse(text="你好世界", logprobs=[]),
            APIResponse(text="hello world", logprobs=[]),
            APIResponse(text="编程测试", logprobs=[]),
        ]

        result = clusterer.cluster_outputs(responses, n_clusters=2, method="kmeans")

        assert len(result.outputs_by_cluster) == result.n_clusters

    @pytest.mark.skip(reason="需要sentence_transformers库，存在依赖冲突问题")
    def test_cluster_centers(self):
        """测试聚类中心"""
        clusterer = OutputClusterer()

        responses = [
            APIResponse(text="文本一", logprobs=[]),
            APIResponse(text="文本二", logprobs=[]),
            APIResponse(text="文本三", logprobs=[]),
        ]

        result = clusterer.cluster_outputs(responses, n_clusters=2, method="kmeans")

        assert len(result.cluster_centers) == result.n_clusters
        # 确认中心是列表格式
        for center in result.cluster_centers:
            assert isinstance(center, list)


class TestClusterOutputsFunction:
    """测试 cluster_outputs 便捷函数"""

    @pytest.mark.skip(reason="需要sentence_transformers库，存在依赖冲突问题")
    def test_cluster_outputs_function(self):
        """测试便捷函数 cluster_outputs"""
        responses = [
            APIResponse(text="文本一", logprobs=[]),
            APIResponse(text="文本二", logprobs=[]),
            APIResponse(text="文本三", logprobs=[]),
        ]

        result = cluster_outputs(responses, n_clusters=2, method="kmeans")

        assert isinstance(result, ClusteringResult)
        assert len(result.cluster_labels) == 3


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
