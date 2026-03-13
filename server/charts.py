# Charts module for Model Thermometer
# 实现可视化图表数据生成

from typing import List, Dict, Any, Optional
from pathlib import Path
import json
import os

# 添加项目根目录到 Python 路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class ChartsGenerator:
    """图表生成器 - 从 benchmark 数据生成可视化图表数据"""

    def __init__(self, data_dir: Optional[str] = None):
        """
        初始化图表生成器

        Args:
            data_dir: benchmark 数据目录路径
        """
        self.data_dir = data_dir or os.path.join(project_root, "data", "benchmark")
        self.temperature_values = [0.1, 0.5, 1.0, 1.5, 2.0]

    def load_benchmark_data(self, provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
        """
        加载 benchmark 数据

        Args:
            provider: API 提供商
            model: 模型名称

        Returns:
            benchmark 数据字典
        """
        # 查找数据文件
        data_file = None

        if provider and model:
            # 尝试精确匹配
            filename = f"{provider}_{model.replace('-', '_')}_results.json"
            filepath = os.path.join(self.data_dir, filename)
            if os.path.exists(filepath):
                data_file = filepath
        else:
            # 查找第一个可用的数据文件
            if os.path.exists(self.data_dir):
                for filename in os.listdir(self.data_dir):
                    if filename.endswith("_results.json"):
                        data_file = os.path.join(self.data_dir, filename)
                        break

        if data_file and os.path.exists(data_file):
            with open(data_file, 'r', encoding='utf-8') as f:
                return json.load(f)

        return {}

    def generate_temperature_curve_data(self, provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
        """
        生成温度-指标曲线数据

        Args:
            provider: API 提供商
            model: 模型名称

        Returns:
            曲线数据字典，包含：
            - temperatures: 温度值数组
            - repeatability: 重复性曲线数据
            - perplexity: 困惑度曲线数据
            - topic_diversity: 主题分散度曲线数据
        """
        benchmark_data = self.load_benchmark_data(provider, model)

        if not benchmark_data:
            # 返回空数据占位
            return {
                "temperatures": self.temperature_values,
                "repeatability": {"x": [], "y": [], "name": "重复性", "type": "scatter"},
                "perplexity": {"x": [], "y": [], "name": "困惑度", "type": "scatter"},
                "topic_diversity": {"x": [], "y": [], "name": "主题分散度", "type": "scatter"},
                "metadata": {"provider": provider, "model": model, "empty": True}
            }

        temperatures = []
        repeatability_values = []
        perplexity_values = []
        topic_diversity_values = []

        for temp_str in benchmark_data.keys():
            try:
                temp = float(temp_str)
                temperatures.append(temp)
                results = benchmark_data[temp_str]

                # 提取重复性（平均相似度）
                if "repeatability" in results and results["repeatability"]:
                    repeatability_values.append(results["repeatability"].get("mean_similarity", 0))
                else:
                    repeatability_values.append(0)

                # 提取困惑度
                if "perplexity" in results and results["perplexity"]:
                    perplexity_values.append(results["perplexity"].get("perplexity", 0))
                else:
                    perplexity_values.append(0)

                # 提取主题分散度
                if "topic_diversity" in results and results["topic_diversity"]:
                    topic_diversity_values.append(results["topic_diversity"].get("diversity_score", 0))
                else:
                    topic_diversity_values.append(0)

            except (ValueError, TypeError):
                continue

        # 排序温度值
        sorted_indices = sorted(range(len(temperatures)), key=lambda i: temperatures[i])
        temperatures = [temperatures[i] for i in sorted_indices]
        repeatability_values = [repeatability_values[i] for i in sorted_indices]
        perplexity_values = [perplexity_values[i] for i in sorted_indices]
        topic_diversity_values = [topic_diversity_values[i] for i in sorted_indices]

        return {
            "temperatures": temperatures,
            "repeatability": {
                "x": temperatures,
                "y": repeatability_values,
                "name": "重复性",
                "type": "scatter",
                "mode": "lines+markers"
            },
            "perplexity": {
                "x": temperatures,
                "y": perplexity_values,
                "name": "困惑度",
                "type": "scatter",
                "mode": "lines+markers"
            },
            "topic_diversity": {
                "x": temperatures,
                "y": topic_diversity_values,
                "name": "主题分散度",
                "type": "scatter",
                "mode": "lines+markers"
            },
            "metadata": {
                "provider": provider,
                "model": model,
                "empty": False
            }
        }

    def generate_histogram_data(self, temperature: float, provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
        """
        生成指定温度下的直方图数据

        Args:
            temperature: 温度值
            provider: API 提供商
            model: 模型名称

        Returns:
            直方图数据
        """
        benchmark_data = self.load_benchmark_data(provider, model)
        temp_key = str(temperature)

        if not benchmark_data or temp_key not in benchmark_data:
            return {
                "temperature": temperature,
                "repeatability_histogram": {"x": [], "y": []},
                "perplexity_histogram": {"x": [], "y": []},
                "topic_diversity_histogram": {"x": [], "y": []}
            }

        results = benchmark_data[temp_key]

        # 解析重复性数据
        repeatability_data = results.get("repeatability", {})
        similarity_values = []

        # 如果有原始相似度数据
        if "similarity_values" in repeatability_data:
            similarity_values = repeatability_data["similarity_values"]
        elif "mean_similarity" in repeatability_data:
            # 仅有一个值，重复多次用于直方图
            mean_sim = repeatability_data["mean_similarity"]
            similarity_values = [mean_sim] * 10

        # 生成直方图
        if similarity_values:
            hist, bin_edges = self._compute_histogram(similarity_values, bins=10, range_val=(0, 1))
            repeatability_histogram = {
                "x": [(bin_edges[i] + bin_edges[i+1])/2 for i in range(len(hist))],
                "y": hist
            }
        else:
            repeatability_histogram = {"x": [], "y": []}

        # 解析困惑度数据
        perplexity_data = results.get("perplexity", {})
        perplexity_values = []

        if "logprobs" in perplexity_data:
            # 从 logprobs 计算每个 token 的困惑度贡献
            logprobs = perplexity_data["logprobs"]
            token_counts = [max(1, int(-lp * 10)) for lp in logprobs if lp < 0]
            if token_counts:
                perplexity_values = [sum(token_counts[:i+1])/(i+1) for i in range(min(len(token_counts), 20))]

        if perplexity_values:
            hist, bin_edges = self._compute_histogram(perplexity_values, bins=10, range_val=None)
            perplexity_histogram = {
                "x": [(bin_edges[i] + bin_edges[i+1])/2 for i in range(len(hist))],
                "y": hist
            }
        else:
            perplexity_histogram = {"x": [], "y": []}

        # 解析主题分散度数据
        topic_data = results.get("topic_diversity", {})
        diversity_values = []

        if "pairwise_distances" in topic_data:
            diversity_values = topic_data["pairwise_distances"]
        elif "diversity_score" in topic_data:
            score = topic_data["diversity_score"]
            diversity_values = [score] * 10

        if diversity_values:
            hist, bin_edges = self._compute_histogram(diversity_values, bins=10, range_val=(0, 1))
            topic_diversity_histogram = {
                "x": [(bin_edges[i] + bin_edges[i+1])/2 for i in range(len(hist))],
                "y": hist
            }
        else:
            topic_diversity_histogram = {"x": [], "y": []}

        return {
            "temperature": temperature,
            "repeatability_histogram": repeatability_histogram,
            "perplexity_histogram": perplexity_histogram,
            "topic_diversity_histogram": topic_diversity_histogram
        }

    def _compute_histogram(self, data: List[float], bins: int = 10, range_val: Optional[tuple] = None) -> tuple:
        """
        简单直方图计算（不依赖 numpy）

        Args:
            data: 数据列表
            bins: 分箱数量
            range_val: 值范围

        Returns:
            (histogram, bin_edges) 元组
        """
        if not data:
            return [], []

        if range_val is None:
            data_min = min(data)
            data_max = max(data)
        else:
            data_min, data_max = range_val

        if data_max == data_min:
            # 所有值相同
            return [len(data)], [data_min, data_max]

        # 计算每个箱的边界
        bin_width = (data_max - data_min) / bins
        bin_edges = [data_min + i * bin_width for i in range(bins + 1)]

        # 计算每个箱的计数
        hist = [0] * bins
        for value in data:
            for i in range(bins):
                if bin_edges[i] <= value < bin_edges[i + 1]:
                    hist[i] += 1
                    break
            else:
                # 处理最大值
                hist[-1] += 1

        return hist, bin_edges

    def generate_box_plot_data(self, provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
        """
        生成箱线图数据

        Args:
            provider: API 提供商
            model: 模型名称

        Returns:
            箱线图数据
        """
        benchmark_data = self.load_benchmark_data(provider, model)

        if not benchmark_data:
            return {
                "temperatures": self.temperature_values,
                "repeatability_boxes": [],
                "perplexity_boxes": [],
                "topic_diversity_boxes": []
            }

        temperatures = sorted(benchmark_data.keys(), key=lambda x: float(x))

        repeatability_boxes = []
        perplexity_boxes = []
        topic_diversity_boxes = []

        for temp in temperatures:
            results = benchmark_data[temp]

            # 重复性箱线图
            rep_data = results.get("repeatability", {})
            if "similarity_values" in rep_data:
                rep_values = rep_data["similarity_values"]
            elif "mean_similarity" in rep_data:
                # 没有原始数据，生成模拟值
                mean_sim = rep_data["mean_similarity"]
                rep_values = [max(0, min(1, mean_sim + (i - 5) * 0.1)) for i in range(11)]
            else:
                rep_values = []

            if rep_values:
                rep_box = self._compute_box_stats(rep_values)
                repeatability_boxes.append({
                    "x": temp,
                    "y": rep_box
                })

            # 困惑度箱线图
            perp_data = results.get("perplexity", {})
            if "logprobs" in perp_data:
                logprobs = perp_data["logprobs"]
                # 从 logprobs 生成困惑度值
                perp_values = [2 ** (-lp) for lp in logprobs[:20] if lp < 0]
            elif "perplexity" in perp_data:
                mean_perp = perp_data["perplexity"]
                perp_values = [mean_perp * (0.8 + 0.4 * i/10) for i in range(11)]
            else:
                perp_values = []

            if perp_values:
                perp_box = self._compute_box_stats(perp_values)
                perplexity_boxes.append({
                    "x": float(temp),
                    "y": perp_box
                })

            # 主题分散度箱线图
            div_data = results.get("topic_diversity", {})
            if "pairwise_distances" in div_data:
                div_values = div_data["pairwise_distances"]
            elif "diversity_score" in div_data:
                score = div_data["diversity_score"]
                div_values = [max(0, min(1, score + (i - 5) * 0.05)) for i in range(11)]
            else:
                div_values = []

            if div_values:
                div_box = self._compute_box_stats(div_values)
                topic_diversity_boxes.append({
                    "x": float(temp),
                    "y": div_box
                })

        return {
            "temperatures": [float(t) for t in temperatures],
            "repeatability_boxes": repeatability_boxes,
            "perplexity_boxes": perplexity_boxes,
            "topic_diversity_boxes": topic_diversity_boxes
        }

    def _compute_box_stats(self, data: List[float]) -> Dict[str, float]:
        """
        计算箱线图统计值

        Args:
            data: 数据列表

        Returns:
            {q1, median, q3, whisker_min, whisker_max} 字典
        """
        if not data:
            return {}

        sorted_data = sorted(data)
        n = len(sorted_data)

        # 计算四分位数
        def percentile(data: List[float], p: float) -> float:
            """计算百分位数"""
            if not data:
                return 0
            k = (len(data) - 1) * p / 100
            f = int(k)
            c = f + 1 if f + 1 < len(data) else f
            return data[f] + (data[c] - data[f]) * (k - f)

        q1 = percentile(sorted_data, 25)
        median = percentile(sorted_data, 50)
        q3 = percentile(sorted_data, 75)
        iqr = q3 - q1

        # 计算须
        whisker_min = sorted_data[0]
        whisker_max = sorted_data[-1]

        # 使用 1.5*IQR 规则
        lower_fence = q1 - 1.5 * iqr
        upper_fence = q3 + 1.5 * iqr

        for val in sorted_data:
            if val >= lower_fence:
                whisker_min = val
                break

        for val in reversed(sorted_data):
            if val <= upper_fence:
                whisker_max = val
                break

        return {
            "q1": q1,
            "median": median,
            "q3": q3,
            "whisker_min": whisker_min,
            "whisker_max": whisker_max
        }

    def generate_all_charts_data(self, provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
        """
        生成所有图表数据

        Args:
            provider: API 提供商
            model: 模型名称

        Returns:
            所有图表数据
        """
        return {
            "temperature_curve": self.generate_temperature_curve_data(provider, model),
            "box_plot": self.generate_box_plot_data(provider, model),
            "metadata": {
                "provider": provider,
                "model": model,
                "generated_at": __import__("datetime").datetime.now().isoformat()
            }
        }


# 全局实例
charts_generator = ChartsGenerator()


def get_charts_data(provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
    """
    便捷函数：获取图表数据

    Args:
        provider: API 提供商
        model: 模型名称

    Returns:
        图表数据
    """
    return charts_generator.generate_all_charts_data(provider, model)


def get_temperature_curve(provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
    """
    便捷函数：获取温度曲线数据

    Args:
        provider: API 提供商
        model: 模型名称

    Returns:
        温度曲线数据
    """
    return charts_generator.generate_temperature_curve_data(provider, model)


def get_box_plot_data(provider: Optional[str] = None, model: Optional[str] = None) -> Dict[str, Any]:
    """
    便捷函数：获取箱线图数据

    Args:
        provider: API 提供商
        model: 模型名称

    Returns:
        箱线图数据
    """
    return charts_generator.generate_box_plot_data(provider, model)
