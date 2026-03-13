# Statistics module for Model Thermometer
# 计算 LLM 输出的统计特征：重复性、困惑度、主题分散度

from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import math

from .api_clients import APIResponse


@dataclass
class RepeatabilityResult:
    """重复性计算结果"""
    mean_similarity: float
    min_similarity: float
    max_similarity: float
    std_similarity: float
    response_texts: List[str]


@dataclass
class PerplexityResult:
    """困惑度计算结果"""
    perplexity: float
    avg_logprob: float
    token_count: int
    logprobs: List[float]


@dataclass
class TopicDiversityResult:
    """主题分散度计算结果"""
    diversity_score: float
    mean_pairwise_distance: float
    cluster_centers: Optional[List[List[float]]] = None


class RepeatabilityCalculator:
    """重复性计算器 - 使用 Sentence-BERT 计算输出相似度"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        初始化重复性计算器

        Args:
            model_name: Sentence-BERT 模型名称
        """
        self.model_name = model_name
        self._model = None
        self._model_loaded = False

    def _load_model(self):
        """延迟加载 Sentence-BERT 模型"""
        if not self._model_loaded:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._model_loaded = True

    def calculate_similarity(self, text1: str, text2: str) -> float:
        """
        计算两段文本的余弦相似度

        Args:
            text1: 第一段文本
            text2: 第二段文本

        Returns:
            余弦相似度（0-1）
        """
        self._load_model()
        embeddings = self._model.encode([text1, text2])
        from sklearn.metrics.pairwise import cosine_similarity
        similarity = cosine_similarity([embeddings[0]], [embeddings[1]])[0][0]
        # 将可能的负值截断到 [0, 1]
        return max(0.0, min(1.0, float(similarity)))

    def calculate_repeatability(
        self,
        responses: List[APIResponse],
        use_content_only: bool = True
    ) -> RepeatabilityResult:
        """
        计算多次调用的重复性指标

        Args:
            responses: 多次调用的 APIResponse 列表
            use_content_only: 是否仅使用纯文本内容（去除额外格式）

        Returns:
            RepeatabilityResult 包含平均相似度等指标
        """
        if len(responses) < 2:
            raise ValueError("至少需要 2 个响应才能计算重复性")

        # 提取文本内容
        texts = []
        for resp in responses:
            if use_content_only:
                text = resp.text.strip()
            else:
                text = resp.text
            texts.append(text)

        # 计算所有成对相似度
        similarities = []
        n = len(texts)
        for i in range(n):
            for j in range(i + 1, n):
                sim = self.calculate_similarity(texts[i], texts[j])
                similarities.append(sim)

        # 计算统计指标
        import numpy as np
        sim_array = np.array(similarities)
        mean_sim = float(sim_array.mean())
        min_sim = float(sim_array.min())
        max_sim = float(sim_array.max())
        std_sim = float(sim_array.std())

        return RepeatabilityResult(
            mean_similarity=mean_sim,
            min_similarity=min_sim,
            max_similarity=max_sim,
            std_similarity=std_sim,
            response_texts=texts
        )


class PerplexityCalculator:
    """困惑度计算器 - 基于 logprobs 计算困惑度"""

    def calculate_perplexity_from_logprobs(
        self,
        logprobs: List[Dict[str, Any]]
    ) -> PerplexityResult:
        """
        从 API 返回的 logprobs 计算困惑度

        公式: perplexity = exp(-avg(logprob))

        Args:
            logprobs: API 返回的 logprobs 列表，
                      每个元素包含 "token", "logprob", "top_logprobs"

        Returns:
            PerplexityResult 包含困惑度和相关指标
        """
        if not logprobs:
            raise ValueError("logprobs 列表为空")

        # 提取所有 token 的 logprob
        token_logprobs = []
        for item in logprobs:
            if "logprob" in item:
                token_logprobs.append(item["logprob"])

        if not token_logprobs:
            raise ValueError("logprobs 中没有找到 logprob 数据")

        # 计算平均 logprob
        avg_logprob = sum(token_logprobs) / len(token_logprobs)

        # 计算困惑度: perplexity = exp(-avg(logprob))
        # 限制 avg_logprob 范围以避免数值溢出
        avg_logprob_clipped = max(-100, min(0, avg_logprob))
        perplexity = math.exp(-avg_logprob_clipped)

        return PerplexityResult(
            perplexity=perplexity,
            avg_logprob=avg_logprob,
            token_count=len(token_logprobs),
            logprobs=token_logprobs
        )

    def calculate_perplexity_from_response(
        self,
        response: APIResponse
    ) -> Optional[PerplexityResult]:
        """
        从 APIResponse 直接计算困惑度

        Args:
            response: APIResponse 对象

        Returns:
            PerplexityResult，如果 response 中没有 logprobs 则返回 None
        """
        if not response.logprobs:
            return None

        return self.calculate_perplexity_from_logprobs(response.logprobs)


class TopicDiversityCalculator:
    """主题分散度计算器 - 评估多次输出的主题分散程度"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        初始化主题分散度计算器

        Args:
            model_name: Sentence-BERT 模型名称
        """
        self.model_name = model_name
        self._model = None
        self._model_loaded = False

    def calculate_topic_diversity(
        self,
        responses: List[APIResponse],
        normalize: bool = True
    ) -> TopicDiversityResult:
        """
        计算多次输出的主题分散度

        使用 Sentence-BERT 嵌入计算输出之间的平均距离
        距离越大，主题分散度越高

        Args:
            responses: 多次调用的 APIResponse 列表
            normalize: 是否将分数归一化到 [0, 1]

        Returns:
            TopicDiversityResult 包含分散度分数
        """
        if len(responses) < 2:
            raise ValueError("至少需要 2 个响应才能计算主题分散度")

        # 加载模型
        self._load_model()

        # 提取文本并获取嵌入
        texts = [resp.text.strip() for resp in responses]
        embeddings = self._model.encode(texts)

        # 计算成对余弦距离
        from sklearn.metrics.pairwise import cosine_distances
        distances = cosine_distances(embeddings)

        # 提取上三角的距离（排除对角线）
        n = len(distances)
        pairwise_distances = []
        for i in range(n):
            for j in range(i + 1, n):
                pairwise_distances.append(distances[i][j])

        # 计算平均余弦距离
        mean_distance = sum(pairwise_distances) / len(pairwise_distances)

        # 转换为分散度分数（距离越大，分散度越高）
        # 余弦距离范围 [-1, 1]，通常 [0, 2]（取决于实现）
        if normalize:
            # 归一化到 [0, 1]
            # 平均余弦距离通常在 [0, 1] 之间
            diversity_score = max(0.0, min(1.0, mean_distance))
        else:
            diversity_score = mean_distance

        return TopicDiversityResult(
            diversity_score=diversity_score,
            mean_pairwise_distance=float(mean_distance),
            cluster_centers=None  # 可选：后续实现聚类
        )

    def _load_model(self):
        """延迟加载 Sentence-BERT 模型"""
        if not self._model_loaded:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._model_loaded = True


@dataclass
class ClusteringResult:
    """输出聚类结果"""
    cluster_labels: List[int]
    n_clusters: int
    cluster_sizes: List[int]
    cluster_centers: List[List[float]]
    outputs_by_cluster: Dict[int, List[str]]


class OutputClusterer:
    """输出聚类器 - 将相似的 LLM 输出分组"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        初始化输出聚类器

        Args:
            model_name: Sentence-BERT 模型名称
        """
        self.model_name = model_name
        self._model = None
        self._model_loaded = False

    def _load_model(self):
        """延迟加载 Sentence-BERT 模型"""
        if not self._model_loaded:
            from sentence_transformers import SentenceTransformer
            self._model = SentenceTransformer(self.model_name)
            self._model_loaded = True

    def cluster_outputs(
        self,
        responses: List[APIResponse],
        n_clusters: Optional[int] = None,
        method: str = "kmeans",
        threshold: float = 0.5
    ) -> ClusteringResult:
        """
        将相似的输出聚类

        Args:
            responses: LLM 输出响应列表
            n_clusters: 聚类数量（None 表示自动确定）
            method: 聚类方法 ("kmeans" 或 "hierarchical")
            threshold: 余弦相似度阈值（用于层次聚类）

        Returns:
            ClusteringResult 包含聚类标签和结果
        """
        if len(responses) < 2:
            raise ValueError("至少需要 2 个响应才能进行聚类")

        # 提取文本
        texts = [resp.text.strip() for resp in responses]
        n_samples = len(texts)

        # 加载模型并获取嵌入
        self._load_model()
        embeddings = self._model.encode(texts)

        # 选择聚类方法
        if method == "kmeans":
            cluster_labels, n_clusters_final, cluster_centers = self._kmeans_clustering(
                embeddings, n_clusters
            )
        elif method == "hierarchical":
            cluster_labels, n_clusters_final, cluster_centers = self._hierarchical_clustering(
                embeddings, threshold
            )
        else:
            raise ValueError(f"不支持的聚类方法: {method}")

        # 计算每个簇的大小
        cluster_sizes = [cluster_labels.count(i) for i in range(n_clusters_final)]

        # 按簇组织输出
        outputs_by_cluster = {}
        for i, label in enumerate(cluster_labels):
            if label not in outputs_by_cluster:
                outputs_by_cluster[label] = []
            outputs_by_cluster[label].append(texts[i])

        return ClusteringResult(
            cluster_labels=cluster_labels,
            n_clusters=n_clusters_final,
            cluster_sizes=cluster_sizes,
            cluster_centers=[center.tolist() for center in cluster_centers],
            outputs_by_cluster=outputs_by_cluster
        )

    def _kmeans_clustering(
        self,
        embeddings,
        n_clusters: Optional[int]
    ) -> tuple:
        """使用 K-Means 进行聚类"""
        from sklearn.cluster import KMeans

        # 自动确定聚类数量（如果未指定）
        if n_clusters is None:
            n_clusters = min(len(embeddings), max(2, len(embeddings) // 3))

        # K-Means 聚类
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(embeddings)

        return labels.tolist(), n_clusters, kmeans.cluster_centers_

    def _hierarchical_clustering(
        self,
        embeddings,
        threshold: float
    ) -> tuple:
        """使用层次聚类（基于阈值）"""
        from sklearn.cluster import AgglomerativeClustering
        from sklearn.metrics.pairwise import cosine_distances

        # 计算距离矩阵
        dist_matrix = cosine_distances(embeddings)

        # 使用 AgglomerativeClustering（n_clusters=None 时基于 distance_threshold）
        clustering = AgglomerativeClustering(
            n_clusters=None,
            metric='cosine',
            linkage='average',
            distance_threshold=1 - threshold  # 转换为距离阈值
        )
        labels = clustering.fit_predict(dist_matrix)

        n_clusters = len(set(labels))

        # 计算每个簇的中心
        cluster_centers = []
        for cluster_id in range(n_clusters):
            mask = labels == cluster_id
            if mask.any():
                cluster_center = embeddings[mask].mean(axis=0)
                cluster_centers.append(cluster_center)

        return labels.tolist(), n_clusters, cluster_centers


# 便捷函数
def calculate_repeatability(
    responses: List[APIResponse],
    use_content_only: bool = True
) -> RepeatabilityResult:
    """便捷函数：计算重复性"""
    calculator = RepeatabilityCalculator()
    return calculator.calculate_repeatability(responses, use_content_only)


def calculate_perplexity(
    logprobs: List[Dict[str, Any]]
) -> PerplexityResult:
    """便捷函数：计算困惑度"""
    calculator = PerplexityCalculator()
    return calculator.calculate_perplexity_from_logprobs(logprobs)


def calculate_topic_diversity(
    responses: List[APIResponse],
    normalize: bool = True
) -> TopicDiversityResult:
    """便捷函数：计算主题分散度"""
    calculator = TopicDiversityCalculator()
    return calculator.calculate_topic_diversity(responses, normalize)


def cluster_outputs(
    responses: List[APIResponse],
    n_clusters: Optional[int] = None,
    method: str = "kmeans",
    threshold: float = 0.5
) -> ClusteringResult:
    """便捷函数：对输出进行聚类"""
    clusterer = OutputClusterer()
    return clusterer.cluster_outputs(responses, n_clusters, method, threshold)
