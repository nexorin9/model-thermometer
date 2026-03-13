# Core modules
"""
核心模块 - LLM 温度统计分析功能

提供以下功能：
- 配置管理 (config): API 提供商配置和密钥管理
- API 客户端 (api_clients): OpenAI/Claude/HuggingFace API 封装
- 统计计算 (statistics): 重复性、困惑度、主题分散度计算
- 性能优化 (cache): 缓存机制、并行化、大文本优化

模块结构:
    config.py        - 配置管理和 API key 加载
    api_clients.py   - 多平台 LLM API 客户端（含并行化支持）
    statistics.py    - 输出统计特征计算
    cache.py         - 缓存和性能优化
"""

__version__ = "0.1.0"
from .config import Config, load_config, get_api_provider, validate_provider
from .api_clients import (
    APIProvider,
    APIResponse,
    BaseClient,
    OpenAIClient,
    AnthropicClient,
    HuggingFaceClient,
    OllamaClient,
    get_client,
    Clients,
    batch_call,
    batch_call_async,
    chunked_iterable,
    optimize_large_text,
    clear_cache,
    get_cache_stats,
)
from .statistics import (
    RepeatabilityResult,
    PerplexityResult,
    TopicDiversityResult,
    RepeatabilityCalculator,
    PerplexityCalculator,
    TopicDiversityCalculator,
    calculate_repeatability,
    calculate_perplexity,
    calculate_topic_diversity,
)
from .cache import (
    get_cache,
    clear_cache as clear_cache_module,
    cache_result,
)

__all__ = [
    "Config",
    "load_config",
    "get_api_provider",
    "validate_provider",
    "APIProvider",
    "APIResponse",
    "BaseClient",
    "OpenAIClient",
    "AnthropicClient",
    "HuggingFaceClient",
    "OllamaClient",
    "get_client",
    "Clients",
    "batch_call",
    "batch_call_async",
    "chunked_iterable",
    "optimize_large_text",
    "clear_cache",
    "get_cache_stats",
    "RepeatabilityResult",
    "PerplexityResult",
    "TopicDiversityResult",
    "RepeatabilityCalculator",
    "PerplexityCalculator",
    "TopicDiversityCalculator",
    "calculate_repeatability",
    "calculate_perplexity",
    "calculate_topic_diversity",
    "get_cache",
    "clear_cache_module",
    "cache_result",
]