# Config module for Model Thermometer
# 支持从环境变量读取 API key，支持切换 OpenAI/Claude/HuggingFace API

import os
from typing import Optional
from dotenv import load_dotenv

# 加载环境变量
load_dotenv()

# API 提供商类型
APIProvider = str

# 支持的提供商
SUPPORTED_PROVIDERS = ["OPENAI", "ANTHROPIC", "HUGGINGFACE"]


class Config:
    """模型温度仪表盘配置管理器"""

    def __init__(self):
        self._provider: Optional[str] = None
        self._load_config()

    def _load_config(self):
        """从环境变量加载配置"""
        # 获取 API 提供商，默认为 OpenAI
        self._provider = os.getenv("API_PROVIDER", "OPENAI").upper()

        # 验证提供商
        if self._provider not in SUPPORTED_PROVIDERS:
            raise ValueError(
                f"Unsupported API provider: {self._provider}. "
                f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}"
            )

    @property
    def provider(self) -> str:
        """返回当前配置的 API 提供商"""
        return self._provider

    @property
    def openai_api_key(self) -> Optional[str]:
        """返回 OpenAI API key"""
        return os.getenv("OPENAI_API_KEY")

    @property
    def openai_model(self) -> str:
        """返回 OpenAI 模型名称"""
        return os.getenv("OPENAI_MODEL", "gpt-4-turbo")

    @property
    def anthropic_api_key(self) -> Optional[str]:
        """返回 Anthropic API key"""
        return os.getenv("ANTHROPIC_API_KEY")

    @property
    def anthropic_model(self) -> str:
        """返回 Anthropic 模型名称"""
        return os.getenv("ANTHROPIC_MODEL", "claude-3-opus-20240229")

    @property
    def huggingface_api_key(self) -> Optional[str]:
        """返回 HuggingFace API key"""
        return os.getenv("HUGGINGFACE_API_KEY")

    @property
    def huggingface_model(self) -> str:
        """返回 HuggingFace 模型名称"""
        return os.getenv("HUGGINGFACE_MODEL", "meta-llama/Llama-2-70b-chat-hf")

    @property
    def ollama_url(self) -> str:
        """返回 Ollama 本地模型 URL"""
        return os.getenv("OLLAMA_URL", "http://localhost:11434")

    @property
    def ollama_model(self) -> str:
        """返回 Ollama 模型名称"""
        return os.getenv("OLLAMA_MODEL", "llama2")

    def get_api_key(self, provider: Optional[str] = None) -> Optional[str]:
        """获取指定提供商的 API key

        Args:
            provider: API 提供商名称，如果为 None 则使用当前配置的提供商

        Returns:
            API key 字符串，如果未配置则返回 None
        """
        if provider is None:
            provider = self._provider

        provider = provider.upper()

        if provider == "OPENAI":
            return self.openai_api_key
        elif provider == "ANTHROPIC":
            return self.anthropic_api_key
        elif provider == "HUGGINGFACE":
            return self.huggingface_api_key
        else:
            raise ValueError(f"Unsupported API provider: {provider}")

    def get_model(self, provider: Optional[str] = None) -> str:
        """获取指定提供商的模型名称

        Args:
            provider: API 提供商名称，如果为 None 则使用当前配置的提供商

        Returns:
            模型名称字符串
        """
        if provider is None:
            provider = self._provider

        provider = provider.upper()

        if provider == "OPENAI":
            return self.openai_model
        elif provider == "ANTHROPIC":
            return self.anthropic_model
        elif provider == "HUGGINGFACE":
            return self.huggingface_model
        else:
            raise ValueError(f"Unsupported API provider: {provider}")


def load_config() -> Config:
    """从环境变量加载配置并返回 Config 实例

    Returns:
        Config 实例

    Raises:
        ValueError: 当 API 提供商不支持时
    """
    return Config()


def get_api_provider() -> str:
    """获取当前配置的 API 提供商

    Returns:
        API 提供商名称（大写）
    """
    provider = os.getenv("API_PROVIDER", "OPENAI").upper()
    if provider not in SUPPORTED_PROVIDERS:
        raise ValueError(
            f"Unsupported API provider: {provider}. "
            f"Supported providers: {', '.join(SUPPORTED_PROVIDERS)}"
        )
    return provider


def validate_provider(provider: str) -> bool:
    """验证 API 提供商是否受支持

    Args:
        provider: API 提供商名称

    Returns:
        如果提供商受支持返回 True，否则返回 False
    """
    return provider.upper() in SUPPORTED_PROVIDERS
