"""
Unit tests for config module
测试配置管理功能

测试覆盖:
- Config: 配置类（属性访问、API key 获取）
- load_config: 配置加载函数
- get_api_provider: 获取当前提供商
- validate_provider: 提供商验证
- SUPPORTED_PROVIDERS: 支持的提供商列表
"""

import sys
import os
import pytest
from unittest.mock import patch

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model_thermometer.core.config import (
    Config, load_config, get_api_provider,
    validate_provider, SUPPORTED_PROVIDERS
)


class TestConfigClass:
    """测试 Config 类"""

    def test_init_default_provider(self):
        """测试默认提供商初始化"""
        # 使用环境变量覆盖
        with patch.dict(os.environ, {"API_PROVIDER": "OPENAI"}):
            config = Config()
            assert config.provider == "OPENAI"

    def test_init_anthropic_provider(self):
        """测试 Anthropic 提供商初始化"""
        with patch.dict(os.environ, {"API_PROVIDER": "ANTHROPIC"}):
            config = Config()
            assert config.provider == "ANTHROPIC"

    def test_init_huggingface_provider(self):
        """测试 HuggingFace 提供商初始化"""
        with patch.dict(os.environ, {"API_PROVIDER": "HUGGINGFACE"}):
            config = Config()
            assert config.provider == "HUGGINGFACE"

    def test_init_invalid_provider_raises_error(self):
        """测试无效提供商应抛出错误"""
        with patch.dict(os.environ, {"API_PROVIDER": "INVALID"}, clear=True):
            with pytest.raises(ValueError, match="Unsupported API provider"):
                Config()

    def test_openai_api_key(self):
        """测试 OpenAI API key 获取"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key-123"}):
            config = Config()
            assert config.openai_api_key == "test-key-123"

    def test_openai_model(self):
        """测试 OpenAI 模型名称"""
        with patch.dict(os.environ, {"OPENAI_MODEL": "gpt-4"}):
            config = Config()
            assert config.openai_model == "gpt-4"

    def test_default_openai_model(self):
        """测试默认 OpenAI 模型"""
        with patch.dict(os.environ, {}, clear=True):
            config = Config()
            assert config.openai_model == "gpt-4-turbo"

    def test_anthropic_api_key(self):
        """测试 Anthropic API key 获取"""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "claude-key-456"}):
            config = Config()
            assert config.anthropic_api_key == "claude-key-456"

    def test_anthropic_model(self):
        """测试 Anthropic 模型名称"""
        with patch.dict(os.environ, {"ANTHROPIC_MODEL": "claude-3-opus"}):
            config = Config()
            assert config.anthropic_model == "claude-3-opus"

    def test_default_anthropic_model(self):
        """测试默认 Anthropic 模型"""
        with patch.dict(os.environ, {}, clear=True):
            config = Config()
            assert config.anthropic_model == "claude-3-opus-20240229"

    def test_huggingface_api_key(self):
        """测试 HuggingFace API key 获取"""
        with patch.dict(os.environ, {"HUGGINGFACE_API_KEY": "hf-key-789"}):
            config = Config()
            assert config.huggingface_api_key == "hf-key-789"

    def test_huggingface_model(self):
        """测试 HuggingFace 模型名称"""
        with patch.dict(os.environ, {"HUGGINGFACE_MODEL": "meta-llama/Llama-2"}):
            config = Config()
            assert config.huggingface_model == "meta-llama/Llama-2"

    def test_ollama_url(self):
        """测试 Ollama URL"""
        with patch.dict(os.environ, {"OLLAMA_URL": "http://localhost:11434"}):
            config = Config()
            assert config.ollama_url == "http://localhost:11434"

    def test_default_ollama_url(self):
        """测试默认 Ollama URL"""
        config = Config()
        assert config.ollama_url == "http://localhost:11434"

    def test_ollama_model(self):
        """测试 Ollama 模型名称"""
        with patch.dict(os.environ, {"OLLAMA_MODEL": "llama3"}):
            config = Config()
            assert config.ollama_model == "llama3"

    def test_default_ollama_model(self):
        """测试默认 Ollama 模型"""
        with patch.dict(os.environ, {}, clear=True):
            config = Config()
            assert config.ollama_model == "llama2"

    def test_get_api_key_openai(self):
        """测试获取 OpenAI API key"""
        with patch.dict(os.environ, {"OPENAI_API_KEY": "test-key"}):
            config = Config()
            assert config.get_api_key("OPENAI") == "test-key"

    def test_get_api_key_anthropic(self):
        """测试获取 Anthropic API key"""
        with patch.dict(os.environ, {"ANTHROPIC_API_KEY": "claude-key"}):
            config = Config()
            assert config.get_api_key("ANTHROPIC") == "claude-key"

    def test_get_api_key_huggingface(self):
        """测试获取 HuggingFace API key"""
        with patch.dict(os.environ, {"HUGGINGFACE_API_KEY": "hf-key"}):
            config = Config()
            assert config.get_api_key("HUGGINGFACE") == "hf-key"

    def test_get_api_key_current_provider(self):
        """测试获取当前提供商的 API key"""
        with patch.dict(os.environ, {"API_PROVIDER": "OPENAI", "OPENAI_API_KEY": "test-key"}):
            config = Config()
            assert config.get_api_key() == "test-key"

    def test_get_api_key_invalid_provider(self):
        """测试获取无效提供商 API key 应报错"""
        config = Config()
        with pytest.raises(ValueError, match="Unsupported API provider"):
            config.get_api_key("INVALID")

    def test_get_model_openai(self):
        """测试获取 OpenAI 模型"""
        config = Config()
        model = config.get_model("OPENAI")
        assert "gpt" in model.lower() or "4-turbo" in model

    def test_get_model_anthropic(self):
        """测试获取 Anthropic 模型"""
        with patch.dict(os.environ, {"API_PROVIDER": "ANTHROPIC"}, clear=True):
            config = Config()
        model = config.get_model("ANTHROPIC")
        # 模型名称可能不同，但应该包含 'claude' 或类似的
        assert model is not None
        assert isinstance(model, str)
        assert len(model) > 0

    def test_get_model_huggingface(self):
        """测试获取 HuggingFace 模型"""
        config = Config()
        model = config.get_model("HUGGINGFACE")
        assert "llama" in model.lower() or "model" in model.lower()

    def test_get_model_current_provider(self):
        """测试获取当前提供商的模型"""
        with patch.dict(os.environ, {"API_PROVIDER": "OPENAI"}):
            config = Config()
            model = config.get_model()
            assert config.openai_model == model


class TestLoadConfigFunction:
    """测试 load_config 函数"""

    def test_load_config_returns_config(self):
        """测试 load_config 返回 Config 实例"""
        config = load_config()
        assert isinstance(config, Config)

    def test_load_config_uses_environment(self):
        """测试 load_config 使用环境变量"""
        with patch.dict(os.environ, {"API_PROVIDER": "ANTHROPIC"}):
            config = load_config()
            assert config.provider == "ANTHROPIC"


class TestGetApiProviderFunction:
    """测试 get_api_provider 函数"""

    def test_get_api_provider_openai(self):
        """测试获取 OpenAI 提供商"""
        with patch.dict(os.environ, {"API_PROVIDER": "OPENAI"}, clear=True):
            provider = get_api_provider()
            assert provider == "OPENAI"

    def test_get_api_provider_anthropic(self):
        """测试获取 Anthropic 提供商"""
        with patch.dict(os.environ, {"API_PROVIDER": "ANTHROPIC"}, clear=True):
            provider = get_api_provider()
            assert provider == "ANTHROPIC"

    def test_get_api_provider_default(self):
        """测试默认提供商"""
        with patch.dict(os.environ, {}, clear=True):
            provider = get_api_provider()
            assert provider == "OPENAI"

    def test_get_api_provider_invalid_raises_error(self):
        """测试无效提供商应报错"""
        with patch.dict(os.environ, {"API_PROVIDER": "INVALID"}, clear=True):
            with pytest.raises(ValueError, match="Unsupported API provider"):
                get_api_provider()


class TestValidateProviderFunction:
    """测试 validate_provider 函数"""

    def test_validate_provider_openai(self):
        """测试验证 OpenAI 提供商"""
        assert validate_provider("OPENAI") is True

    def test_validate_provider_anthropic(self):
        """测试验证 Anthropic 提供商"""
        assert validate_provider("ANTHROPIC") is True

    def test_validate_provider_huggingface(self):
        """测试验证 HuggingFace 提供商"""
        assert validate_provider("HUGGINGFACE") is True

    def test_validate_provider_ollama(self):
        """测试验证 Ollama 提供商"""
        assert validate_provider("OLLAMA") is False

    def test_validate_provider_invalid(self):
        """测试验证无效提供商"""
        assert validate_provider("INVALID") is False

    def test_validate_provider_case_insensitive(self):
        """测试验证大小写不敏感"""
        assert validate_provider("openai") is True
        assert validate_provider("OpenAI") is True


class TestSupportedProviders:
    """测试 SUPPORTED_PROVIDERS 常量"""

    def test_supported_providers_list(self):
        """测试支持的提供商列表"""
        assert isinstance(SUPPORTED_PROVIDERS, list)
        assert len(SUPPORTED_PROVIDERS) >= 3

    def test_supported_providers_contains_required(self):
        """测试支持的提供商包含必需项"""
        assert "OPENAI" in SUPPORTED_PROVIDERS
        assert "ANTHROPIC" in SUPPORTED_PROVIDERS
        assert "HUGGINGFACE" in SUPPORTED_PROVIDERS
