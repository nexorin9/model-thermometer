# API Clients module for Model Thermometer
# 实现 OpenAI/Claude/HuggingFace API 客户端

import os
import time
import random
import asyncio
from typing import Optional, List, Dict, Any, Callable
from dataclasses import dataclass
from enum import Enum
from concurrent.futures import ThreadPoolExecutor, as_completed
from itertools import islice

import openai
from anthropic import Anthropic

from .config import Config, load_config
from .cache import get_cache, cache_result


class APIProvider(Enum):
    """API 提供商枚举"""
    OPENAI = "OPENAI"
    ANTHROPIC = "ANTHROPIC"
    HUGGINGFACE = "HUGGINGFACE"


@dataclass
class APIResponse:
    """API 响应数据类"""
    text: str
    logprobs: Optional[List[Dict[str, Any]]] = None
    prompt_tokens: int = 0
    completion_tokens: int = 0
    model: str = ""


class BaseClient:
    """API 客户端基类"""

    def __init__(self, config: Config):
        self.config = config
        self.max_retries = 3
        self.base_delay = 1.0
        self.cache = get_cache()  # 添加缓存支持

    def _retry(self, func, *args, **kwargs):
        """重试装饰器，处理临时性错误"""
        last_exception = None
        for attempt in range(self.max_retries):
            try:
                return func(*args, **kwargs)
            except Exception as e:
                last_exception = e
                if attempt < self.max_retries - 1:
                    delay = self.base_delay * (2 ** attempt) + random.uniform(0, 0.5)
                    time.sleep(delay)
        raise last_exception

    def _try_cache(
        self,
        prompt: str,
        temperature: float,
        provider: str,
        model: str
    ) -> Optional[Dict[str, Any]]:
        """
        尝试从缓存获取结果

        Args:
            prompt: 输入 prompt
            temperature: 温度值
            provider: API 提供商
            model: 模型名称

        Returns:
            缓存的 APIResponse 字典，如果没有缓存则返回 None
        """
        return self.cache.get(prompt, temperature, provider, model)


class OpenAIClient(BaseClient):
    """OpenAI API 客户端"""

    def __init__(self, config: Optional[Config] = None):
        super().__init__(config or load_config())
        self.api_key = self.config.openai_api_key
        self.model = self.config.openai_model

        if not self.api_key:
            raise ValueError("OpenAI API key not found. Please set OPENAI_API_KEY in environment.")

        self.client = openai.OpenAI(api_key=self.api_key)

    def call(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        top_logprobs: Optional[int] = None
    ) -> APIResponse:
        """调用 OpenAI API 获取文本和 logprobs

        Args:
            prompt: 输入 prompt
            temperature: 温度参数 (0-2.0)
            max_tokens: 最大生成 token 数
            top_logprobs: 返回的 logprob 数量

        Returns:
            APIResponse 对象包含文本和 logprobs
        """
        if not (0.0 <= temperature <= 2.0):
            raise ValueError(f"Temperature must be between 0.0 and 2.0, got {temperature}")

        kwargs = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            "temperature": temperature,
            "logprobs": top_logprobs is not None,
            "top_logprobs": top_logprobs if top_logprobs is not None else 0,
        }

        if max_tokens:
            kwargs["max_tokens"] = max_tokens

        def _make_request():
            response = self.client.chat.completions.create(**kwargs)
            return response

        response = self._retry(_make_request)

        # 提取文本
        text = response.choices[0].message.content

        # 提取 logprobs
        logprobs = None
        if response.choices and response.choices[0].logprobs:
            logprobs_content = response.choices[0].logprobs.content
            if logprobs_content:
                logprobs = [
                    {
                        "token": item.token,
                        "logprob": item.logprob,
                        "top_logprobs": [
                            {"token": t.token, "logprob": t.logprob}
                            for t in item.top_logprobs
                        ] if hasattr(item, 'top_logprobs') and item.top_logprobs else []
                    }
                    for item in logprobs_content
                ]

        # 提取 token 使用情况
        prompt_tokens = response.usage.prompt_tokens if hasattr(response, 'usage') else 0
        completion_tokens = response.usage.completion_tokens if hasattr(response, 'usage') else 0

        # 存储到缓存（仅当 token 信息可用时）
        if prompt_tokens > 0 or completion_tokens > 0:
            try:
                self.cache.set(
                    prompt=prompt,
                    temperature=temperature,
                    provider="OPENAI",
                    model=self.model,
                    text=text,
                    logprobs=logprobs,
                    prompt_tokens=prompt_tokens,
                    completion_tokens=completion_tokens
                )
            except Exception:
                # 缓存失败不影响主功能
                pass

        return APIResponse(
            text=text,
            logprobs=logprobs,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=self.model
        )

    def get_embedding(self, text: str) -> List[float]:
        """获取文本的嵌入向量

        Args:
            text: 输入文本

        Returns:
            嵌入向量列表
        """
        response = self.client.embeddings.create(
            model="text-embedding-3-small",
            input=text
        )
        return response.data[0].embedding


class AnthropicClient(BaseClient):
    """Anthropic (Claude) API 客户端"""

    def __init__(self, config: Optional[Config] = None):
        super().__init__(config or load_config())
        self.api_key = self.config.anthropic_api_key
        self.model = self.config.anthropic_model

        if not self.api_key:
            raise ValueError("Anthropic API key not found. Please set ANTHROPIC_API_KEY in environment.")

        self.client = Anthropic(api_key=self.api_key)

    def call(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = 1024,
        top_logprobs: Optional[int] = None
    ) -> APIResponse:
        """调用 Anthropic API 获取文本

        Args:
            prompt: 输入 prompt
            temperature: 温度参数 (0-1.0 for Claude)
            max_tokens: 最大生成 token 数
            top_logprobs: 注意 - Claude 不直接返回 logprobs

        Returns:
            APIResponse 对象（logprobs 始终为 None，因为 Claude API 不支持）
        """
        if not (0.0 <= temperature <= 1.0):
            raise ValueError(f"Claude temperature must be between 0.0 and 1.0, got {temperature}")

        # Claude 使用 system prompt 和 user messages
        response = self.client.messages.create(
            model=self.model,
            max_tokens=max_tokens or 1024,
            temperature=temperature,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ]
        )

        # 提取文本
        text = response.content[0].text if response.content else ""

        # 注意：Anthropic API 不返回 logprobs
        # 所以 logprobs 始终为 None

        return APIResponse(
            text=text,
            logprobs=None,  # Claude API 不支持 logprobs
            prompt_tokens=0,  # Claude API 不返回 token 数量
            completion_tokens=0,
            model=self.model
        )


class HuggingFaceClient(BaseClient):
    """HuggingFace API 客户端"""

    def __init__(self, config: Optional[Config] = None):
        super().__init__(config or load_config())
        self.api_key = self.config.huggingface_api_key
        self.model = self.config.huggingface_model

        if not self.api_key:
            raise ValueError("HuggingFace API key not found. Please set HUGGINGFACE_API_KEY in environment.")

        from huggingface_hub import InferenceClient
        self.client = InferenceClient(
            model=self.model,
            token=self.api_key
        )

    def call(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        top_logprobs: Optional[int] = None
    ) -> APIResponse:
        """调用 HuggingFace API 获取文本

        Args:
            prompt: 输入 prompt
            temperature: 温度参数 (0-2.0)
            max_tokens: 最大生成 token 数
            top_logprobs: 注意 - HuggingFace API 不直接返回 logprobs

        Returns:
            APIResponse 对象
        """
        if not (0.0 <= temperature <= 2.0):
            raise ValueError(f"Temperature must be between 0.0 and 2.0, got {temperature}")

        try:
            response = self.client.text_generation(
                prompt=prompt,
                temperature=temperature,
                max_new_tokens=max_tokens or 512,
                return_full_text=False,
                details=True  # 获取生成详情
            )

            # 提取文本
            text = response.generated_text if hasattr(response, 'generated_text') else str(response)

            return APIResponse(
                text=text,
                logprobs=None,  # HuggingFace API 不直接返回 logprobs
                prompt_tokens=0,
                completion_tokens=0,
                model=self.model
            )

        except Exception as e:
            raise RuntimeError(f"HuggingFace API error: {e}")


class OllamaClient(BaseClient):
    """Ollama 本地模型客户端"""

    def __init__(self, config: Optional[Config] = None):
        super().__init__(config or load_config())
        self.url = self.config.ollama_url
        self.model = self.config.ollama_model

        try:
            import requests
            self.requests = requests
        except ImportError:
            raise ImportError("Please install requests: pip install requests")

    def call(
        self,
        prompt: str,
        temperature: float = 1.0,
        max_tokens: Optional[int] = None,
        top_logprobs: Optional[int] = None
    ) -> APIResponse:
        """调用 Ollama API 获取文本

        Args:
            prompt: 输入 prompt
            temperature: 温度参数 (0-2.0)
            max_tokens: 最大生成 token 数
            top_logprobs: 不支持

        Returns:
            APIResponse 对象
        """
        if not (0.0 <= temperature <= 2.0):
            raise ValueError(f"Temperature must be between 0.0 and 2.0, got {temperature}")

        try:
            response = self.requests.post(
                f"{self.url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": prompt,
                    "temperature": temperature,
                    "stream": False
                },
                timeout=30
            )
            response.raise_for_status()

            result = response.json()
            text = result.get("response", "")

            return APIResponse(
                text=text,
                logprobs=None,
                prompt_tokens=0,
                completion_tokens=0,
                model=self.model
            )

        except self.requests.exceptions.RequestException as e:
            raise RuntimeError(f"Ollama API error: {e}")


def get_client(provider: APIProvider = APIProvider.OPENAI, config: Optional[Config] = None):
    """根据提供商获取对应的 API 客户端

    Args:
        provider: API 提供商
        config: 配置对象

    Returns:
        API 客户端实例

    Raises:
        ValueError: 当供应商不受支持时
    """
    if provider == APIProvider.OPENAI:
        return OpenAIClient(config)
    elif provider == APIProvider.ANTHROPIC:
        return AnthropicClient(config)
    elif provider == APIProvider.HUGGINGFACE:
        return HuggingFaceClient(config)
    else:
        raise ValueError(f"Unsupported provider: {provider}")


# 方便的别名
Clients = {
    "OPENAI": OpenAIClient,
    "ANTHROPIC": AnthropicClient,
    "HUGGINGFACE": HuggingFaceClient,
    "OLLAMA": OllamaClient,
}


# ========== 性能优化功能 ==========

def batch_call(
    client,
    prompts: List[str],
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    top_logprobs: Optional[int] = None,
    max_workers: int = 5
) -> List[APIResponse]:
    """
    批量并发调用 API（性能优化）

    Args:
        client: API 客户端实例
        prompts: Prompt 列表
        temperature: 温度参数
        max_tokens: 最大生成 token 数
        top_logprobs: 返回的 logprob 数量
        max_workers: 最大并发数

    Returns:
        APIResponse 列表，顺序与 prompts 保持一致
    """
    results = [None] * len(prompts)

    def call_with_index(index: int, prompt: str):
        """带索引的调用，用于保持结果顺序"""
        try:
            response = client.call(
                prompt=prompt,
                temperature=temperature,
                max_tokens=max_tokens,
                top_logprobs=top_logprobs
            )
            return index, response
        except Exception as e:
            return index, None

    # 使用线程池并发执行
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # 提交所有任务
        future_to_index = {
            executor.submit(call_with_index, i, prompt): i
            for i, prompt in enumerate(prompts)
        }

        # 收集结果
        for future in as_completed(future_to_index):
            index = future_to_index[future]
            try:
                _, response = future.result()
                results[index] = response
            except Exception as e:
                results[index] = None

    return results


async def batch_call_async(
    client,
    prompts: List[str],
    temperature: float = 1.0,
    max_tokens: Optional[int] = None,
    top_logprobs: Optional[int] = None,
    max_concurrent: int = 5
) -> List[Optional[APIResponse]]:
    """
    异步批量并发调用 API（性能优化）

    Args:
        client: API 客户端实例（需要支持异步）
        prompts: Prompt 列表
        temperature: 温度参数
        max_tokens: 最大生成 token 数
        top_logprobs: 返回的 logprob 数量
        max_concurrent: 最大并发数

    Returns:
        APIResponse 列表，顺序与 prompts 保持一致
    """
    semaphore = asyncio.Semaphore(max_concurrent)

    async def call_with_semaphore(index: int, prompt: str):
        """带信号量的调用，控制并发数"""
        async with semaphore:
            try:
                response = await asyncio.get_event_loop().run_in_executor(
                    None,
                    lambda p=prompt: client.call(
                        prompt=p,
                        temperature=temperature,
                        max_tokens=max_tokens,
                        top_logprobs=top_logprobs
                    )
                )
                return index, response
            except Exception as e:
                return index, None

    # 创建任务列表
    tasks = [
        call_with_semaphore(i, prompt)
        for i, prompt in enumerate(prompts)
    ]

    # 并发执行所有任务
    results = [None] * len(prompts)
    for task in asyncio.as_completed(tasks):
        index, response = await task
        results[index] = response

    return results


def chunked_iterable(iterable, chunk_size):
    """
    将可迭代对象分块（用于大文本处理优化）

    Args:
        iterable: 可迭代对象
        chunk_size: 块大小

    Yields:
        分块后的子列表
    """
    iterable = list(iterable)
    for i in range(0, len(iterable), chunk_size):
        yield iterable[i:i + chunk_size]


def optimize_large_text(text: str, max_length: int = 10000) -> str:
    """
    优化大文本处理（截断并添加标记）

    Args:
        text: 输入文本
        max_length: 最大长度

    Returns:
        优化后的文本
    """
    if len(text) <= max_length:
        return text

    # 保留首尾，中间用标记替代
    head_length = max_length // 2
    tail_length = max_length - head_length - 10

    head = text[:head_length]
    tail = text[-tail_length:]

    return f"{head}\n[... text truncated due to length ...]\n{tail}"


def clear_cache():
    """清空全局缓存（性能优化辅助函数）"""
    from .cache import clear_cache as cache_clear
    cache_clear()


def get_cache_stats():
    """获取缓存统计信息（性能优化辅助函数）"""
    cache = get_cache()
    return cache.memory_cache.stats()
