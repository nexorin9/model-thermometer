# Cache module for Model Thermometer
# 提供性能优化的缓存机制

import os
import json
import hashlib
import threading
from typing import Optional, Dict, Any, Callable
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from pathlib import Path
from functools import wraps

@dataclass
class CacheEntry:
    """缓存条目"""
    key: str
    value: Any
    created_at: datetime
    last_accessed: datetime
    hit_count: int = 0
    metadata: Dict[str, Any] = field(default_factory=dict)

    def touch(self):
        """更新最后访问时间"""
        self.last_accessed = datetime.now()


class LRUCache:
    """
    LRU 缓存实现
    用于缓存 API 调用结果
    """

    def __init__(self, max_size: int = 1000, max_age_hours: float = 24.0):
        """
        初始化 LRU 缓存

        Args:
            max_size: 最大缓存条目数
            max_age_hours: 缓存最大存活时间（小时）
        """
        self.max_size = max_size
        self.max_age = timedelta(hours=max_age_hours)
        self._cache: Dict[str, CacheEntry] = {}
        self._lock = threading.RLock()

    def _hash_key(self, key: str) -> str:
        """生成键的哈希值"""
        return hashlib.sha256(key.encode()).hexdigest()

    def get(self, key: str) -> Optional[Any]:
        """
        获取缓存项

        Args:
            key: 缓存键

        Returns:
            缓存值，如果不存在或过期则返回 None
        """
        hashed_key = self._hash_key(key)

        with self._lock:
            if hashed_key not in self._cache:
                return None

            entry = self._cache[hashed_key]

            # 检查是否过期
            if datetime.now() - entry.created_at > self.max_age:
                del self._cache[hashed_key]
                return None

            # 更新访问时间
            entry.touch()
            entry.hit_count += 1

            return entry.value

    def set(self, key: str, value: Any, metadata: Optional[Dict[str, Any]] = None):
        """
        设置缓存项

        Args:
            key: 缓存键
            value: 缓存值
            metadata: 可选元数据
        """
        hashed_key = self._hash_key(key)

        with self._lock:
            # 如果键已存在，更新值
            if hashed_key in self._cache:
                entry = self._cache[hashed_key]
                entry.value = value
                entry.metadata = metadata or {}
                entry.touch()
                return

            # 检查是否需要清理
            if len(self._cache) >= self.max_size:
                self._evict_oldest()

            # 添加新条目
            self._cache[hashed_key] = CacheEntry(
                key=key,
                value=value,
                created_at=datetime.now(),
                last_accessed=datetime.now(),
                metadata=metadata or {}
            )

    def _evict_oldest(self):
        """清理最旧的缓存项"""
        if not self._cache:
            return

        # 按创建时间排序，删除最旧的
        oldest_key = min(self._cache.keys(), key=lambda k: self._cache[k].created_at)
        del self._cache[oldest_key]

    def clear(self):
        """清空缓存"""
        with self._lock:
            self._cache.clear()

    def cleanup_expired(self):
        """清理过期的缓存项"""
        now = datetime.now()

        with self._lock:
            expired_keys = [
                key for key, entry in self._cache.items()
                if now - entry.created_at > self.max_age
            ]

            for key in expired_keys:
                del self._cache[key]

            return len(expired_keys)

    def stats(self) -> Dict[str, Any]:
        """获取缓存统计信息"""
        with self._lock:
            total_hits = sum(entry.hit_count for entry in self._cache.values())
            return {
                "size": len(self._cache),
                "max_size": self.max_size,
                "total_hits": total_hits,
                "cache_hit_rate": total_hits / max(1, sum(1 for _ in self._cache.values())) if self._cache else 0
            }


class PromptCache:
    """
    专门用于缓存 LLM prompt 调用的缓存管理器
    """

    def __init__(self, cache_dir: Optional[str] = None, max_size: int = 1000):
        """
        初始化 PromptCache

        Args:
            cache_dir: 缓存目录路径
            max_size: 内存缓存最大条目数
        """
        self.memory_cache = LRUCache(max_size=max_size)

        if cache_dir is None:
            # 默认缓存目录
            cache_dir = Path(__file__).parent.parent.parent.parent / "data" / "cache"
        else:
            cache_dir = Path(cache_dir)

        self.cache_dir = cache_dir
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        # 持久化缓存文件
        self._persist_file = self.cache_dir / "prompt_cache.json"

        # 加载持久化缓存
        self._load_persisted_cache()

    def _generate_cache_key(self, prompt: str, temperature: float, provider: str, model: str) -> str:
        """生成缓存键"""
        key_data = {
            "prompt": prompt,
            "temperature": temperature,
            "provider": provider,
            "model": model
        }
        return json.dumps(key_data, sort_keys=True)

    def get(
        self,
        prompt: str,
        temperature: float,
        provider: str,
        model: str
    ) -> Optional[Dict[str, Any]]:
        """
        从缓存获取结果

        Args:
            prompt: 输入 prompt
            temperature: 温度值
            provider: API 提供商
            model: 模型名称

        Returns:
            缓存的结果字典，包含 text, logprobs, tokens 等
        """
        key = self._generate_cache_key(prompt, temperature, provider, model)
        return self.memory_cache.get(key)

    def set(
        self,
        prompt: str,
        temperature: float,
        provider: str,
        model: str,
        text: str,
        logprobs: Optional[list] = None,
        prompt_tokens: int = 0,
        completion_tokens: int = 0
    ):
        """
        设置缓存结果

        Args:
            prompt: 输入 prompt
            temperature: 温度值
            provider: API 提供商
            model: 模型名称
            text: 生成的文本
            logprobs: logprobs 数据
            prompt_tokens: 提示 token 数
            completion_tokens: 完成 token 数
        """
        key = self._generate_cache_key(prompt, temperature, provider, model)

        value = {
            "text": text,
            "logprobs": logprobs,
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "model": model
        }

        metadata = {
            "provider": provider,
            "temperature": temperature,
            "prompt_length": len(prompt)
        }

        self.memory_cache.set(key, value, metadata)

    def clear(self):
        """清空缓存"""
        self.memory_cache.clear()
        # 清空持久化文件
        if self._persist_file.exists():
            self._persist_file.unlink()

    def persist(self):
        """持久化缓存到磁盘"""
        try:
            with open(self._persist_file, 'w', encoding='utf-8') as f:
                json.dump({
                    "entries": {
                        k: {
                            "value": v.value,
                            "created_at": v.created_at.isoformat(),
                            "hit_count": v.hit_count,
                            "metadata": v.metadata
                        }
                        for k, v in self.memory_cache._cache.items()
                    }
                }, f, ensure_ascii=False, indent=2)
        except Exception:
            pass  # 持久化失败不影响主功能

    def _load_persisted_cache(self):
        """从磁盘加载持久化缓存"""
        if not self._persist_file.exists():
            return

        try:
            with open(self._persist_file, 'r', encoding='utf-8') as f:
                data = json.load(f)

            for key, entry_data in data.get("entries", {}).items():
                # 只加载最近的缓存（24小时内）
                created_at = datetime.fromisoformat(entry_data["created_at"])
                if datetime.now() - created_at < timedelta(hours=24):
                    entry = CacheEntry(
                        key=key,
                        value=entry_data["value"],
                        created_at=created_at,
                        last_accessed=created_at,
                        hit_count=entry_data.get("hit_count", 0),
                        metadata=entry_data.get("metadata", {})
                    )
                    self.memory_cache._cache[key] = entry
        except Exception:
            pass  # 加载失败不影响主功能


# 全局缓存实例
_global_cache: Optional[PromptCache] = None


def get_cache(cache_dir: Optional[str] = None, max_size: int = 1000) -> PromptCache:
    """获取全局缓存实例"""
    global _global_cache

    if _global_cache is None:
        _global_cache = PromptCache(cache_dir=cache_dir, max_size=max_size)

    return _global_cache


def clear_cache():
    """清空全局缓存"""
    global _global_cache
    if _global_cache is not None:
        _global_cache.clear()
        _global_cache = None


def cache_result(func: Callable) -> Callable:
    """
    缓存装饰器
    用于缓存函数调用结果

    使用示例:
        @cache_result
        def expensive_function(arg1, arg2):
            ...

    注意: 函数参数必须是可序列化的
    """
    cache = get_cache()

    @wraps(func)
    def wrapper(*args, **kwargs):
        # 生成缓存键
        try:
            key_data = {
                "func": func.__name__,
                "args": args,
                "kwargs": kwargs
            }
            key = json.dumps(key_data, sort_keys=True, default=str)
        except Exception:
            # 如果无法序列化，直接调用函数
            return func(*args, **kwargs)

        # 检查缓存
        cached = cache.get(key)
        if cached is not None:
            return cached

        # 调用函数并缓存结果
        result = func(*args, **kwargs)
        cache.set(key, result)
        return result

    return wrapper
