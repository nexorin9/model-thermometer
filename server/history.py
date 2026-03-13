# History Management Module
# 实现历史记录的增删改查功能，使用 JSON 文件存储

import os
import json
import uuid
from datetime import datetime
from typing import List, Dict, Any, Optional
from dataclasses import dataclass, asdict


@dataclass
class HistoryEntry:
    """历史记录条目"""
    id: str
    prompt: str
    output: str
    temperature: float
    provider: str
    model: str
    timestamp: str
    prompt_tokens: Optional[int] = None
    completion_tokens: Optional[int] = None
    stats: Optional[Dict[str, Any]] = None

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> 'HistoryEntry':
        """从字典创建实例"""
        return cls(**data)


class HistoryManager:
    """历史记录管理器"""

    def __init__(self, data_dir: str = "data"):
        """初始化历史管理器

        Args:
            data_dir: 数据目录路径
        """
        self.data_dir = os.path.join(data_dir, "history")
        os.makedirs(self.data_dir, exist_ok=True)
        self.history_file = os.path.join(self.data_dir, "records.json")
        self.max_entries = 1000  # 最大记录数

    def _load_records(self) -> List[Dict[str, Any]]:
        """加载所有记录"""
        if not os.path.exists(self.history_file):
            return []
        try:
            with open(self.history_file, 'r', encoding='utf-8') as f:
                return json.load(f)
        except (json.JSONDecodeError, IOError):
            return []

    def _save_records(self, records: List[Dict[str, Any]]) -> None:
        """保存记录"""
        with open(self.history_file, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)

    def add_record(
        self,
        prompt: str,
        output: str,
        temperature: float,
        provider: str,
        model: str,
        prompt_tokens: Optional[int] = None,
        completion_tokens: Optional[int] = None,
        stats: Optional[Dict[str, Any]] = None
    ) -> HistoryEntry:
        """添加新记录

        Args:
            prompt: 输入 prompt
            output: 生成的输出
            temperature: 温度参数
            provider: API 提供商
            model: 使用的模型
            prompt_tokens: prompt token 数量
            completion_tokens: completion token 数量
            stats: 统计信息

        Returns:
            添加的 HistoryEntry 实例
        """
        record = HistoryEntry(
            id=str(uuid.uuid4()),
            prompt=prompt,
            output=output,
            temperature=temperature,
            provider=provider,
            model=model,
            timestamp=datetime.now().isoformat(),
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            stats=stats
        )

        records = self._load_records()
        records.insert(0, record.to_dict())  # 新记录放在最前面

        # 限制最大记录数
        if len(records) > self.max_entries:
            records = records[:self.max_entries]

        self._save_records(records)
        return record

    def get_record(self, record_id: str) -> Optional[HistoryEntry]:
        """根据 ID 获取单条记录

        Args:
            record_id: 记录 ID

        Returns:
            HistoryEntry 实例，不存在则返回 None
        """
        records = self._load_records()
        for record_data in records:
            if record_data.get('id') == record_id:
                return HistoryEntry.from_dict(record_data)
        return None

    def get_records(
        self,
        limit: int = 20,
        offset: int = 0,
        provider: Optional[str] = None,
        min_temp: Optional[float] = None,
        max_temp: Optional[float] = None,
        start_time: Optional[str] = None,
        end_time: Optional[str] = None
    ) -> List[HistoryEntry]:
        """获取记录列表

        Args:
            limit: 返回数量限制
            offset: 偏移量
            provider: 按提供商过滤
            min_temp: 最小温度
            max_temp: 最大温度
            start_time: 开始时间
            end_time: 结束时间

        Returns:
            HistoryEntry 列表
        """
        records = self._load_records()

        filtered = []
        for record_data in records:
            # 应用过滤条件
            if provider and record_data.get('provider') != provider:
                continue
            if min_temp and record_data.get('temperature', 0) < min_temp:
                continue
            if max_temp and record_data.get('temperature', 2) > max_temp:
                continue
            if start_time and record_data.get('timestamp', '') < start_time:
                continue
            if end_time and record_data.get('timestamp', '') > end_time:
                continue
            filtered.append(record_data)

        # 排序（按时间倒序）
        filtered.sort(key=lambda x: x.get('timestamp', ''), reverse=True)

        # 分页
        paginated = filtered[offset:offset + limit]

        return [HistoryEntry.from_dict(r) for r in paginated]

    def delete_record(self, record_id: str) -> bool:
        """删除单条记录

        Args:
            record_id: 记录 ID

        Returns:
            True 如果删除成功，False 如果记录不存在
        """
        records = self._load_records()
        original_len = len(records)
        records = [r for r in records if r.get('id') != record_id]

        if len(records) < original_len:
            self._save_records(records)
            return True
        return False

    def delete_records_by_provider(self, provider: str) -> int:
        """删除指定提供商的所有记录

        Args:
            provider: 提供商名称

        Returns:
            删除的记录数量
        """
        records = self._load_records()
        original_len = len(records)
        records = [r for r in records if r.get('provider') != provider]

        deleted_count = original_len - len(records)
        if deleted_count > 0:
            self._save_records(records)
        return deleted_count

    def clear_all(self) -> int:
        """清空所有记录

        Returns:
            删除的记录数量
        """
        records = self._load_records()
        count = len(records)
        self._save_records([])
        return count

    def get_stats(self) -> Dict[str, Any]:
        """获取历史记录统计信息

        Returns:
            统计信息字典
        """
        records = self._load_records()

        if not records:
            return {
                "total_records": 0,
                "providers": {},
                "temp_range": {"min": 0, "max": 0},
                "avg_prompt_length": 0,
                "avg_output_length": 0
            }

        provider_counts = {}
        temps = []
        prompt_lengths = []
        output_lengths = []

        for record in records:
            # 统计提供商
            provider = record.get('provider', 'unknown')
            provider_counts[provider] = provider_counts.get(provider, 0) + 1

            # 统计温度
            temp = record.get('temperature', 0)
            temps.append(temp)

            # 统计长度
            prompt_lengths.append(len(record.get('prompt', '')))
            output_lengths.append(len(record.get('output', '')))

        return {
            "total_records": len(records),
            "providers": provider_counts,
            "temp_range": {
                "min": min(temps),
                "max": max(temps)
            },
            "avg_prompt_length": sum(prompt_lengths) / len(prompt_lengths),
            "avg_output_length": sum(output_lengths) / len(output_lengths)
        }

    def export_json(self, filepath: str) -> int:
        """导出记录为 JSON 文件

        Args:
            filepath: 导出文件路径

        Returns:
            导出的记录数量
        """
        records = self._load_records()
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(records, f, ensure_ascii=False, indent=2)
        return len(records)


# 全局实例
_history_manager: Optional[HistoryManager] = None


def get_history_manager() -> HistoryManager:
    """获取全局历史管理器实例

    Returns:
        HistoryManager 实例
    """
    global _history_manager
    if _history_manager is None:
        # 确定数据目录
        project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
        data_dir = os.path.join(project_root, "data")
        _history_manager = HistoryManager(data_dir=data_dir)
    return _history_manager


def init_history_manager(data_dir: str = None) -> HistoryManager:
    """初始化历史管理器（用于测试或自定义数据目录）

    Args:
        data_dir: 数据目录路径

    Returns:
        HistoryManager 实例
    """
    global _history_manager
    _history_manager = HistoryManager(data_dir=data_dir) if data_dir else HistoryManager()
    return _history_manager
