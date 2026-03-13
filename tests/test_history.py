"""
Unit tests for history module
测试历史记录管理功能

测试覆盖:
- HistoryEntry: 历史记录数据类
- HistoryManager: 历史记录管理器（CRUD）
- get_history_manager: 获取全局实例
- init_history_manager: 自定义初始化
"""

import sys
import os
import pytest
import json
import tempfile
import shutil
from unittest.mock import patch, MagicMock

# 添加 src 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))

from model_thermometer.core.api_clients import APIResponse

# 添加 server 目录到路径
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'server'))

from history import (
    HistoryEntry, HistoryManager,
    get_history_manager, init_history_manager
)


class TestHistoryEntry:
    """测试 HistoryEntry 数据类"""

    def test_history_entry_basic(self):
        """测试基本的 HistoryEntry"""
        entry = HistoryEntry(
            id="test-id",
            prompt="测试提示",
            output="测试输出",
            temperature=0.7,
            provider="OPENAI",
            model="gpt-4",
            timestamp="2026-03-13T10:00:00"
        )
        assert entry.id == "test-id"
        assert entry.prompt == "测试提示"
        assert entry.output == "测试输出"
        assert entry.temperature == 0.7
        assert entry.provider == "OPENAI"
        assert entry.model == "gpt-4"
        assert entry.timestamp == "2026-03-13T10:00:00"

    def test_history_entry_with_optional_fields(self):
        """测试带可选字段的 HistoryEntry"""
        entry = HistoryEntry(
            id="test-id",
            prompt="测试",
            output="输出",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4",
            timestamp="2026-03-13T10:00:00",
            prompt_tokens=10,
            completion_tokens=20,
            stats={"repeatability": 0.8}
        )
        assert entry.prompt_tokens == 10
        assert entry.completion_tokens == 20
        assert entry.stats == {"repeatability": 0.8}

    def test_to_dict(self):
        """测试转换为字典"""
        entry = HistoryEntry(
            id="test-id",
            prompt="测试",
            output="输出",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4",
            timestamp="2026-03-13T10:00:00"
        )
        result = entry.to_dict()

        assert isinstance(result, dict)
        assert result["id"] == "test-id"
        assert result["prompt"] == "测试"
        assert result["temperature"] == 0.5

    def test_from_dict(self):
        """测试从字典创建"""
        data = {
            "id": "test-id",
            "prompt": "测试",
            "output": "输出",
            "temperature": 0.5,
            "provider": "OPENAI",
            "model": "gpt-4",
            "timestamp": "2026-03-13T10:00:00"
        }

        entry = HistoryEntry.from_dict(data)
        assert entry.id == "test-id"
        assert entry.prompt == "测试"
        assert entry.temperature == 0.5


class TestHistoryManager:
    """测试 HistoryManager 类"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录用于测试"""
        temp = tempfile.mkdtemp()
        yield temp
        shutil.rmtree(temp)

    @pytest.fixture
    def manager(self, temp_dir):
        """创建测试用的 HistoryManager"""
        return HistoryManager(data_dir=temp_dir)

    def test_init_creates_directory(self, temp_dir):
        """测试初始化时创建目录"""
        manager = HistoryManager(data_dir=temp_dir)
        assert os.path.exists(os.path.join(temp_dir, "history"))
        # records.json 文件在添加第一条记录时创建
        # 测试创建目录存在即可
        assert os.path.isdir(os.path.join(temp_dir, "history"))

    def test_add_record(self, manager):
        """测试添加记录"""
        record = manager.add_record(
            prompt="测试提示",
            output="测试输出",
            temperature=0.7,
            provider="OPENAI",
            model="gpt-4"
        )

        assert record.id is not None
        assert record.prompt == "测试提示"
        assert record.output == "测试输出"
        assert record.temperature == 0.7
        assert record.provider == "OPENAI"
        assert record.model == "gpt-4"
        assert record.timestamp is not None

    def test_add_record_with_tokens(self, manager):
        """测试添加带 token 统计的记录"""
        record = manager.add_record(
            prompt="测试",
            output="输出",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4",
            prompt_tokens=10,
            completion_tokens=20
        )

        assert record.prompt_tokens == 10
        assert record.completion_tokens == 20

    def test_add_record_with_stats(self, manager):
        """测试添加带统计信息的记录"""
        stats = {
            "repeatability": {"mean_similarity": 0.85},
            "perplexity": {"perplexity": 12.34}
        }
        record = manager.add_record(
            prompt="测试",
            output="输出",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4",
            stats=stats
        )

        assert record.stats == stats

    def test_get_record(self, manager):
        """测试获取单条记录"""
        record = manager.add_record(
            prompt="测试",
            output="输出",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )

        retrieved = manager.get_record(record.id)
        assert retrieved is not None
        assert retrieved.id == record.id
        assert retrieved.prompt == "测试"

    def test_get_record_not_found(self, manager):
        """测试获取不存在的记录"""
        result = manager.get_record("non-existent-id")
        assert result is None

    def test_get_records_contains_added(self, manager):
        """测试获取记录列表包含新增记录"""
        manager.add_record(
            prompt="测试1",
            output="输出1",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )

        records = manager.get_records()
        assert len(records) == 1
        assert records[0].prompt == "测试1"

    def test_get_records_limit(self, manager):
        """测试记录数量限制"""
        for i in range(5):
            manager.add_record(
                prompt=f"测试{i}",
                output=f"输出{i}",
                temperature=0.5,
                provider="OPENAI",
                model="gpt-4"
            )

        records = manager.get_records(limit=3)
        assert len(records) == 3

    def test_get_records_offset(self, manager):
        """测试记录偏移量"""
        for i in range(5):
            manager.add_record(
                prompt=f"测试{i}",
                output=f"输出{i}",
                temperature=0.5,
                provider="OPENAI",
                model="gpt-4"
            )

        records = manager.get_records(limit=2, offset=2)
        assert len(records) == 2

    def test_get_records_filter_by_provider(self, manager):
        """测试按提供商过滤"""
        manager.add_record(
            prompt="测试1",
            output="输出1",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )
        manager.add_record(
            prompt="测试2",
            output="输出2",
            temperature=0.5,
            provider="ANTHROPIC",
            model="claude"
        )

        records = manager.get_records(provider="OPENAI")
        assert len(records) == 1
        assert records[0].provider == "OPENAI"

    def test_get_records_filter_by_temperature(self, manager):
        """测试按温度过滤"""
        manager.add_record(
            prompt="测试1",
            output="输出1",
            temperature=0.3,
            provider="OPENAI",
            model="gpt-4"
        )
        manager.add_record(
            prompt="测试2",
            output="输出2",
            temperature=0.7,
            provider="OPENAI",
            model="gpt-4"
        )

        records = manager.get_records(min_temp=0.5)
        assert len(records) == 1
        assert records[0].temperature == 0.7

    def test_delete_record(self, manager):
        """测试删除记录"""
        record = manager.add_record(
            prompt="测试",
            output="输出",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )

        result = manager.delete_record(record.id)
        assert result is True

        retrieved = manager.get_record(record.id)
        assert retrieved is None

    def test_delete_record_not_found(self, manager):
        """测试删除不存在的记录"""
        result = manager.delete_record("non-existent-id")
        assert result is False

    def test_delete_records_by_provider(self, manager):
        """测试按提供商删除记录"""
        manager.add_record(
            prompt="测试1",
            output="输出1",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )
        manager.add_record(
            prompt="测试2",
            output="输出2",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )
        manager.add_record(
            prompt="测试3",
            output="输出3",
            temperature=0.5,
            provider="ANTHROPIC",
            model="claude"
        )

        deleted = manager.delete_records_by_provider("OPENAI")
        assert deleted == 2

        records = manager.get_records()
        assert len(records) == 1
        assert records[0].provider == "ANTHROPIC"

    def test_clear_all(self, manager):
        """测试清空所有记录"""
        for i in range(5):
            manager.add_record(
                prompt=f"测试{i}",
                output=f"输出{i}",
                temperature=0.5,
                provider="OPENAI",
                model="gpt-4"
            )

        count = manager.clear_all()
        assert count == 5

        records = manager.get_records()
        assert len(records) == 0

    def test_get_stats_no_records(self, manager):
        """测试无记录时的统计信息"""
        stats = manager.get_stats()

        assert stats["total_records"] == 0
        assert stats["providers"] == {}
        assert stats["temp_range"]["min"] == 0
        assert stats["temp_range"]["max"] == 0

    def test_get_stats_with_records(self, manager):
        """测试有记录时的统计信息"""
        manager.add_record(
            prompt="测试1",
            output="输出1",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )
        manager.add_record(
            prompt="测试2",
            output="输出2",
            temperature=0.8,
            provider="ANTHROPIC",
            model="claude"
        )

        stats = manager.get_stats()

        assert stats["total_records"] == 2
        assert stats["providers"]["OPENAI"] == 1
        assert stats["providers"]["ANTHROPIC"] == 1
        assert stats["temp_range"]["min"] == 0.5
        assert stats["temp_range"]["max"] == 0.8

    def test_export_json(self, manager, temp_dir):
        """测试导出为 JSON"""
        manager.add_record(
            prompt="测试",
            output="输出",
            temperature=0.5,
            provider="OPENAI",
            model="gpt-4"
        )

        export_path = os.path.join(temp_dir, "export", "history.json")
        count = manager.export_json(export_path)

        assert count == 1
        assert os.path.exists(export_path)

        with open(export_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            assert isinstance(data, list)
            assert len(data) == 1


class TestGetHistoryManager:
    """测试 get_history_manager 函数"""

    def test_get_history_manager_singleton(self):
        """测试全局单例模式"""
        # 清理全局实例
        import history as history_module
        history_module._history_manager = None

        manager1 = get_history_manager()
        manager2 = get_history_manager()

        assert manager1 is manager2

    def test_get_history_manager_creates_instance(self):
        """测试 get_history_manager 创建实例"""
        import history as history_module
        history_module._history_manager = None

        manager = get_history_manager()
        assert isinstance(manager, HistoryManager)


class TestInitHistoryManager:
    """测试 init_history_manager 函数"""

    @pytest.fixture
    def temp_dir(self):
        """创建临时目录用于测试"""
        temp = tempfile.mkdtemp()
        yield temp
        shutil.rmtree(temp)

    def test_init_history_manager_custom_dir(self, temp_dir):
        """测试使用自定义目录初始化"""
        import history as history_module
        history_module._history_manager = None

        manager = init_history_manager(data_dir=temp_dir)
        assert isinstance(manager, HistoryManager)
        assert manager.data_dir == os.path.join(temp_dir, "history")

    def test_init_history_manager_default_dir(self):
        """测试使用默认目录初始化"""
        import history as history_module
        history_module._history_manager = None

        manager = init_history_manager()
        assert isinstance(manager, HistoryManager)
