# FastAPI Server for Model Thermometer
# 实现 Web API 的基础结构

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from pydantic import BaseModel
from typing import Optional, List, Dict, Any
import json
import os
import sys
import asyncio
import uuid
import threading
import time
import csv
import io
from enum import Enum
from dataclasses import dataclass, asdict
from datetime import datetime

# 添加项目根目录到 Python 路径
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, project_root)

from src.model_thermometer.core.config import Config, load_config
from src.model_thermometer.core.api_clients import (
    APIProvider, APIResponse, OpenAIClient,
    AnthropicClient, HuggingFaceClient, get_client
)
from src.model_thermometer.core.statistics import (
    RepeatabilityResult, PerplexityResult, TopicDiversityResult,
    calculate_repeatability, calculate_perplexity, calculate_topic_diversity
)
from server.history import get_history_manager, HistoryManager, HistoryEntry
from server.charts import ChartsGenerator, get_charts_data, get_temperature_curve, get_box_plot_data
from server.prompt_template import (
    get_template_manager, PromptTemplateManager, render_template,
    list_available_templates, PromptTemplate
)


# ========== Benchmark Task Management ==========
class TaskStatus(str, Enum):
    """任务状态枚举"""
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


@dataclass
class BenchmarkTask:
    """基准测试任务"""
    id: str
    status: TaskStatus
    progress: float
    provider: str
    model: str
    temperature_values: List[float]
    prompts: List[str]
    num_iterations: int
    created_at: str
    started_at: Optional[str] = None
    completed_at: Optional[str] = None
    results: Optional[Dict[str, Any]] = None
    error: Optional[str] = None
    cancelled: bool = False

    def to_dict(self) -> Dict[str, Any]:
        """转换为字典"""
        return asdict(self)


class BenchmarkTaskManager:
    """基准测试任务管理器"""

    def __init__(self):
        self.tasks: Dict[str, BenchmarkTask] = {}
        self._lock = asyncio.Lock()
        self._background_task = None

    async def create_task(
        self,
        provider: str,
        model: str,
        temperature_values: List[float],
        prompts: List[str],
        num_iterations: int
    ) -> BenchmarkTask:
        """创建新任务"""
        async with self._lock:
            task_id = str(uuid.uuid4())
            task = BenchmarkTask(
                id=task_id,
                status=TaskStatus.PENDING,
                progress=0.0,
                provider=provider,
                model=model,
                temperature_values=temperature_values,
                prompts=prompts,
                num_iterations=num_iterations,
                created_at=datetime.now().isoformat()
            )
            self.tasks[task_id] = task
            return task

    async def get_task(self, task_id: str) -> Optional[BenchmarkTask]:
        """获取任务"""
        async with self._lock:
            return self.tasks.get(task_id)

    async def update_task(
        self,
        task_id: str,
        status: Optional[TaskStatus] = None,
        progress: Optional[float] = None,
        results: Optional[Dict[str, Any]] = None,
        error: Optional[str] = None,
        cancelled: Optional[bool] = None
    ) -> bool:
        """更新任务"""
        async with self._lock:
            if task_id not in self.tasks:
                return False
            task = self.tasks[task_id]
            if status is not None:
                task.status = status
            if progress is not None:
                task.progress = progress
            if results is not None:
                task.results = results
            if error is not None:
                task.error = error
            if cancelled is not None:
                task.cancelled = cancelled
            if status == TaskStatus.RUNNING and task.started_at is None:
                task.started_at = datetime.now().isoformat()
            if status in [TaskStatus.COMPLETED, TaskStatus.FAILED, TaskStatus.CANCELLED]:
                task.completed_at = datetime.now().isoformat()
            return True

    async def delete_task(self, task_id: str) -> bool:
        """删除任务"""
        async with self._lock:
            if task_id in self.tasks:
                del self.tasks[task_id]
                return True
            return False

    async def list_tasks(self) -> List[BenchmarkTask]:
        """列出所有任务"""
        async with self._lock:
            return list(self.tasks.values())


# 全局任务管理器
benchmark_manager = BenchmarkTaskManager()

# 创建 FastAPI app
app = FastAPI(
    title="Model Thermometer API",
    description="LLM 温度参数热力学分析 API",
    version="1.0.0"
)

# 配置
config = load_config()

# 全局历史管理器
history_manager = get_history_manager()

# 静态文件和模板
templates_dir = os.path.join(os.path.dirname(__file__), "templates")
static_dir = os.path.join(os.path.dirname(__file__), "static")

# 确保目录存在
os.makedirs(templates_dir, exist_ok=True)
os.makedirs(static_dir, exist_ok=True)

templates = Jinja2Templates(directory=templates_dir)


# 数据模型
class GenerateRequest(BaseModel):
    """生成请求"""
    prompt: str
    temperature: float = 1.0
    provider: Optional[str] = None
    model: Optional[str] = None
    max_tokens: Optional[int] = None


class GenerateResponse(BaseModel):
    """生成响应"""
    success: bool
    message: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


class StatsResponse(BaseModel):
    """统计信息响应"""
    success: bool
    message: Optional[str] = None
    provider: str
    model: str
    stats: Optional[Dict[str, Any]] = None


class HistoryResponse(BaseModel):
    """历史记录响应"""
    success: bool
    message: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


# API 端点
@app.get("/health")
async def health_check():
    """健康检查端点"""
    return {
        "status": "healthy",
        "service": "Model Thermometer",
        "version": "1.0.0",
        "timestamp": os.popen("date -u +%Y-%m-%dT%H:%M:%SZ").read().strip() if os.name != "nt" else "N/A"
    }


@app.post("/api/generate")
async def generate(prompt: str, temperature: float = 1.0, provider: Optional[str] = None):
    """生成文本并返回统计信息

    Args:
        prompt: 输入 prompt
        temperature: 温度参数 (0-2.0)
        provider: API 提供商 (OPENAI/ANTHROPIC/HUGGINGFACE)

    Returns:
        生成的文本和相关统计信息
    """
    try:
        # 获取提供商
        current_provider = provider or config.provider

        # 获取模型名
        current_model = None
        if current_provider == "OPENAI":
            current_model = config.openai_model
        elif current_provider == "ANTHROPIC":
            current_model = config.anthropic_model
        elif current_provider == "HUGGINGFACE":
            current_model = config.huggingface_model
        elif current_provider == "OLLAMA":
            current_model = config.ollama_model

        # 创建客户端
        client = get_client(APIProvider(current_provider), config)

        # 调用 API
        response = client.call(
            prompt=prompt,
            temperature=temperature,
            max_tokens=512
        )

        # 计算统计信息
        stats = {
            "repeatability": None,
            "perplexity": None,
            "topic_diversity": None
        }

        # 计算困惑度（如果有 logprobs）
        if response.logprobs:
            perplexity_result = calculate_perplexity(response.logprobs)
            stats["perplexity"] = {
                "perplexity": perplexity_result.perplexity,
                "avg_logprob": perplexity_result.avg_logprob,
                "token_count": perplexity_result.token_count
            }

        # 保存到历史记录
        try:
            history_manager.add_record(
                prompt=prompt,
                output=response.text,
                temperature=temperature,
                provider=current_provider,
                model=current_model or "unknown",
                prompt_tokens=response.prompt_tokens,
                completion_tokens=response.completion_tokens,
                stats=stats
            )
        except Exception:
            # 历史记录保存失败不影响主功能
            pass

        return {
            "success": True,
            "data": {
                "text": response.text,
                "logprobs": response.logprobs,
                "prompt_tokens": response.prompt_tokens,
                "completion_tokens": response.completion_tokens,
                "model": current_model,
                "stats": stats
            }
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/api/stats")
async def get_stats(temperature: float = 1.0, provider: Optional[str] = None, n: int = 5):
    """获取多次调用的统计摘要

    Args:
        temperature: 温度参数
        provider: API 提供商
        n: 调用次数

    Returns:
        统计摘要数据
    """
    try:
        current_provider = provider or config.provider
        client = get_client(APIProvider(current_provider), config)

        responses = []
        for _ in range(n):
            response = client.call(
                prompt="Tell me a short story about AI.",
                temperature=temperature,
                max_tokens=256
            )
            responses.append(response)

        # 计算重复性
        repeatability = calculate_repeatability(responses)
        repeatability_data = {
            "mean_similarity": repeatability.mean_similarity,
            "min_similarity": repeatability.min_similarity,
            "max_similarity": repeatability.max_similarity,
            "std_similarity": repeatability.std_similarity
        }

        # 计算主题分散度
        topic_diversity = calculate_topic_diversity(responses)
        topic_diversity_data = {
            "diversity_score": topic_diversity.diversity_score,
            "mean_pairwise_distance": topic_diversity.mean_pairwise_distance
        }

        return {
            "success": True,
            "data": {
                "provider": current_provider,
                "temperature": temperature,
                "num_calls": n,
                "repeatability": repeatability_data,
                "topic_diversity": topic_diversity_data,
                "sample_responses": [r.text[:100] + "..." for r in responses]
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error calculating stats: {str(e)}")


@app.get("/api/providers")
async def list_providers():
    """列出可用的 API 提供商"""
    return {
        "success": True,
        "data": {
            "providers": ["OPENAI", "ANTHROPIC", "HUGGINGFACE", "OLLAMA"]
        }
    }


@app.get("/api/config", response_model=Dict[str, Any])
async def get_config():
    """获取当前配置"""
    return {
        "success": True,
        "data": {
            "provider": config.provider,
            "openai_model": config.openai_model,
            "anthropic_model": config.anthropic_model,
            "huggingface_model": config.huggingface_model,
            "ollama_url": config.ollama_url,
            "ollama_model": config.ollama_model
        }
    }


@app.get("/api/history", response_model=HistoryResponse)
async def get_history(
    limit: int = 20,
    offset: int = 0,
    provider: Optional[str] = None,
    min_temp: Optional[float] = None,
    max_temp: Optional[float] = None
):
    """获取历史记录列表

    Args:
        limit: 返回数量限制
        offset: 偏移量
        provider: 按提供商过滤
        min_temp: 最小温度
        max_temp: 最大温度

    Returns:
        历史记录列表
    """
    try:
        records = history_manager.get_records(
            limit=limit,
            offset=offset,
            provider=provider,
            min_temp=min_temp,
            max_temp=max_temp
        )

        # 转换为字典列表
        record_data = [
            {
                "id": r.id,
                "prompt": r.prompt,
                "output": r.output,
                "temperature": r.temperature,
                "provider": r.provider,
                "model": r.model,
                "timestamp": r.timestamp,
                "prompt_tokens": r.prompt_tokens,
                "completion_tokens": r.completion_tokens,
                "stats": r.stats
            }
            for r in records
        ]

        # 获取统计信息
        stats = history_manager.get_stats()

        return {
            "success": True,
            "data": {
                "records": record_data,
                "total": stats["total_records"],
                "limit": limit,
                "offset": offset,
                "stats": stats
            }
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting history: {str(e)}")


@app.delete("/api/history/{record_id}")
async def delete_history(record_id: str):
    """删除单条历史记录

    Args:
        record_id: 记录 ID

    Returns:
        删除结果
    """
    try:
        success = history_manager.delete_record(record_id)
        if success:
            return {
                "success": True,
                "message": "记录已删除"
            }
        else:
            raise HTTPException(status_code=404, detail="记录不存在")
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error deleting record: {str(e)}")


@app.delete("/api/history")
async def clear_history():
    """清空所有历史记录

    Returns:
        清空结果
    """
    try:
        count = history_manager.clear_all()
        return {
            "success": True,
            "message": f"已清空 {count} 条记录"
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error clearing history: {str(e)}")


# ========== Benchmark API Endpoints ==========
class BenchmarkRequest(BaseModel):
    """基准测试请求"""
    provider: Optional[str] = None
    model: Optional[str] = None
    temperature_values: Optional[List[float]] = None
    prompts: Optional[List[str]] = None
    num_iterations: Optional[int] = None


class BenchmarkResponse(BaseModel):
    """基准测试响应"""
    success: bool
    message: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


@app.post("/api/benchmark", response_model=BenchmarkResponse)
async def start_benchmark(benchmark_request: BenchmarkRequest):
    """启动基准测试

    Args:
        benchmark_request: 基准测试请求参数

    Returns:
        任务 ID 和状态
    """
    try:
        # 确定提供商
        current_provider = benchmark_request.provider or config.provider
        current_provider_enum = APIProvider(current_provider.upper())

        # 确定模型
        current_model = benchmark_request.model or config.get_model(current_provider)

        # 确定温度值
        if benchmark_request.temperature_values:
            temp_values = benchmark_request.temperature_values
        else:
            temp_values = [0.1, 0.5, 1.0, 1.5, 2.0]

        # 确定 prompts
        if benchmark_request.prompts:
            prompts = benchmark_request.prompts
        else:
            prompts = [
                "请用三句话解释量子纠缠的概念。",
                "Write a short poem about the sea.",
                "What is the capital of France?",
                "Explain the concept of 'supply and demand' in economics.",
                "Write a function to calculate the factorial of a number."
            ]

        # 确定迭代次数
        num_iter = benchmark_request.num_iterations or 3

        # 创建任务
        task = await benchmark_manager.create_task(
            provider=current_provider.upper(),
            model=current_model,
            temperature_values=temp_values,
            prompts=prompts,
            num_iterations=num_iter
        )

        # 启动后台任务
        async def run_benchmark_task():
            """后台运行基准测试"""
            try:
                await benchmark_manager.update_task(task.id, status=TaskStatus.RUNNING)

                # 构建提示文件路径
                import tempfile
                with tempfile.NamedTemporaryFile(mode='w', suffix='.json', delete=False, encoding='utf-8') as f:
                    json.dump(prompts, f, ensure_ascii=False, indent=2)
                    prompts_file = f.name

                try:
                    # 导入 benchmark 脚本函数
                    script_dir = os.path.join(project_root, "scripts")
                    sys.path.insert(0, script_dir)
                    from benchmark import (
                        run_benchmark_for_prompt,
                        benchmark_temperature,
                        save_results,
                        get_temperature_values
                    )

                    # 初始化客户端
                    client = get_client(current_provider_enum, config)

                    all_results = {}

                    # 执行基准测试
                    for i, temperature in enumerate(temp_values):
                        # 检查是否已取消
                        task_check = await benchmark_manager.get_task(task.id)
                        if task_check and task_check.cancelled:
                            await benchmark_manager.update_task(
                                task.id,
                                status=TaskStatus.CANCELLED,
                                progress=(i / len(temp_values)) * 100
                            )
                            return

                        # 更新进度
                        progress = (i / len(temp_values)) * 80  # 最多 80% 给测试
                        await benchmark_manager.update_task(
                            task.id,
                            status=TaskStatus.RUNNING,
                            progress=progress
                        )

                        try:
                            result = benchmark_temperature(
                                client,
                                prompts,
                                temperature,
                                num_iterations=num_iter
                            )
                            all_results[temperature] = result
                        except Exception as e:
                            all_results[temperature] = {
                                "temperature": temperature,
                                "results": [],
                                "error": str(e)
                            }

                        await asyncio.sleep(0.1)  # 避免 API 限流

                    # 保存结果
                    output_dir = os.path.join(project_root, "data", "benchmark")
                    from pathlib import Path
                    filepath = save_results(
                        all_results,
                        Path(output_dir),
                        current_provider,
                        current_model
                    )

                    # 计算最终进度
                    final_progress = min(100.0, progress + 20)

                    # 更新任务状态
                    await benchmark_manager.update_task(
                        task.id,
                        status=TaskStatus.COMPLETED,
                        progress=final_progress,
                        results={
                            "output_file": str(filepath),
                            "temperatures_tested": temp_values,
                            "num_prompts": len(prompts),
                            "num_iterations": num_iter,
                            "all_results": all_results
                        }
                    )

                finally:
                    # 清理临时文件
                    try:
                        os.unlink(prompts_file)
                    except:
                        pass

            except Exception as e:
                await benchmark_manager.update_task(
                    task.id,
                    status=TaskStatus.FAILED,
                    error=str(e)
                )

        # 启动异步任务（不等待完成）
        asyncio.create_task(run_benchmark_task())

        return {
            "success": True,
            "message": "基准测试任务已启动",
            "data": {
                "task_id": task.id,
                "status": task.status.value,
                "progress": task.progress,
                "provider": current_provider.upper(),
                "model": current_model,
                "temperatures": temp_values,
                "num_prompts": len(prompts),
                "num_iterations": num_iter
            }
        }

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")


@app.get("/api/benchmark/{task_id}")
async def get_benchmark_status(task_id: str):
    """获取 benchmark 任务状态

    Args:
        task_id: 任务 ID

    Returns:
        任务状态和结果
    """
    try:
        task = await benchmark_manager.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")

        return {
            "success": True,
            "data": task.to_dict()
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting task: {str(e)}")


@app.get("/api/benchmark")
async def list_benchmark_tasks():
    """列出所有 benchmark 任务

    Returns:
        任务列表
    """
    try:
        tasks = await benchmark_manager.list_tasks()
        return {
            "success": True,
            "data": {
                "tasks": [t.to_dict() for t in tasks],
                "total": len(tasks)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing tasks: {str(e)}")


@app.delete("/api/benchmark/{task_id}")
async def cancel_benchmark_task(task_id: str):
    """取消 benchmark 任务

    Args:
        task_id: 任务 ID

    Returns:
        取消结果
    """
    try:
        task = await benchmark_manager.get_task(task_id)
        if not task:
            raise HTTPException(status_code=404, detail="任务不存在")

        # 标记为已取消
        await benchmark_manager.update_task(task_id, cancelled=True)
        if task.status == TaskStatus.RUNNING:
            await benchmark_manager.update_task(task_id, status=TaskStatus.CANCELLED)

        return {
            "success": True,
            "message": "任务已取消"
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error cancelling task: {str(e)}")


# 根路径返回 Web UI
@app.get("/", response_class=HTMLResponse)
async def read_root(request):
    """返回 Web UI"""
    try:
        template = templates.get_template("index.html")
        return HTMLResponse(content=template.render())
    except Exception:
        # 如果模板不存在，返回简单 HTML
        return HTMLResponse(content="""
        <!DOCTYPE html>
        <html>
        <head>
            <title>Model Thermometer</title>
        </head>
        <body>
            <h1>Model Thermometer</h1>
            <p>Welcome to Model Thermometer API</p>
            <p>API is running. Check /health endpoint.</p>
        </body>
        </html>
        """)


# ========== Charts API Endpoints ==========
class ChartsRequest(BaseModel):
    """图表数据请求"""
    provider: Optional[str] = None
    model: Optional[str] = None


class ExportRequest(BaseModel):
    """导出请求"""
    format: str = "json"  # json, csv
    export_type: str = "history"  # history, benchmark, stats
    provider: Optional[str] = None
    model: Optional[str] = None
    filename: Optional[str] = None


@app.post("/api/charts")
async def get_charts(chart_request: ChartsRequest):
    """获取图表数据

    Args:
        chart_request: 图表请求参数

    Returns:
        图表数据，包含温度曲线、箱线图等
    """
    try:
        provider = chart_request.provider
        model = chart_request.model

        # 如果未指定，使用配置中的默认提供商
        if not provider:
            provider = config.provider

        # 获取所有图表数据
        charts_data = get_charts_data(provider, model)

        return {
            "success": True,
            "data": charts_data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting charts data: {str(e)}")


@app.post("/api/charts/temperature-curve")
async def get_temperature_curve_api(chart_request: ChartsRequest):
    """获取温度曲线数据

    Args:
        chart_request: 图表请求参数

    Returns:
        温度曲线数据
    """
    try:
        provider = chart_request.provider or config.provider
        curve_data = get_temperature_curve(provider, chart_request.model)

        return {
            "success": True,
            "data": curve_data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting temperature curve: {str(e)}")


@app.post("/api/charts/box-plot")
async def get_box_plot_api(chart_request: ChartsRequest):
    """获取箱线图数据

    Args:
        chart_request: 图表请求参数

    Returns:
        箱线图数据
    """
    try:
        provider = chart_request.provider or config.provider
        box_data = get_box_plot_data(provider, chart_request.model)

        return {
            "success": True,
            "data": box_data
        }

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting box plot: {str(e)}")


# ========== Export API Endpoints ==========
@app.post("/api/export")
async def export_data(export_request: ExportRequest):
    """导出数据

    Args:
        export_request: 导出请求参数

    Returns:
        导出的文件或下载链接
    """
    try:
        export_type = export_request.export_type
        export_format = export_request.format

        # 根据导出类型获取数据
        if export_type == "history":
            # 导出历史记录
            records = history_manager.get_records()
            data = [
                {
                    "id": r.id,
                    "prompt": r.prompt,
                    "output": r.output,
                    "temperature": r.temperature,
                    "provider": r.provider,
                    "model": r.model,
                    "timestamp": r.timestamp,
                    "prompt_tokens": r.prompt_tokens,
                    "completion_tokens": r.completion_tokens,
                    **(r.stats or {})
                }
                for r in records
            ]
            filename_prefix = "history"
        elif export_type == "benchmark":
            # 导出 benchmark 数据
            import glob
            benchmark_files = glob.glob(os.path.join(project_root, "data", "benchmark", "*.json"))
            all_results = []
            for bf in benchmark_files:
                with open(bf, 'r', encoding='utf-8') as f:
                    all_results.append({
                        "file": os.path.basename(bf),
                        "data": json.load(f)
                    })
            data = all_results
            filename_prefix = "benchmark"
        elif export_type == "stats":
            # 导出统计信息
            provider = export_request.provider or config.provider
            client = get_client(APIProvider(provider), config)
            responses = []
            for _ in range(5):
                response = client.call(
                    prompt="Tell me a short story about AI.",
                    temperature=1.0,
                    max_tokens=256
                )
                responses.append(response)

            repeatability = calculate_repeatability(responses)
            topic_diversity = calculate_topic_diversity(responses)

            data = {
                "provider": provider,
                "repeatability": {
                    "mean_similarity": repeatability.mean_similarity,
                    "min_similarity": repeatability.min_similarity,
                    "max_similarity": repeatability.max_similarity,
                    "std_similarity": repeatability.std_similarity
                },
                "topic_diversity": {
                    "diversity_score": topic_diversity.diversity_score,
                    "mean_pairwise_distance": topic_diversity.mean_pairwise_distance
                }
            }
            filename_prefix = "stats"
        else:
            raise HTTPException(status_code=400, detail=f"Unknown export type: {export_type}")

        # 根据格式导出
        if export_format == "json":
            content = json.dumps(data, ensure_ascii=False, indent=2)
            filename = export_request.filename or f"{filename_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            return JSONResponse(
                content=content,
                headers={
                    "Content-Disposition": f"attachment; filename*=utf-8''{filename}",
                    "Content-Type": "application/json"
                }
            )
        elif export_format == "csv":
            # 转换为 CSV
            output = io.StringIO()
            if isinstance(data, list) and len(data) > 0 and isinstance(data[0], dict):
                # 扁平化嵌套数据
                flattened_data = []
                for item in data:
                    flat = {}
                    for k, v in item.items():
                        if isinstance(v, dict):
                            for sub_k, sub_v in v.items():
                                flat[f"{k}_{sub_k}"] = sub_v
                        else:
                            flat[k] = v
                    flattened_data.append(flat)

                if flattened_data:
                    writer = csv.DictWriter(output, fieldnames=flattened_data[0].keys())
                    writer.writeheader()
                    writer.writerows(flattened_data)

            content = output.getvalue()
            filename = export_request.filename or f"{filename_prefix}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv"
            return JSONResponse(
                content=content,
                headers={
                    "Content-Disposition": f"attachment; filename*=utf-8''{filename}",
                    "Content-Type": "text/csv"
                }
            )
        else:
            raise HTTPException(status_code=400, detail=f"Unknown format: {export_format}")

    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error exporting data: {str(e)}")


@app.get("/api/export/sample/history")
async def export_sample_history():
    """导出示例历史数据"""
    try:
        sample_data = [
            {
                "id": str(uuid.uuid4()),
                "prompt": "请用三句话解释什么是人工智能",
                "output": "人工智能（AI）是计算机科学的一个分支，它试图创建能够模仿人类智能行为的系统。这些行为包括学习、推理、问题解决、感知和语言理解等能力。人工智能的研究目标是创建能够正常解释外部数据，并从中学习的机器。",
                "temperature": 0.7,
                "provider": "OPENAI",
                "model": "gpt-3.5-turbo",
                "timestamp": "2026-03-13T10:00:00",
                "prompt_tokens": 12,
                "completion_tokens": 65,
                "repeatability_mean_similarity": 0.85,
                "perplexity_perplexity": 12.34,
                "topic_diversity_diversity_score": 0.72
            },
            {
                "id": str(uuid.uuid4()),
                "prompt": "Write a short poem about the sea",
                "output": "The ocean waves crash on the shore,\nA never-ending dance of power.\nBlue as the sky on a summer day,\nA wonder that will never fade away.",
                "temperature": 1.2,
                "provider": "ANTHROPIC",
                "model": "claude-3-sonnet",
                "timestamp": "2026-03-13T10:05:00",
                "prompt_tokens": 8,
                "completion_tokens": 42,
                "repeatability_mean_similarity": 0.45,
                "perplexity_perplexity": 18.56,
                "topic_diversity_diversity_score": 0.58
            }
        ]

        content = json.dumps(sample_data, ensure_ascii=False, indent=2)
        filename = f"sample_history_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"

        return JSONResponse(
            content=content,
            headers={
                "Content-Disposition": f"attachment; filename*=utf-8''{filename}",
                "Content-Type": "application/json"
            }
        )

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error generating sample data: {str(e)}")


# ========== Prompt Template API Endpoints ==========

class RenderRequest(BaseModel):
    """渲染请求"""
    template_name: str
    variables: Dict[str, Any]


class RenderResponse(BaseModel):
    """渲染响应"""
    success: bool
    message: Optional[str] = None
    data: Optional[Dict[str, Any]] = None


@app.get("/api/templates")
async def list_templates():
    """列出所有可用模板

    Returns:
        模板列表
    """
    try:
        templates = list_available_templates()
        return {
            "success": True,
            "data": {
                "templates": templates,
                "total": len(templates)
            }
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error listing templates: {str(e)}")


@app.get("/api/templates/{template_name}")
async def get_template(template_name: str):
    """获取指定模板详情

    Args:
        template_name: 模板名称

    Returns:
        模板详情
    """
    try:
        manager = get_template_manager()
        template = manager.get_template(template_name)

        if template is None:
            raise HTTPException(status_code=404, detail=f"Template '{template_name}' not found")

        return {
            "success": True,
            "data": {
                "name": template.name,
                "content": template.content,
                "description": template.description,
                "variables": template.variables,
                "category": template.category
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error getting template: {str(e)}")


@app.post("/api/templates/render")
async def render_prompt(render_request: RenderRequest):
    """渲染模板

    Args:
        render_request: 渲染请求

    Returns:
        渲染后的文本
    """
    try:
        rendered, error = render_template(render_request.template_name, render_request.variables)

        if error:
            raise HTTPException(status_code=400, detail=error)

        return {
            "success": True,
            "data": {
                "template": render_request.template_name,
                "rendered": rendered,
                "variables": render_request.variables
            }
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error rendering template: {str(e)}")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000, reload=True)
