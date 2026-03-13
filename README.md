# Model Thermometer 模型温度计

将 LLM 的 temperature 参数具象化为热力学系统，建立温度仪表盘，记录不同温度下的输出统计特征（重复性、困惑度、主题分散度）。

## 简介

LLM 的 temperature 参数控制着模型输出的随机性，但其影响往往是抽象的。Model Thermometer 将这个抽象的"温度"概念转化为可测量、可 visualize 的热力学系统：

- **低温（0.0-0.5）**：模型趋于确定性，重复性高，输出聚焦
- **中温（0.5-1.0）**：平衡创意与 coherence，适合一般对话
- **高温（1.0-2.0）**：高随机性，创意爆发，但可能产生幻觉

本项目通过科学实验的方法，量化不同温度下的输出特征：

| 指标 | 说明 |
|------|------|
| **重复性（Repeatability）** | 相同 prompt 多次调用的输出相似度（Sentence-BERT 余弦相似度） |
| **困惑度（Perplexity）** | 基于 logprobs 计算，反映模型对输出的"确定程度" |
| **主题分散度（Topic Diversity）** | 多次输出的主题分布差异，反映思维发散程度 |

## 特性

- 🔬 **科学实验方法**：系统性地测试不同 temperature 下的输出统计
- 📊 **可视化仪表盘**：实时查看 temperature 相关性曲线
- 🖥️ **Web UI**：直观的温度滑块和统计面板
- 📈 **基准测试**：批量测试多温度点，生成分析报告
- 🌐 **多 API 支持**：OpenAI、Anthropic、HuggingFace 通吃
- 📤 **数据导出**：支持 JSON/CSV 导出，便于进一步分析

## 安装

```bash
# 克隆项目
git clone https://github.com/your-username/model-thermometer.git
cd model-thermometer

# 创建虚拟环境（推荐）
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 安装依赖
pip install -r requirements.txt

# 配置环境变量
cp .env.example .env
# 编辑 .env 文件，填入你的 API key
```

### Docker 部署（可选）

使用 Docker 可以快速启动服务，无需安装 Python 环境：

```bash
# 构建并启动
docker-compose up -d

# 查看日志
docker-compose logs -f

# 停止服务
docker-compose down
```

**环境变量配置**：

```bash
# 创建 .env 文件
OPENAI_API_KEY=sk-...
PROVIDER=OPENAI
OPENAI_MODEL=gpt-3.5-turbo
```

## 配置

编辑 `.env` 文件：

```env
# 选择 API 提供商（OPENAI, ANTHROPIC, HUGGINGFACE）
API_PROVIDER=OPENAI

# API Key（根据选择的提供商填入）
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
HUGGINGFACE_API_KEY=hf_...

# 可选：模型名称
OPENAI_MODEL=gpt-4-turbo
ANTHROPIC_MODEL=claude-3-opus-20240229
HUGGINGFACE_MODEL=meta-llama/Llama-2-70b-chat-hf
```

## 使用

### 启动 Web 服务

```bash
cd server
uvicorn main:app --reload
```

访问 [http://localhost:8000](http://localhost:8000) 查看 Web 界面。

#### Web 界面功能

- **温度滑块**：调节 temperature 参数（0-2.0）
- **Prompt 输入**：输入您的测试提示
- **API 配置**：在设置面板中配置 API 提供商和密钥
- **实时输出**：查看模型生成结果和统计指标
- **历史记录**：查看和管理历史测试记录

### 命令行基准测试

```bash
# 基础运行（使用 .env 中的配置）
python scripts/benchmark.py

# 指定 API 提供商
python scripts/benchmark.py --provider openai

# 自定义迭代次数
python scripts/benchmark.py --num-iterations 5

# 自定义温度范围
python scripts/benchmark.py --temperature-range 0.1,0.5,1.0,1.5,2.0

# 使用自定义 prompts 文件
python scripts/benchmark.py --prompts-file my_prompts.json

# 指定输出目录
python scripts/benchmark.py --output-dir data/custom_benchmark
```

#### Benchmark 脚本功能

- 自动测试多个 temperature 点（默认：0.1, 0.5, 1.0, 1.5, 2.0）
- 对每个 prompt 多次调用（默认 3 次）
- 计算重复性、困惑度、主题分散度
- 结果自动保存到 `data/benchmark/` 目录

### 分析结果

```bash
# 基础运行（分析 data/benchmark/ 目录）
python scripts/analyze.py

# 指定数据目录
python scripts/analyze.py --data-dir data/custom_benchmark

# 指定输出目录
python scripts/analyze.py --output-dir reports/

# 只生成 CSV 不生成 Markdown
python scripts/analyze.py --no-markdown

# 只生成 Markdown 不生成 CSV
python scripts/analyze.py --no-csv

# 详细输出模式
python scripts/analyze.py --verbose
```

#### Analyze 脚本功能

- 加载所有 benchmark JSON 文件
- 计算每个温度的平均统计指标
- 生成 Markdown 分析报告（包含趋势分析和相关性）
- 导出 CSV 格式数据

### API 使用示例

#### 1. 生成文本

```bash
curl -X POST "http://localhost:8000/api/generate?prompt=你好&temperature=0.7"
```

#### 2. 获取统计信息

```bash
curl "http://localhost:8000/api/stats?temperature=1.0&n=5"
```

#### 3. 查看历史记录

```bash
curl "http://localhost:8000/api/history?limit=10&offset=0"
```

#### 4. 启动基准测试

```bash
curl -X POST "http://localhost:8000/api/benchmark" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "OPENAI",
    "num_iterations": 3
  }'
```

#### 5. 获取图表数据

```bash
curl -X POST "http://localhost:8000/api/charts"
```

### Python API 使用示例

```python
from src.model_thermometer.core.config import load_config
from src.model_thermometer.core.api_clients import get_client, APIProvider

# 加载配置
config = load_config()

# 创建客户端（OpenAI）
client = get_client(APIProvider.OPENAI, config)

# 调用模型
response = client.call(
    prompt="解释量子纠缠",
    temperature=0.7,
    max_tokens=256
)

print(f"Response: {response.text}")
print(f"Prompt tokens: {response.prompt_tokens}")
print(f"Completion tokens: {response.completion_tokens}")

# 使用统计计算
from src.model_thermometer.core.statistics import (
    calculate_repeatability,
    calculate_perplexity,
    calculate_topic_diversity
)

# 多次调用计算重复性
responses = []
for _ in range(3):
    r = client.call("讲个笑话", temperature=0.9)
    responses.append(r)

repeatability = calculate_repeatability(responses)
print(f"Repeatability: {repeatability.mean_similarity:.3f}")
```

### 配置环境变量

创建 `.env` 文件：

```env
# API 提供商（OPENAI, ANTHROPIC, HUGGINGFACE, OLLAMA）
API_PROVIDER=OPENAI

# OpenAI 配置
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4-turbo

# Claude 配置
ANTHROPIC_API_KEY=sk-ant-your-key-here
ANTHROPIC_MODEL=claude-3-opus-20240229

# HuggingFace 配置
HUGGINGFACE_API_KEY=hf_your-token-here
HUGGINGFACE_MODEL=meta-llama/Llama-2-70b-chat-hf

# Ollama 配置（本地运行）
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama2
```

## 项目结构

```
model-thermometer/
├── src/model_thermometer/   # 核心代码
│   ├── core/               # 核心模块
│   │   ├── api_clients.py  # API 客户端
│   │   └── statistics.py   # 统计计算
│   └── __init__.py
├── server/                 # Web 服务
│   ├── templates/         # HTML 模板
│   ├── main.py            # FastAPI 主程序
│   ├── history.py         # 历史记录管理
│   └── charts.py          # 图表数据生成
├── scripts/               # 脚本
│   ├── benchmark.py       # 基准测试
│   ├── analyze.py         # 结果分析
│   └── generate_examples.py  # 示例数据生成
├── data/                  # 数据目录
│   └── examples/          # 示例 benchmark 数据
├── logs/                  # 日志目录
├── tests/                 # 单元测试
├── requirements.txt
└── README.md
```

## Docker 开发模式

如果需要开发调试，可以使用挂载卷的方式：

```bash
# 挂载源代码，实时热重载
docker-compose run --rm --service-ports \
  -v $(pwd)/src:/app/src \
  -v $(pwd)/server:/app/server \
  -v $(pwd)/data:/app/data \
  web
```

## 预览

项目提供了一个 Web 仪表盘来可视化不同温度下的统计特征：

![温度仪表盘](https://via.placeholder.com/800x600?text=Web+UI+Preview)

查看完整的功能演示和示例数据：[data/examples/README.md](data/examples/README.md)

## 技术栈

- **后端**：FastAPI, Uvicorn
- **NLP**：Sentence-Transformers (BERT), scikit-learn
- **前端**：HTML, CSS, JavaScript (原生)
- **API**：OpenAI, Anthropic, HuggingFace

## 贡献

欢迎 Issue 和 PR！

## 许可证

MIT License

---

## 支持作者

如果您觉得这个项目对您有帮助，欢迎打赏支持！

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| 币种 | 地址 |
|------|------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
