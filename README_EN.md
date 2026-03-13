# Model Thermometer

Visualize the LLM temperature parameter as a thermodynamic system and build a temperature dashboard that records statistical features of outputs at different temperatures (repeatability, perplexity, topic diversity).

## Introduction

The LLM temperature parameter controls the randomness of model outputs, but its effects are often abstract. Model Thermometer transforms this abstract "temperature" concept into a measurable and visualizable thermodynamic system:

- **Low temperature (0.0-0.5)**: The model tends toward determinism, with high repeatability and focused outputs
- **Medium temperature (0.5-1.0)**: Balances creativity and coherence, suitable for general conversation
- **High temperature (1.0-2.0)**: High randomness, creative explosions, but may generate hallucinations

This project quantifies output characteristics at different temperatures using scientific experimentation methods:

| Metric | Description |
|--------|-------------|
| **Repeatability** | Output similarity for the same prompt across multiple calls (Sentence-BERT cosine similarity) |
| **Perplexity** | Calculated based on logprobs, reflecting the model's "certainty" about its output |
| **Topic Diversity** | Difference in topic distribution across multiple outputs, reflecting thought divergence |

## Features

- 🔬 **Scientific Experimentation**: Systematically tests output statistics at different temperature settings
- 📊 **Visualization Dashboard**: Real-time viewing of temperature-related correlation curves
- 🖥️ **Web UI**: Intuitive temperature slider and statistics panel
- 📈 **Benchmark Testing**: Batch test multiple temperature points and generate analysis reports
- 🌐 **Multi-API Support**: Works with OpenAI, Anthropic, and HuggingFace
- 📤 **Data Export**: Supports JSON/CSV export for further analysis

## Installation

```bash
# Clone the project
git clone https://github.com/your-username/model-thermometer.git
cd model-thermometer

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment variables
cp .env.example .env
# Edit the .env file and fill in your API key
```

### Docker Deployment (Optional)

Use Docker to quickly start the service without installing Python:

```bash
# Build and start
docker-compose up -d

# View logs
docker-compose logs -f

# Stop the service
docker-compose down
```

**Environment Variable Configuration**:

```bash
# Create .env file
OPENAI_API_KEY=sk-...
PROVIDER=OPENAI
OPENAI_MODEL=gpt-3.5-turbo
```

## Configuration

Edit the `.env` file:

```env
# Choose API provider (OPENAI, ANTHROPIC, HUGGINGFACE)
API_PROVIDER=OPENAI

# API Key (fill in according to the chosen provider)
OPENAI_API_KEY=sk-...
ANTHROPIC_API_KEY=sk-ant-...
HUGGINGFACE_API_KEY=hf_...

# Optional: Model name
OPENAI_MODEL=gpt-4-turbo
ANTHROPIC_MODEL=claude-3-opus-20240229
HUGGINGFACE_MODEL=meta-llama/Llama-2-70b-chat-hf
```

## Usage

### Start Web Service

```bash
cd server
uvicorn main:app --reload
```

Visit [http://localhost:8000](http://localhost:8000) to view the web interface.

#### Web Interface Features

- **Temperature Slider**: Adjust the temperature parameter (0-2.0)
- **Prompt Input**: Enter your test prompt
- **API Configuration**: Configure API provider and key in the settings panel
- **Real-time Output**: View model generation results and statistical metrics
- **History**: View and manage historical test records

### Command Line Benchmark

```bash
# Basic run (uses configuration from .env)
python scripts/benchmark.py

# Specify API provider
python scripts/benchmark.py --provider openai

# Customize iteration count
python scripts/benchmark.py --num-iterations 5

# Customize temperature range
python scripts/benchmark.py --temperature-range 0.1,0.5,1.0,1.5,2.0

# Use custom prompts file
python scripts/benchmark.py --prompts-file my_prompts.json

# Specify output directory
python scripts/benchmark.py --output-dir data/custom_benchmark
```

#### Benchmark Script Features

- Automatically tests multiple temperature points (default: 0.1, 0.5, 1.0, 1.5, 2.0)
- Multiple calls per prompt (default: 3 times)
- Calculates repeatability, perplexity, and topic diversity
- Results automatically saved to `data/benchmark/` directory

### Analyze Results

```bash
# Basic run (analyzes data/benchmark/ directory)
python scripts/analyze.py

# Specify data directory
python scripts/analyze.py --data-dir data/custom_benchmark

# Specify output directory
python scripts/analyze.py --output-dir reports/

# Generate CSV only, no Markdown
python scripts/analyze.py --no-markdown

# Generate Markdown only, no CSV
python scripts/analyze.py --no-csv

# Verbose output mode
python scripts/analyze.py --verbose
```

#### Analyze Script Features

- Loads all benchmark JSON files
- Calculates average statistical metrics for each temperature
- Generates Markdown analysis report (with trend analysis and correlation)
- Exports data in CSV format

### API Usage Examples

#### 1. Generate Text

```bash
curl -X POST "http://localhost:8000/api/generate?prompt=Hello&temperature=0.7"
```

#### 2. Get Statistics

```bash
curl "http://localhost:8000/api/stats?temperature=1.0&n=5"
```

#### 3. View History

```bash
curl "http://localhost:8000/api/history?limit=10&offset=0"
```

#### 4. Start Benchmark

```bash
curl -X POST "http://localhost:8000/api/benchmark" \
  -H "Content-Type: application/json" \
  -d '{
    "provider": "OPENAI",
    "num_iterations": 3
  }'
```

#### 5. Get Chart Data

```bash
curl -X POST "http://localhost:8000/api/charts"
```

### Python API Usage Example

```python
from src.model_thermometer.core.config import load_config
from src.model_thermometer.core.api_clients import get_client, APIProvider

# Load configuration
config = load_config()

# Create client (OpenAI)
client = get_client(APIProvider.OPENAI, config)

# Call model
response = client.call(
    prompt="Explain quantum entanglement",
    temperature=0.7,
    max_tokens=256
)

print(f"Response: {response.text}")
print(f"Prompt tokens: {response.prompt_tokens}")
print(f"Completion tokens: {response.completion_tokens}")

# Use statistical calculations
from src.model_thermometer.core.statistics import (
    calculate_repeatability,
    calculate_perplexity,
    calculate_topic_diversity
)

# Calculate repeatability with multiple calls
responses = []
for _ in range(3):
    r = client.call("Tell a joke", temperature=0.9)
    responses.append(r)

repeatability = calculate_repeatability(responses)
print(f"Repeatability: {repeatability.mean_similarity:.3f}")
```

### Environment Variable Configuration

Create a `.env` file:

```env
# API Provider (OPENAI, ANTHROPIC, HUGGINGFACE, OLLAMA)
API_PROVIDER=OPENAI

# OpenAI Configuration
OPENAI_API_KEY=sk-your-key-here
OPENAI_MODEL=gpt-4-turbo

# Claude Configuration
ANTHROPIC_API_KEY=sk-ant-your-key-here
ANTHROPIC_MODEL=claude-3-opus-20240229

# HuggingFace Configuration
HUGGINGFACE_API_KEY=hf_your-token-here
HUGGINGFACE_MODEL=meta-llama/Llama-2-70b-chat-hf

# Ollama Configuration (local run)
OLLAMA_URL=http://localhost:11434
OLLAMA_MODEL=llama2
```

## Project Structure

```
model-thermometer/
├── src/model_thermometer/   # Core code
│   ├── core/               # Core modules
│   │   ├── api_clients.py  # API clients
│   │   └── statistics.py   # Statistical calculations
│   └── __init__.py
├── server/                 # Web service
│   ├── templates/         # HTML templates
│   ├── main.py            # FastAPI main program
│   ├── history.py         # History management
│   └── charts.py          # Chart data generation
├── scripts/               # Scripts
│   ├── benchmark.py       # Benchmark testing
│   ├── analyze.py         # Result analysis
│   └── generate_examples.py  # Example data generation
├── data/                  # Data directory
│   └── examples/          # Example benchmark data
├── logs/                  # Log directory
├── tests/                 # Unit tests
├── requirements.txt
└── README.md
```

## Docker Development Mode

For development and debugging, use volume mounting:

```bash
# Mount source code for live hot reload
docker-compose run --rm --service-ports \
  -v $(pwd)/src:/app/src \
  -v $(pwd)/server:/app/server \
  -v $(pwd)/data:/app/data \
  web
```

## Preview

The project provides a web dashboard to visualize statistical features at different temperatures:

![Temperature Dashboard](https://via.placeholder.com/800x600?text=Web+UI+Preview)

View complete feature demonstrations and example data: [data/examples/README.md](data/examples/README.md)

## Tech Stack

- **Backend**: FastAPI, Uvicorn
- **NLP**: Sentence-Transformers (BERT), scikit-learn
- **Frontend**: HTML, CSS, JavaScript (vanilla)
- **APIs**: OpenAI, Anthropic, HuggingFace

## Contribution

Issues and PRs are welcome!

## License

MIT License

---

## Support Author

If you find this project helpful, feel free to support me!

![Buy Me a Coffee](buymeacoffee.png)

**Buy me a coffee (crypto)**

| Coin | Address |
|------|---------|
| BTC | `bc1qc0f5tv577z7yt59tw8sqaq3tey98xehy32frzd` |
| ETH / USDT | `0x3b7b6c47491e4778157f0756102f134d05070704` |
| SOL | `6Xuk373zc6x6XWcAAuqvbWW92zabJdCmN3CSwpsVM6sd` |
