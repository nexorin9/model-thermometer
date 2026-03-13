# Release Notes - Model Thermometer v1.0.0

## Project Overview

A scientific tool to quantify how LLM temperature parameters affect model output characteristics. It measures repeatability, perplexity, and topic diversity across different temperature settings.

## What's Included

### Core Features
- **Multi-API Support**: OpenAI, Anthropic, HuggingFace, and Ollama (local)
- **Temperature Benchmarking**: Systematically test 0.0-2.0 temperature range
- **Statistical Analysis**: Repeatability, Perplexity, Topic Diversity metrics
- **Web Dashboard**: Interactive UI with temperature slider and real-time stats
- **API History**: Track and manage all test runs
- **Data Export**: JSON and CSV export for further analysis
- **Benchmark API**: Run automated tests via HTTP endpoint
- **Template System**: Support variable substitution in prompts

### Technical Stack
- Backend: FastAPI, Uvicorn
- NLP: Sentence-Transformers (BERT), scikit-learn
- Frontend: HTML, CSS, JavaScript (vanilla)
- Testing: pytest

## Directory Structure

```
model-thermometer/
├── src/model_thermometer/   # Core library
├── server/                  # FastAPI web service
├── scripts/                 # CLI tools (benchmark, analyze, examples)
├── data/                    # Benchmark data storage
├── logs/                    # Application logs
├── tests/                   # Unit tests
└── server/templates/        # Web UI templates
```

## Configuration

1. Copy `.env.example` to `.env`
2. Fill in your API keys
3. Run `pip install -r requirements.txt`
4. Start server: `uvicorn main:app --reload`

## Usage Examples

### Web Interface
```bash
cd server
uvicorn main:app --reload
# Visit http://localhost:8000
```

### Command Line Benchmark
```bash
python scripts/benchmark.py --provider openai --num-iterations 3
```

### Analysis
```bash
python scripts/analyze.py --data-dir data/benchmark
```

## Testing

Run all tests:
```bash
python -m tests.test_all
```

## Docker Deployment

```bash
docker-compose up -d
```

## API Endpoints

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/health` | GET | Service status |
| `/api/generate` | POST | Generate text with temperature |
| `/api/stats` | GET | Get statistics for temperature |
| `/api/history` | GET | View test history |
| `/api/benchmark` | POST | Run benchmark test |
| `/api/charts` | GET | Get chart data |

## Known Limitations

- Requires API keys for external services
- Sentence-BERT may require initial download
- Large batch sizes may consume significant memory

## Future Enhancements

- [ ] Additional statistical metrics
- [ ] Cloud deployment ready
- [ ] Multi-language UI support
- [ ] Real-time streaming responses

## Credits

Built as an experimental project to explore the relationship between temperature parameters and LLM output characteristics.

## License

MIT License
