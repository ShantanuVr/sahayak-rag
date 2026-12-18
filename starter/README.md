# Sahayak RAG: code

For the overview, architecture and results, see the [project README](../README.md).

```bash
pip install -r requirements.txt
ollama pull hermes3:8b
pytest tests/ -q                        # run from this folder
cp data/cases.db src/ && cd src         # or: python setup_db.py
python demo_app.py                      # http://localhost:7860
python eval_agent.py --n 10             # --n 50 --seed 42 overwrites the published results
```

| Folder | Contents |
|---|---|
| `src/` | FastAPI demo + trust dashboard, eval harness, RAG and clinical tools, DB setup |
| `learner/` | Agent instructions (`sahayak_starter.py`), dev notebooks, A/B experiments, report |
| `data/` | `cases.db` (500 cases + embeddings), raw JSONL |
| `tests/` | pytest suite (12 tests) |

Notebooks use `sys.path.insert(0, '../src')`, so run them from `learner/`.
