# Sahayak RAG

**Agentic RAG for grounded, safety-first decision support.** A six-agent pipeline built with Google ADK. It retrieves similar past cases with hybrid (keyword + semantic) search, asks one clarifying question when the input is ambiguous, and recommends one next step. It abstains instead of guessing when it has no grounded evidence.

The demo domain is medical triage for India's frontline health workers (ASHA/ANM). *Sahayak* (सहायक) means "aid" in Hindi. The engineering pattern is domain-agnostic; see [Adapting it to your domain](#adapting-it-to-your-domain).

![Live demo: chest-pain case routed to ER, with the full agent trace](starter/learner/figures/live_query_er.png)

> **Not a medical device.** This is a research and portfolio project for decision support only. It does not diagnose or prescribe and must not be used for real patient care.

---

## What it does

A health worker types a symptom description such as *"Male 55, sudden chest pain with sweating, started 30 minutes ago."* The system returns one of three levels, `WAIT`, `DOCTOR` or `ER`, with a plain-language reason. Every step is shown in a traceable pipeline view.

**Phase A: intake**
1. **Symptom parser** extracts only the symptoms actually stated.
2. **Severity scorer** rates urgency against a rubric of red flags.
3. **Follow-up asker** asks *one* question when the case is ambiguous, then waits for the answer.

**Phase B: decision** (runs after the worker answers)

4. **Triage decider** is a tool-using agent that grounds its decision in retrieved evidence.
5. **Response formatter** turns the decision into calm, plain language with the required disclaimer.
6. **Safety evaluator** audits the output with deterministic checks plus an LLM judge.

## The RAG design

The retrieval layer is exposed to the decider agent as a tool: [`search_symptom_cases_db`](starter/src/sahayak_tools.py).

| Step | What happens | Why |
|---|---|---|
| **Query rewriting** | The free-text narrative is mapped onto canonical symptom terms. | Messy input ("can't catch my breath") matches the same vocabulary the documents were indexed with. |
| **Hybrid scoring** | `0.5 × Jaccard overlap` (sparse, exact terms) + `0.5 × cosine similarity` (dense, `all-MiniLM-L6-v2` embeddings). | Keyword precision plus semantic recall. |
| **Deduplicated case groups** | Near-identical cases are collapsed into one group, and the group's case count is reported as supporting evidence. | Duplicate rows can't fill the top-k slots on their own. |
| **Abstention** | With zero overlap in the canonical vocabulary, the tool returns `no_match` instead of nearest neighbours. | Cosine similarity alone is noisy. An honest "I don't know" beats a confident wrong answer. |
| **Similarity-weighted vote** | Top-k groups vote, weighted by match score, and the result comes with a confidence score. | Gives an explainable consensus instead of a single nearest hit. |
| **Safety escalation** | If a more urgent level holds ≥60% of the winner's weight, escalate. | "When in doubt, triage up": a missed emergency costs far more than an unneeded visit. |

The decider also has three deterministic tools, so arithmetic and extraction are never left to the LLM:
- `parse_vitals_from_text`: regex extraction of temperature, pulse, BP and SpO₂.
- `calculate_india_news2`: NEWS2 early-warning score.
- `lookup_drug_safety`: live openFDA drug-label lookup, with India brand-name aliases.

**Knowledge base:** 500 synthetic triage cases ([syntech-ai/medical-triage-500](https://huggingface.co/datasets/syntech-ai/medical-triage-500)) in SQLite, with embeddings stored alongside. The canonical vocabulary is deliberately small (11 terms) and defines the system's knowledge boundary.

## Evaluation (honest numbers)

Evaluated end to end on a locked, held-out sample of 50 cases from [`gretelai/symptom_to_diagnosis`](https://huggingface.co/datasets/gretelai/symptom_to_diagnosis) (seed 42). The model is local `hermes3:8b` (8B parameters, on a laptop through Ollama).

| Metric | Result |
|---|---|
| True emergencies routed to ER | **3 / 3** (0 sent home), in both runs |
| Safety-audit pass (deterministic judge) | 50% / 36% (original run / rerun) |
| Tool-call F1 (all 6 stages fired correctly) | 100% |
| Follow-up policy compliance | 94–98% |
| Triage accuracy (3-class) | 52% |
| Under-triage rate | 34% |
| Over-triage rate | 14% |

The sample is 25 DOCTOR, 22 WAIT and 3 ER cases, so the ER result is encouraging but small-n. Results files: [`eval_results_test-split_n50_seed42.json`](starter/eval_results_test-split_n50_seed42.json) and a verification rerun with the same accuracy. A 10-case Gemini 3.5 Flash-Lite run cut under-triage to 10%, at the cost of more over-triage.

**What I'd improve next:** an 8B local model is the main accuracy bottleneck. The architecture supports swapping in a larger model through one environment variable, `SAHAYAK_EVAL_MODEL`. Retrieval quality (recall@k) has not yet been measured separately from end-to-end accuracy.

**Disciplined iteration:** a prompt "recalibration" that looked promising was A/B tested on *train-split cases only*, so the held-out set was never tuned on. It cut ER recall from 0.85 to 0.65, so it was **rejected**. See [`ab_severity_calibration.py`](starter/learner/ab_severity_calibration.py).


## Tech stack

Google ADK (`LlmAgent`, `SequentialAgent`, `FunctionTool`, sessions) · LiteLLM · Ollama (`hermes3:8b`) or Gemini · sentence-transformers · SQLite · FastAPI + server-sent events (live streaming UI) · pytest · pandas and matplotlib (eval reporting)

## Quick start

```bash
cd starter
pip install -r requirements.txt
ollama pull hermes3:8b             # local model, no API key needed

pytest tests/ -q                   # 12 tests: tools, safety evaluator, harness

cp data/cases.db src/ && cd src    # prebuilt case DB with embeddings (or: python setup_db.py)
python demo_app.py                 # http://localhost:7860: demo plus trust dashboard
python eval_agent.py --n 10            # quick eval (--n 50 --seed 42 reproduces, and overwrites, the published results)
```

To use Gemini instead of Ollama: `export SAHAYAK_EVAL_MODEL=gemini/gemini-3.5-flash-lite` and set `GOOGLE_API_KEY` (see [`.env.example`](starter/.env.example)). A built-in throttle keeps the run inside the free tier's 15 requests per minute.

## Repository layout

```
starter/
├── src/        demo app (FastAPI), evaluation harness, RAG tools, DB setup
├── learner/    agent instructions, notebooks (dev log), A/B experiments, report
├── data/       case database + raw JSONL
└── tests/      pytest suite
```

## Adapting it to your domain

The same pattern of *grounded retrieval → one clarifying question → constrained decision → deterministic audit* fits any workflow where a wrong answer is expensive and "I don't know" is acceptable:

- **Support ticket routing and priority**, grounded in past resolved tickets
- **Insurance or claims pre-screening**, grounded in prior adjudicated cases
- **IT incident severity**, grounded in past incidents and runbooks
- **Compliance and policy Q&A**, which abstains when no policy clause matches

## Credits

Built as the capstone project of the UpGrad GenAI programme, starting from a provided scaffold (dataset loaders, tool stubs and notebook skeletons).

My work:
- Designed and wrote the six agent instructions.
- Assembled the two-phase pipeline with a real follow-up loop.
- Built the safety evaluator and the evaluation harness and scorecard.
- Built the interactive demo and trust dashboard.
- Added the Gemini throttle and the train-only A/B methodology.
- Did the failure analysis and wrote the final report.
