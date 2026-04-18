# MSBA7035 Individual Assignment 2 — GitHub Tool Calling

Python program that uses **Azure OpenAI** function calling with exactly **two** GitHub REST tools:

1. `GET https://api.github.com/search/repositories`
2. `GET https://api.github.com/repos/{owner}/{repo}`

## Project layout

- `prompt_engineering.py` — system prompts and instruction strings
- `function_calling.py` — tool JSON schemas + GitHub HTTP client + tool execution
- `agent_chatbot.py` — single-agent loop, Azure retry backoff, parallel tool calls, multi-turn state, **rolling LLM summarization** when the transcript grows (see `CONTEXT_SUMMARIZE_THRESHOLD` / `CONTEXT_RECENT_KEEP` in `.env`)
- `azure_openai_client.py` — thin Azure OpenAI wrapper
- `main.py` — CLI (one-shot or interactive)
- `app.py` — web UI，深色极简聊天（推荐 `streamlit run app.py`）
- `streamlit_app.py` — 兼容入口，内部调用 `app.py`
- `tests/test_cases.jsonl` — JSONL test scenarios (English)
- `tests/run_tests.py` — validates JSONL and runs unit tests
- `tests/run_semantic_eval.py` — optional **LLM-as-judge** eval (live API; see below)

## Setup

```bash
cd 3036551897
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env
# Edit .env: set AZURE_OPENAI_* and optionally GITHUB_TOKEN
```

## Run

One-shot (default demo query if you pass no argument):

```bash
python main.py
python main.py "Find popular Python repositories about machine learning."
python main.py --trace-json "Compare microsoft/vscode and facebook/react"
```

Interactive multi-turn session (welcome banner + follow-up hints; long chats are auto-summarized):

```bash
python main.py -i
python main.py -i --no-banner
```

Optional context tuning (in `.env`):

- `CONTEXT_SUMMARIZE_THRESHOLD` — total messages before folding older turns into a rolling summary (default `28`).
- `CONTEXT_RECENT_KEEP` — how many recent messages to keep verbatim after each fold (default `10`).

Rolling summary persistence (multi-turn / Streamlit): by default `memory.json` in the project root stores the compressed memory between runs. Disable with `AGENT_PERSIST_MEMORY=0`. Agent step logs: `AGENT_STEP_LOG=1`.

Web UI (dark theme, streaming, `st.status` for agent + GitHub phases):

```bash
streamlit run app.py
# 或
streamlit run streamlit_app.py
```

CLI streaming (prints answer tokens; phases on stderr; no spinner):

```bash
python main.py --stream -i
python main.py --stream "your question"
```

## Tests (offline)

```bash
python tests/run_tests.py
# or
python -m pytest tests/test_function_calling.py -q
```

**Order:** `run_tests.py` first validates `test_cases.jsonl`, then runs pytest on `test_function_calling.py` in **source file order** (six tests). With `--semantic-eval`, `run_semantic_eval.py` runs JSONL rows **top to bottom**, skipping `test_003` / `test_004` (`mock_response`).

## Semantic evaluation (optional, live Azure + GitHub)

Runs the real agent on `test_cases.jsonl` (skips rows with `mock_response`), then asks a **judge** model to score faithfulness / relevancy / tool hints. Costs tokens; slow runs are flagged vs `EVAL_LATENCY_WARN_SEC` (default 15s).

```bash
python tests/run_semantic_eval.py
python tests/run_semantic_eval.py --skip-judge   # agent + latency only
python tests/run_semantic_eval.py --no-stream    # no token stream on stderr
python tests/run_tests.py --semantic-eval        # pytest first, then eval
```

Agent answer + judge JSON stream to **stderr** by default; `[case]` lines and the final JSON summary stay on **stdout** (easy to `2>/dev/null` or redirect).

## Notes

- Keep secrets in `.env` only; do not commit `.env` to public repositories.
- For submission zip, include a populated `.env` if the course requires it.
