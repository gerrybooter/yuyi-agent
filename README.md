[English](README.md) | [日本語](README.ja.md) | [中文](README.zh-CN.md)

# Yuyi Agent (余忆)

A local, reproducible research prototype for **long-term multi-session conversational LLM agents** focused on **selective memory lifecycle management and conversational restraint** (v0.2.0).

Without fine-tuning base model weights or introducing artificial affection scores, Yuyi separates immutable raw dialogue logs from structured external memory and investigates how *what persists, how memories fade or consolidate across sessions, and how memories are restrained in expression* affect multi-session continuity and conversational naturalness.

---

## Key Mechanisms

- **Provenance-Grounded Storage (SQLite3):** Immutable raw messages (`messages`) are strictly separated from structured memory items (`memories`: `episode`, `fact`, `habit`, `impression`, `agent_stance`). Candidate extractions pass Pydantic schema validation and verbatim user-quote verification (`memory_sources`), preventing assistant replies from corrupting user facts.
- **Selective Memory Lifecycle:**
  - **Importance-Differentiated Decay & Soft Archiving:** Retention strength decays exponentially over elapsed time with importance-scaled half-lives. Memories below the archive threshold (`0.18`) leave routine retrieval without deleting raw history, and can still be recovered upon explicit user queries (*"Do you still remember...?"*).
  - **Smooth Probabilistic Fading:** Single episodes in the transition band (`0.18–0.45`) enter routine retrieval with a smooth, hash-seeded reproducible probability rather than an abrupt binary cutoff.
  - **Independent-Event Reinforcement & Consolidation:** System retrieval increments counters only and *never* self-reinforces. Strength grows only upon independent cross-session (or ≥12h separated) user evidence; repeated independent episodes on a concrete topic consolidate into a multi-source `impression` bound to original citations.
- **Conversational Restraint & User Control:**
  - **Three-Tier Temporal Timeline:** Combines recent cross-session verbatim exchanges (0–24h), cached daily footprints (1–14d), and long-term memory under a unified context budget.
  - **Dual-Channel Prompting:** Separates *implicit communication habits/cues* (silently guiding tone without reciting preferences) from *explicit episodes/facts* (referenced gently only when relevant).
  - **Session Cooldowns & Deletion Blocklists:** A session recall ledger (`recall_ledger`) avoids repeating the same memory across consecutive turns; user-deleted or retracted items enter a rejection blocklist (`memory_rejections`) to prevent resurfacing.
  - **Mind Buffer & `NO_REPLY` Gate:** Tracks open loops separately and treats silence (`NO_REPLY`) as a first-class decision.
- **Dual-Mode Interface:** One-click switch between a clean **User Chat View** (hiding internal scores for blind evaluation) and an isolated **Developer Workbench** (simulated clock progression, per-turn prompt/injection diagnostics, and strategy comparison spaces).

---

## Quick Start

### Windows (One-Click Launcher)
Double-click **`启动余忆.cmd`** in the repository root. On first run it creates `.venv`, installs dependencies, starts the local server (`127.0.0.1:8765`, auto-probing up to `8785`), and opens the browser.

### Manual Setup (Python 3.11+ / Verified on 3.13)
```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
```

1. **Try the Zero-Cost Offline Demo:** Click **"体验一段示例"** (Try Demo) in the top-right corner to spin up an isolated synthetic workspace with pre-seeded history, then switch to the Developer Workbench to inspect memory provenance, dual-channel prompt assembly, and simulated clock progression.
2. **Connect a Live LLM (Optional):** Open **Model Settings** in the bottom-left corner and configure any OpenAI-compatible Chat Completions endpoint (e.g., DeepSeek API) and an optional `/embeddings` endpoint (falls back smoothly to local Chinese topic + bigram matching when unset). API keys stay in memory by default; saving locally writes to the git-ignored `data/settings.json`.

> **Note:** Yuyi listens strictly on `127.0.0.1` as a single-user local research prototype with no multi-user authentication.

---

## Isolated Memory Strategies

| Workspace Strategy | Cross-Session Behavior |
| --- | --- |
| `lifecycle` | Selective decay, probabilistic episode fading, tentative-to-confirmed habits, multi-source impression consolidation, three-tier timeline, dual-channel restraint, session cooldowns, and explicit archive recall. |
| `summary` | Bounded rolling summary compressed from shared candidates; no time-based auto-archiving. |
| `none` | Current session recent window only (no cross-session extraction or recall). |

Each workspace isolates its own messages, memories, simulated clock, and logs under a unified 6,000-byte cross-session memory budget.

---

## Verification & Replay Scripts

```bash
# Run automated unit and regression tests
.\.venv\Scripts\python.exe -m pytest

# Offline mechanism check (binary archive threshold baseline)
.\.venv\Scripts\python.exe scripts/run_checks.py

# Multi-strategy offline trajectory comparison (default: probabilistic episode fading)
.\.venv\Scripts\python.exe scripts/compare_strategies.py
.\.venv\Scripts\python.exe scripts/compare_strategies.py --episode-fade binary

# Optional live-LLM blind comparison (requires configured API settings)
.\.venv\Scripts\python.exe scripts/compare_strategies.py --live
```

- **Current Status (v0.2.0):** **70 automated unit/regression tests (`pytest`)**, offline mechanism checks, and multi-viewport Playwright UI layout checks pass; live DeepSeek API connectivity has been verified. Formal live-LLM comparative ablations and human evaluations are currently in progress—this repository does not yet claim empirical gains over existing baselines.

---

## Repository Structure

| Path | Responsibility |
| --- | --- |
| `yuyi/models.py` | Strict Pydantic schemas for candidate memories, open loops, consolidations, and API payloads |
| `yuyi/store.py` | SQLite3 persistence layer (12 tables: messages, memories, sources, changes, cooldowns, rejections, timeline, mind buffer) |
| `yuyi/memory.py` | Verbatim provenance check, decay/fading math, reinforcement, consolidation, hybrid retrieval, cooldown & blocklist gates |
| `yuyi/timeline.py` | Multi-resolution chronological timeline (0–24h verbatim + 1–14d daily footprints) |
| `yuyi/proactive.py` | Mind Buffer open-loop lifecycle and `SPEAK` / `NO_REPLY` restraint gate |
| `yuyi/provider.py` | OpenAI-compatible LLM & Embedding clients, structured extraction/consolidation prompts, and offline rule demo |
| `yuyi/service.py` | Turn orchestration, dual-channel context packing, audit logging, and safe per-session deletion |
| `yuyi/app.py` & `yuyi/static/` | FastAPI HTTP API and zero-build vanilla HTML/CSS/JS frontend |
| `tests/` & `scripts/` | 70 automated tests, offline replay checks, and Playwright layout checks |
