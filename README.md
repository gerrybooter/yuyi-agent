[English](README.md) | [日本語](README.ja.md) | [中文](README.zh-CN.md)

# Yuyi Agent · 余忆

**When should a conversational agent bring up an old memory?** A person working late may just want to vent. If they ask about a lunch they mentioned last month, the original words matter. Yuyi lets you inspect the information the model received in each case.

A single-user research prototype built with Python, FastAPI, SQLite and vanilla JavaScript. Version 0.6.1 supports Chinese, English and Japanese interfaces. The mascot and minimal layouts share the same memory engine. New users and new workspaces default to **`holistic`** (periodic overall understanding backed by decaying, source-linked memory cards); legacy `lifecycle`, `summary`, and `none` remain available in developer mode as research controls without migrating existing workspaces.

![Yuyi in English, with synthetic chat titles](assets/chat-preview.png)

## Try it locally

On Windows, double-click **启动余忆.cmd**. The launcher sets up a virtual environment, starts the local server and opens a browser. For manual setup, use Python 3.11 or later.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
~~~

Open the local address printed by the launcher. Add `?lang=en` or `?lang=ja`, or use the sliders icon at the top right to switch languages, change appearance, view **Yuyi's impressions** (directly inside user mode), or toggle **Developer mode**. The chat composer also includes explicit per-turn switches (**Don't bring up the past** and **This message only**). The moon button switches between light and dark themes.

1. In developer mode, choose **Try holistic demo** from **Saved Memories** (the v0.6.0 primary track). This creates an isolated offline `holistic` workspace containing 4 evolving understanding blocks (preserving counter-evidence and situational boundaries) plus archived history; send the pre-filled recall query to inspect controlled read-only lookup and verbatim source quotes.
2. You can also choose **Try Demo** in the top bar (legacy `lifecycle` control) to inspect a synthetic exam experience and a listening preference: send the suggested Chinese message, then advance the simulated clock to **90 days** (an ordinary item at `importance = 0.9` crosses the `0.18` archive threshold around day 65 without reinforcement; day 90 is a clear demo checkpoint at strength `0.095`), open a new conversation and ask **你还记得我之前说过的考试吗？** to inspect archived source retrieval.
3. For the frozen v0.4.0 cross-topic control demo, switch to a `lifecycle` workspace in developer mode and choose **Try cross-topic demo**.

Offline demos use fixed local rules (explicitly labeled in replies and incurring 0 API calls) — they verify system flow, not real LLM quality or human preference. For live chat, leave the sample workspace and configure an OpenAI-compatible chat endpoint in **Model settings**. An optional embedding endpoint supports semantic retrieval; without embeddings, retrieval uses local lexical and topic matching.

## How memory works

| Workspace | Cross-session behavior |
| --- | --- |
| `holistic` | *(v0.6.0 default)* Periodically reviews multi-turn conversations into 4 evolving understanding blocks and multi-quote episode cards (backed by decay/archiving) within a 10,000-character memory-context budget, using model-driven semantic judgment and controlled read-only lookup (native tool calling with automatic JSON fallback). |
| `lifecycle` | *(Frozen research control)* Extract source-linked cards, decay strength, consolidate related episodes, optionally derive bounded cross-topic cues, and select context within 6,000 UTF-8 bytes. |
| `summary` | *(Research control)* Rebuild a bounded rolling summary from current candidates when they change. No time-based archiving. |
| `none` | *(Research control)* Keep the recent window of this conversation only. |

- User messages and memory cards are stored separately. A valid schema and a matching quote help identify the source. A summary may still misinterpret that source.
- Ordinary items start at strength `0.35 + 0.65 × importance`, with half-life `3 + 27 × importance` days. An item below `0.18` is archived at maintenance (for example, an unreinforced `importance = 0.9` item starts at `0.935` with a `27.3`-day half-life and crosses `0.18` around day 65; day 90 is used in demos as a clear checkpoint). Between `0.18` and `0.45`, routine access to single episodes in `lifecycle` passes a seeded probability check. Explicit recall bypasses that check and may retrieve archived records.
- Repeated retrieval never strengthens an item. Multiple quotes describing the same multi-turn episode share one `event_id` and count as a single experience rather than repeated reinforcement. Automatic reinforcement requires a new independent source spaced at least 12 hours apart.
- Deleting a card leaves the original conversation and historical debug snapshots while recording a backflow blocklist entry. Archiving retains the record for explicit lookup. Deleting a session removes that conversation locally and invalidates derived notes/impressions; it does not erase copies in other conversations, exports, backups, or third-party provider logs.

### What changed in 0.6.0–0.6.1

- **`holistic` as the primary product line & persistent turn-level controls**: Fresh installs and `POST /api/workspaces` default to `holistic`, while existing legacy workspaces keep their original strategy unchanged. Normal users get a single clean entry (**Yuyi's impressions** stays in user mode) plus explicit per-turn composer controls (**Don't bring up the past** / **This message only**) that apply across `holistic`, `lifecycle`, and `summary`, persist on every turn (including failed turns, retries, regenerations, and refreshes), and take the stricter boundary when combined with natural-language instructions.
- **Multi-turn episodes, atomic commits & resumable chronological batching**: Periodic review can group related turns into one episode card carrying multiple verified quotes under a shared `event_id` (only merging unambiguous matching quotes so two distinct facts in the same sentence stay separate, retiring stale embeddings on rewrite, and protecting manual edits/deletions), return `unchanged: true`, and preserve valid untouched blocks on partial/episodes-only updates. Rebuilds after exclusion or >40 unreviewed messages advance batch-by-batch without looping on Batch 1 or leaking future-batch cards, committing cards and review state atomically. Prompts forbid guessing unstated demographics (such as gender) or motives in both review and extraction.
- **Model-driven semantic judgment + controlled boundaries**: Removed 8 rigid keyword-routing regexes from the production `holistic` path while keeping deterministic enforcement of user controls, source exclusions (preserving unambiguous disjoint sibling spans without leaking blocked text), and quote verification. Live `holistic` chat supports single-pass read-only function calling (`search_past_memory`, max 1 round, max 2 queries, strict argument validation, zero SQL) with automatic fallback to the controlled JSON lookup gate on tool-unsupported providers.
- **Strict single-variable ablations**: `scripts/compare_holistic.py` supports `--ablation product` (end-to-end `lifecycle` vs `holistic`, with `--with-embeddings` option and profile snapshot auditing), `--ablation notes` (freezing non-note context before masking notes only, asserting prompt equality outside the 4 blocks), and `--ablation mention` (freezing context and lookup, toggling only `free` vs `restrained` and skipping post-hoc style rewrites so the audited prompt matches what the model receives).

### What changed in 0.4.0

- **Evidence-backed cross-topic profile (`yuyi/profile.py`)**: Alongside event-level memory cards, `lifecycle` workspaces can derive a short, inspectable overview of recurring interaction cues (for example, frequently asking for evidence and derivations, or preferring concrete examples) from user messages stored in `profile_signals`. In live mode, candidate observations piggyback on the existing extraction pass with no extra per-turn model calls; every quote is verified verbatim against the user's message.
- **Thresholds, precedence and easy rollback**: A stated lasting preference can apply after one message (180-day window); an inferred cue requires at least 3 distinct observations spaced at least 12 hours apart (90-day window). Explicit recall queries bypass inferred traits, temporary mood/style overrides take priority over past patterns (while casual phrasing like asking for a mystery movie tonight still allows cross-topic cues), and domain-scoped stated preferences override general work-style inferences. Turning off **Use across topics** switches the workspace back to card-only mode (`v0.3.1`) while keeping existing evidence intact.
- **Source removal and shared budget**: Profile guidance is capped at 1,200 UTF-8 bytes inside the same 6,000-byte long-term context budget, and shares `SELF_VOICE` only when enabled in V2 mode. Users can inspect every supporting quote, exclude any message from the profile without deleting the chat, or opt in to scan eligible legacy messages locally without model calls. Editing, retracting, or deleting a source card—or deleting its session—also removes its `profile_signals`.
- **Cross-topic demo and replay**: Added `POST /api/demo/profile` (offline cross-topic demo) and `scripts/compare_profiles.py` with `experiments/profile_transfer.json` to compare card-only, user-message summary, and evidence-backed profile across a new topic, a temporary override, and a domain preference correction.

### What changed in 0.3.1

- A corrected or withdrawn source can also invalidate a second card that quotes the same passage and assistant views traced to that turn or its context. Recent chat and proactive follow-ups use the same history cutoff. The prototype cannot identify every paraphrase copied into other messages.
- A small Chinese rule recognizes explicit feedback about listening during a vent. It aligns equivalent keys and can supply a missing candidate. A one-off request or retelling does not count as independent reinforcement. Inspect `habit_report` to see how an item was processed.
- An impression can carry one coarse situation, such as time pressure, when at least two distinct episodes support it. Raw names in the summary stay out of this cue. Other sources can still supply details. If deleting the first source changes a shared card, the old vector is dropped and the UI indicates when to backfill it.

## Checks and controlled replay

~~~powershell
.\.venv\Scripts\python.exe -m pytest
.\.venv\Scripts\python.exe scripts/run_checks.py
.\.venv\Scripts\python.exe scripts/compare_strategies.py
.\.venv\Scripts\python.exe scripts/compare_strategies.py --episode-fade binary
.\.venv\Scripts\python.exe scripts/compare_strategies.py --study mention
.\.venv\Scripts\python.exe scripts/compare_profiles.py --seed 42
.\.venv\Scripts\python.exe scripts/compare_holistic.py --seed 42
.\.venv\Scripts\python.exe scripts/compare_holistic.py --ablation notes --seed 42
.\.venv\Scripts\python.exe scripts/compare_holistic.py --ablation mention --seed 42
~~~

Use `--study memory` for the four conditions, `--study lifecycle` to exercise just one strategy, or `--study mention` to hold the original dialogue fixed and vary one instruction about referring to the past. The last mode bypasses retrieval and rewriting. Offline it checks the prompt pair. With `--live` it requests two independent replies per question. Scoring user preferences requires a separate evaluation.

The replay builds one history per synthetic trajectory. Independent probes compare a summary snapshot, flat retrieval, lifecycle retrieval and a plain rendering of the same lifecycle cards. No probe or expected answer is used to construct history. Recent dialogue, proactive messages, daily notes and multi-turn cooldowns are excluded from these probes. The seed fixes presentation order and episode draws for identical records. Live model outputs can vary.

Each run gets its own directory under `artifacts/`. Inspect `audit.json` for context, selection decisions and per-stage usage. A live run also produces a separate `blind.md` containing only the histories, questions and shuffled replies.

Optional UI checks use Chrome, Playwright and an isolated offline database.

~~~powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-ui.txt
.\.venv\Scripts\python.exe scripts/check_layout.py
~~~

Optional live replay uses saved model credentials, sends synthetic data to configured services and may incur charges. The cap counts attempts across chat and embedding calls.

~~~powershell
.\.venv\Scripts\python.exe scripts/compare_strategies.py --live --max-calls 60 --seed 42
.\.venv\Scripts\python.exe scripts/compare_profiles.py --live --max-calls 32 --seed 42
.\.venv\Scripts\python.exe scripts/compare_holistic.py --live --max-calls 96 --seed 42
~~~

Synthetic checks establish how the implementation behaves. They do not establish a human preference or an improvement in long-term interaction.

## Data and scope

The server binds to loopback and has no multi-user authentication. Do not expose it as a public service. Messages, memories and diagnostic traces are stored locally. Live mode sends relevant text to the configured model providers. **Remember key** stores credentials in the local `data/settings.json` file. Keep the data directory, configuration, keys and private reports out of Git. Optional proactive follow-ups, semantic selection and RSS reading are separate from the controlled replay.

## Repository Structure

| Path | Responsibility |
| --- | --- |
| `yuyi/models.py` | Strict Pydantic schemas for candidate memories, consolidations, and API payloads |
| `yuyi/store.py` | SQLite3 persistence layer separating raw messages, memories, verbatim sources, cooldowns, blocklists, and audit logs |
| `yuyi/cues.py` | Communication preference alignment and repeated situational cues |
| `yuyi/profile.py` | Source-backed cross-topic interaction profile, precedence rules, and legacy local import |
| `yuyi/holistic.py` | *(v0.6.0 default)* Four-block holistic review, multi-quote episode synthesis, chronological >40-msg batching, read-only tool definition, and controlled lookup |
| `yuyi/memory.py` | Verbatim provenance check, decay/fading math, independent reinforcement, consolidation, hybrid retrieval, cooldown & blocklist gates |
| `yuyi/timeline.py` | Recent cross-session temporal context (0–24h verbatim) and optional cached daily footprints (1–14d) |
| `yuyi/proactive.py` | *(Optional extension)* Mind Buffer open-loop tracker and `SPEAK` / `NO_REPLY` restraint gate |
| `yuyi/persona.py` | Stable dialogue instructions and style checks |
| `yuyi/provider.py` | OpenAI-compatible LLM & Embedding clients, structured extraction/consolidation prompts, and offline rule demo |
| `yuyi/service.py` | Turn orchestration, memory context assembly, audit logging, and session deletion and impression invalidation |
| `yuyi/app.py` & `yuyi/static/` | FastAPI HTTP API and zero-build vanilla HTML/CSS/JS frontend |
| `tests/` & `scripts/` | Automated tests, offline replay checks, and Playwright layout checks |
