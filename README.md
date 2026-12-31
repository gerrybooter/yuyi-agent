[English](README.md) | [日本語](README.ja.md) | [中文](README.zh-CN.md)

# Yuyi Agent · 余忆

**When should a conversational agent bring up an old memory?** A person working late may just want to vent. If they ask about a lunch they mentioned last month, the original words matter. Yuyi lets you inspect the information the model received in each case.

A single-user research prototype built with Python, FastAPI, SQLite and vanilla JavaScript. Version 0.9.1 supports Chinese, English and Japanese interfaces. The mascot and minimal layouts share the same memory engine. New users and new ordinary `holistic` workspaces default to the **`v0.9.1` mainline** (single foreground reply on ordinary turns, periodic whole-exchange review, ongoing life threads, and a dynamically generated 4th section **Recent & Ongoing**); existing legacy spaces (`standard`, `lifecycle`, `summary`, `none`) remain untouched and switchable without silent migration.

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
| `holistic` | *(v0.9.1 default)* Periodically reviews multi-turn conversations into 4 evolving understanding blocks and multi-quote episode cards (backed by decay/archiving) within a 10,000-character memory-context budget, using model-driven semantic judgment and controlled read-only lookup (native tool calling with automatic JSON fallback). |
| `lifecycle` | *(Frozen research control)* Extract source-linked cards, decay strength, consolidate related episodes, optionally derive bounded cross-topic cues, and select context within 6,000 UTF-8 bytes. |
| `summary` | *(Research control)* Rebuild a bounded rolling summary from current candidates when they change. No time-based archiving. |
| `none` | *(Research control)* Keep the recent window of this conversation only. |

- User messages and memory cards are stored separately. A valid schema and a matching quote help identify the source. A summary may still misinterpret that source.
- Ordinary items start at strength `0.35 + 0.65 × importance`, with half-life `3 + 27 × importance` days. An item below `0.18` is archived at maintenance (for example, an unreinforced `importance = 0.9` item starts at `0.935` with a `27.3`-day half-life and crosses `0.18` around day 65; day 90 is used in demos as a clear checkpoint). Between `0.18` and `0.45`, routine access to single episodes in `lifecycle` passes a seeded probability check. Explicit recall bypasses that check and may retrieve archived records.
- Repeated retrieval never strengthens an item. Multiple quotes describing the same multi-turn episode share one `event_id` and count as a single experience rather than repeated reinforcement. Automatic reinforcement requires a new independent source spaced at least 12 hours apart.
- Deleting a card leaves the original conversation and historical debug snapshots while recording a backflow blocklist entry. Archiving retains the record for explicit lookup. Deleting a session removes that conversation locally and invalidates derived notes/impressions; it does not erase copies in other conversations, exports, backups, or third-party provider logs.

### What changed in 0.9.1

- The usual window is 30 minutes. A direct continuation cue can recover up to three exchanges within two hours. A waiting cue may bring back the last unreviewed exchange within 12 hours when it uniquely identifies a pending submission or wait and no other ongoing thread competes. Existing source controls and the 6,000-character cap still apply.
- “Don't mention past” permits internal background and up to two exchanges from this chat within five minutes, with lookup disabled. “Current message only” excludes all history.
- Review checks the subject, object and timing of self-reports before inferring habits. Run `python -m pytest tests/test_v091.py` for synthetic examples. These language heuristics can still miss cues.

### What changed in 0.9.0

In a mainline workspace, switch chats after several turns and ask what you were just discussing. The developer view reports how many turns came from other chats and how many events lacked a strong cue.

- Recent dialogue has a separate budget of 10 complete exchanges, 6,000 characters and 30 minutes. The window contracts over time and on explicit topic changes. Review completion does not clear it.
- Review may skip routine exchanges and keep concise shared experiences. New episodes with importance p ≤ 0.25 and no linked ongoing thread use a half-life of 1 + 20p hours. Existing cards keep their stored parameters.
- Section 4 is an overview. Reply selection considers cues, retention, short-term accessibility (five-minute half-life) and duplicate evidence within 1,000 characters. Targeted recall can include up to two follow-up user messages from the same chat within five minutes.
- New behavioral generalizations are checked against self-reports and evidence across time. The thresholds and language heuristics are provisional. Run `python -m pytest tests/test_v090.py` for synthetic checks.

### What changed in 0.8.0

- **Finalized single product mainline & legacy isolation**: New installs and newly created `holistic` workspaces default to the streamlined single-call foreground path with periodic batch review and backend independent-evidence reinforcement (`holistic_mode='candidate_b'`). Existing spaces retain their original strategy (`standard` / `lifecycle` / `summary` / `none`) untouched; users can create and switch to a clean new space from **Model settings → Active Chat Space → New Mainline Space** (with an unsaved run-mode guard so switching between offline demo and API never accidentally uses the old mode).
- **Ongoing threads & dynamic 4th section ("Recent & Ongoing")**: Added per-workspace `ongoing_threads` tracking inspired by separating long-running life events from finished trivia. A single review pass atomically commits consolidated episodes, thread updates, optional review reminders (anchored to original message timestamps; expired reminders are never backfilled), and source-verified claims. The 4th impression block dynamically renders **Ongoing matters** (with last-confirmed date and explicit unknown-outcome handling) and **Recent events** within a shared budget, omits empty subsections, suppresses stale unrelated threads (>21 days) in casual chat, prioritizes same-turn declarative updates over stale waiting states, never resolves a thread on a pure question, and recomputes or hides threads live when supporting sources are excluded or deleted.

### What changed in 0.6.0–0.6.3

- **v0.6.3 provenance, time-boundary & single-snapshot hardening**:
  - **Strict alias permissions & evidence-verified card linking**: Allowed turn aliases (`[N1]`, `[N2]`) are now generated strictly from structured claims actually packed within section/total budgets (never regex-scanning claim text, so literal `[N4]` in prose cannot grant access). Each claim carries a persistent `claim_id`, and turn aliases bind to `(claim_id, state_version, quote_sigs)` so re-ordered, rewritten, cross-workspace, or newly excluded claims are rejected instead of resolving a different claim under the same alias; UI no longer presents `N1` as a permanent ID. Explicit `card_ids` from review outputs are verified against matching source quotes before binding.
  - **Merge-archive lineage & unreviewed/same-session freshness**: Distinguished episode-consolidation `superseded` cards (`holistic_episode_consolidated` -> merged card lineage) from real user corrections/retractions, so archiving a merged episode on day 90 keeps blocks 1–3 intact while fading block 4 (`recent_digest`), and real corrections/retractions remain blocked. Separated pending-review queuing from daily casual injection so stale unreviewed cross-session messages and long-gap same-session messages exit casual context while remaining queued for review and searchable on explicit recall.
  - **Match-centered long-message snippets & conservative basis labels**: `controlled_search` now returns match-centered snippets with message ID and character span, preserving surrounding subject/negation and end-of-message corrections (e.g., *"I got that backwards"*), and never labels a card summary as a verbatim quote when no verbatim source quote is available. UI labels claim provenance conservatively (*User quote / Yuyi summary / Yuyi's view / Tentative inference*, reserving *User confirmed* for real user confirmation), downgrades quotes that truncate clause-leading subject/negation, preserves untouched claims across incremental reviews via stable `claim_id` with audit logs (`retract_claim_ids` / `replace_sections`), and consolidates per-turn reads into a single `build_turn_snapshot` (reducing full message-table scans on minimal greetings from 6 to 1).

- **`holistic` as the primary product line, transparent space selection & persistent turn controls**: Fresh installs and `POST /api/workspaces` default to `holistic`, while existing legacy workspaces keep their original strategy unchanged. Normal users can see and switch their **Active Chat Space** in settings (with short labels like *Holistic* / *Legacy Cards*), receive a one-time dismissible prompt when an existing `holistic` space is available alongside a legacy `lifecycle` space (never silently migrating or auto-picking among multiple private spaces), view **Yuyi's impressions** inside user mode with explicit status and per-claim expandable sources, and use explicit per-turn switches (**Don't bring up the past** / **This message only**) persisted across retries and refreshes.
- **Read-time archive fading for `recent_digest` & structured claims**: Structured claims are persisted in `holistic_state.claims_json` (with safe migration and a *Sources unverified* badge for legacy unstructured rows) and evaluated locally at read time (0 extra LLM calls). When all supporting cards of a short-term `recent_digest` item are `archived` (and no newer active evidence exists), or when a cardless item exceeds 30 days from its original message date (14–30 days downgraded with an explicit historical date), it automatically exits routine `recent_digest` injection while remaining searchable via `search_past_memory`. Long-term preferences and revisions in blocks 1–3 stay intact, same-sentence distinct facts do not cross-link, and review inputs preserve both head and tail on >600-char messages so end-of-message corrections survive.
- **On-demand `[N1]` quote lookup & attribution guards**: Rendered claims carry compact index IDs (`[N1]`, `[N2]`) in normal `holistic` turns (omitted in `no_past_mention` and `current_only`). The single read-only `search_past_memory` tool now supports both `note_ids` (max 3) and `queries` (max 2), re-verifying workspace, role, verbatim quotes, manual edits, and exclusions live in SQLite and rejecting fabricated or unauthorized IDs. Each claim is labeled honestly as *User fact*, *Yuyi's view*, or *Synthesized*, and prompts reinforce subject/negation/reversal attribution.
- **DashScope thinking adaptation & tightened tool fallback**: Added a single `adapt_reasoning_params()` adapter shared by plain and tool calls (never sent to `/embeddings`): on Alibaba Cloud DashScope (`*.aliyuncs.com`) endpoints, `none` sends `enable_thinking=false` (without `reasoning_effort`), `low`/`high`/`max` send `enable_thinking=true` + `reasoning_effort`, and legacy `medium` maps to `high` on V4.1 Flash while non-DashScope OpenAI-compatible endpoints pass `reasoning_effort` unchanged. Tightened `ToolsUnsupportedError` matching so invalid parameter 400s do not misclassify as tool-unsupported, and preserved protocol-required `reasoning_content` strictly in-memory within the same-turn tool followup (never logged or stored).
- **Research workbench clarity & strict single-variable ablations**: The workbench now presents a one-line per-strategy summary, separates long-term context, current window, cross-window material, and tool hits with explicit units, distinguishes visible vs. looked-up vs. heuristically-guessed mentions, and audits selected vs. submitted reasoning parameters without claiming provider confirmation. `scripts/compare_holistic.py` provides `--ablation product|notes|mention`.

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
