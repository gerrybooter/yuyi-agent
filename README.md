[English](README.md) | [日本語](README.ja.md) | [中文](README.zh-CN.md)

# Yuyi Agent · 余忆

**When should a conversational agent bring up an old memory?** A person working late may just want to vent. If they ask about a lunch they mentioned last month, the original words matter. Yuyi lets you inspect the information the model received in each case.

A single-user research prototype built with Python, FastAPI, SQLite and vanilla JavaScript. Version 0.5.3 supports Chinese, English and Japanese interfaces. The mascot and minimal layouts share the same memory engine.

![Yuyi in English, with synthetic chat titles](assets/chat-preview.png)

## Try it locally

On Windows, double-click **启动余忆.cmd**. The launcher sets up a virtual environment, starts the local server and opens a browser. For manual setup, use Python 3.11 or later.

~~~powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run.py
~~~

Open the local address printed by the launcher. Add `?lang=en` or `?lang=ja`, or use the sliders icon at the top right to switch languages, change appearance or enter developer mode. The moon button switches between light and dark themes.

1. In developer mode, choose **Try Demo**. This creates a separate workspace with a synthetic exam experience and a preference about listening. Newly created demo workspaces use offline rules even if a model is configured.
2. Send the suggested Chinese message. Inspect the context below the reply. The listening preference is a cue for tone.
3. Advance the simulated clock by **90 days**, open another conversation in this workspace and ask **你还记得我之前说过的考试吗？** Inspect the archived source quote. After only 30 days this example is still active.

Follow the three steps at the top of the demo workbench. The first button advances only the demo clock. The next opens a new conversation with a question ready for you to review and send.

To try the v0.4.0 cross-topic demo offline, open the top-right sliders → **Shared history · Developer view** → **Try cross-topic demo**. Send the pre-filled movie question (after three prior reasoning chats, with zero film cards), inspect the context, then turn off **Use across topics** to compare with card-only mode in a new chat.

To try the v0.5.0 holistic synergy demo offline, open **Saved Memories** in developer mode and choose **Try holistic demo**. This creates an isolated `holistic` workspace containing 4 evolving understanding blocks (preserving both counter-evidence and situational boundaries) plus archived history; send the pre-filled recall query to observe controlled Agentic DB Lookup and inspect every verified source quote.

Offline replies use fixed rules. For live chat, leave the sample workspace and configure an OpenAI-compatible chat endpoint in **Model settings**. An optional embedding endpoint supports semantic retrieval. Without embeddings, retrieval uses local lexical and topic matching.

## How memory works

| Workspace | Cross-session behavior |
| --- | --- |
| `lifecycle` | Extract source-linked items, decay strength, consolidate related episodes and select context for each turn. |
| `holistic` | *(v0.5.0 experimental)* Maintain 4 periodic evolving understanding blocks (user, relationship, self, recent digest) alongside decaying cards and controlled on-demand database lookup within a unified 10,000-character budget. |
| `summary` | Rebuild a bounded summary from current candidates when they change. No time-based archiving. |
| `none` | Keep the recent window of this conversation only. |

- User messages and memory cards are stored separately. A valid schema and a matching quote help identify the source. A summary may still misinterpret that source.
- Ordinary items start at strength `0.35 + 0.65 × importance`, with half-life `3 + 27 × importance` days. An item below 0.18 is archived at maintenance. Between 0.18 and 0.45, routine access to single episodes passes a seeded probability check. Explicit recall bypasses that check and may retrieve up to two archived items. A lexical match against a source can rescue a weak semantic match.
- Repeated retrieval never strengthens an item. Automatic reinforcement requires a new source at least 12 hours after the previous independent one. Three distinct episodes on a topic, spaced at least 12 hours apart, may form an impression. These are engineering heuristics.
- The long-term block is capped at 6,000 UTF-8 bytes. It can include implicit communication preferences, broad familiar topics, specific events and prior assistant views. A non-habit card normally cools down for up to three turns within two hours in the same conversation. Selection does not prove that the model mentioned a memory. Recent messages and optional timeline summaries have separate limits.
- Editing, withdrawing or deleting a source episode invalidates dependent impressions. The remaining evidence can be reconsidered during a later chat. Archiving retains the record. Deleting a card leaves the original conversation and historical debug snapshots. Deleting a session removes that conversation and invalidates its derived impressions. This is not a guarantee of erasure from other conversations, exports, backups or provider logs.

### What changed in 0.5.3

- **Complete exclusion & race-proof background reviews (`yuyi/holistic.py`, `yuyi/service.py`)**: Unified excluded-source resolution (`_blocked_message_sets`) so excluding a user turn also blocks paired assistant replies and derived `agent_stance` cards across reviews, lookups, and extraction (while keeping manual card edits intact when independent sources remain). Background reviews now track a monotonic invalidation sequence, re-verify quotes against live database rows on commit, schedule one coalesced rebuild after mid-flight retries/exclusions, preserve concurrent unreviewed turn counts, and surface background status/errors in `GET /api/workspaces/{id}/holistic` and the UI.
- **Explicit refusal precedence & single-source expression rules (`yuyi/holistic.py`, `yuyi/persona.py`)**: Explicit user requests not to mention or reference the past (`NO_PAST_MENTION_POLICY` / `no_past_context`), vent-only requests, concrete object issues, and casual dinner questions now strictly override reflective companion mentions, with non-contradictory single-source prompt rules.
- **Strict malformed-quote handling, content-pure lookup, and audit integrity (`yuyi/provider.py`, `yuyi/models.py`, `yuyi/holistic.py`, `scripts/compare_holistic.py`)**: Quotes missing `message_id`/`quote` or exceeding limits are flagged instead of silently stripped, rejecting only the tainted claim (and flat `self_model` requires verified evidence). Exact DB lookup now distinguishes past recall containing movie/book words from new recommendations, supports role-labeled assistant recall, and removes the global `habit` 0.50 floor score so unrelated habits never leak into factual lookups. `scripts/compare_holistic.py` now records per-turn build and per-probe call failures/warnings separately.

### What changed in 0.5.2

- **Colloquial recall & strict greeting classification (`yuyi/holistic.py`)**: Restricted the `minimal` tier strictly to explicit greetings and short acknowledgments so substantive short messages (such as milestone news or self-doubt) never downgrade to minimal, and expanded colloquial recall detection so everyday phrasings (like `"我为啥不用纸质手账了？"`) reach Agentic DB Lookup cleanly.
- **Atomic claim verification & full exclusion isolation (`yuyi/holistic.py`, `yuyi/service.py`)**: Every quote attached to a claim must pass verbatim verification—if even one quote fails, the entire claim is dropped (and legacy flat responses cannot borrow stale evidence across edits). Excluding a user message also blocks its paired assistant reply from re-entering reviews, retracted card text never appears in lifecycle notices, and regenerating a cited assistant reply (`retry_turn`) immediately invalidates stale holistic blocks.
- **Balanced companion mention policy & non-blocking background review (`yuyi/persona.py`, `yuyi/service.py`, `yuyi/app.py`)**: Added a dedicated `COMPANION_MENTION_POLICY` for self-doubt and reflective turns in `holistic` spaces (allowing natural mention of one concrete prior experience as friend-style counter-evidence while keeping recommendations implicit and `lifecycle` unchanged). Routine live reviews now run asynchronously in a background thread after the reply returns (with race-condition guards) so users never wait on 30-second periodic consolidations.

### What changed in 0.5.1

- **Grounded claims & strict exclusion boundaries (`yuyi/holistic.py`, `yuyi/models.py`, `yuyi/memory.py`)**: Holistic reviews now output per-claim objects (`claims`) where each claim is bound directly to 1–3 verbatim message quotes; any claim whose quotes fail verbatim verification is dropped before storage (and legacy flat responses without verified section evidence are also blocked). Excluding a message now blocks both the raw message and cards derived from it across reviews and lookups, while retracting or superseding one card blocks only that card's source messages instead of wiping unrelated earlier history.
- **Card lifecycle inheritance & scene-tiered context (`minimal` / `focused` / `full`)**: Periodic reviews receive card strength, age, archived status, and recent revision notices so decayed trivia fades out of Block ④ and revised habits supersede outdated claims. Context injection adapts to the turn: greetings (`minimal`) skip heavy user blocks and lookup calls, recommendations (`focused`) enforce implicitness restraint and suspend past habits on temporary overrides, and deep reflection or recall queries (`full`) use all four blocks plus controlled DB lookup.
- **Uncontaminated 95-day comparison benchmark**: Replaced domain-hinted prompts with general epistemic rules, fixed `--max-calls` in `scripts/compare_holistic.py` to enforce a strict shared budget across strategies, and updated `experiments/holistic_eval.json` to a 95-day 12-session benchmark testing zero-film-mention cross-topic transfer, true archived Day 0 lookup, unhinted counter-evidence, and belief revision.

### What changed in 0.5.0

- **Switchable holistic synergy strategy (`holistic`, `yuyi/holistic.py`)**: Adds an isolated fourth workspace strategy that combines four periodically reviewed free-form blocks (*User model with situational scope & counter-evidence*, *Relationship model*, *Self model*, and *Recent digest*) with the existing decaying/archiving card store. Existing `lifecycle` (v0.4.0 / v0.3.1), `summary`, and `none` workspaces remain unchanged and switchable.
- **Unified 10,000-character budget & verbatim quote verification**: Every 5 turns (or on demand), a structured review updates the four blocks (`1,500 + 1,000 + 1,000 + 1,000` char caps) and attaches verbatim quotes verified against `messages`; unverified quotes are dropped with warnings. Already-reviewed history stays compressed in Block ④ while unreviewed cross-session turns dynamically share remaining space up to 10,000 characters.
- **Controlled Agentic DB Lookup**: When compressed or archived history exists outside the active verbatim window, a bounded decision step can issue at most 2 queries (up to 1,500 chars returned) over active/archived cards and valid raw messages. Excluding an evidence quote, editing/retracting/deleting a source card, or deleting a session immediately clears stale holistic text and blocks leaked backflow across both blocks and lookup.
- **Demo, tests & head-to-head replay**: Added `POST /api/demo/holistic`, `GET/POST /api/workspaces/{id}/holistic*`, `tests/test_holistic.py`, and `scripts/compare_holistic.py` with `experiments/holistic_eval.json` to compare `lifecycle` (v0.4.0) against `holistic` (v0.5.0) on identical synthetic histories—tracking both synthesis quality and the larger per-turn context/call trade-off.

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
| `yuyi/holistic.py` | *(v0.5.0 experimental)* Four-block holistic understanding review, unified 10k-char dynamic budget, and controlled Agentic DB Lookup |
| `yuyi/memory.py` | Verbatim provenance check, decay/fading math, independent reinforcement, consolidation, hybrid retrieval, cooldown & blocklist gates |
| `yuyi/timeline.py` | Recent cross-session temporal context (0–24h verbatim) and optional cached daily footprints (1–14d) |
| `yuyi/proactive.py` | *(Optional extension)* Mind Buffer open-loop tracker and `SPEAK` / `NO_REPLY` restraint gate |
| `yuyi/persona.py` | Stable dialogue instructions and style checks |
| `yuyi/provider.py` | OpenAI-compatible LLM & Embedding clients, structured extraction/consolidation prompts, and offline rule demo |
| `yuyi/service.py` | Turn orchestration, memory context assembly, audit logging, and session deletion and impression invalidation |
| `yuyi/app.py` & `yuyi/static/` | FastAPI HTTP API and zero-build vanilla HTML/CSS/JS frontend |
| `tests/` & `scripts/` | Automated tests, offline replay checks, and Playwright layout checks |
