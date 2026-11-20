import json
import threading
from collections import defaultdict
from .store import uid, dumps
from .memory import MemoryEngine, CONTEXT_BYTES, pack, format_memory_for_reply, normalized
from .provider import ProviderError, should_extract_stance
from .persona import PERSONA_VERSIONS, format_familiarity_context
from .proactive import MindBuffer
from .timeline import TimelineEngine


def fit_text(text, budget=CONTEXT_BYTES):
    lines, used = [], 0
    for line in text.splitlines():
        size = len((line + "\n").encode("utf-8"))
        if used + size <= budget:
            lines.append(line)
            used += size
    return "\n".join(lines)


def companion_question_key(text):
    """忽略空格、标点、开头的“是”和句末语气词，其余内容逐字匹配。"""
    text = normalized(text)
    if not text.startswith("你") or not 3 <= len(text) <= 60:
        return ""
    return text[1:].removeprefix("是").rstrip("吗么呢呀啊")


def related_cross_session_exchange(history, question_key):
    """从时间窗内找最近一条重复提问，整对返回用户问题与余忆原话。"""
    replies = {
        (message["session_id"], message["request_id"]): message
        for message in history
        if message["role"] == "assistant" and message["request_id"]
    }
    for message in reversed(history):
        if message["role"] != "user" or companion_question_key(message["content"]) != question_key:
            continue
        reply = replies.get((message["session_id"], message["request_id"]))
        if reply:
            return [message, reply]
    return []


class ChatService:
    def __init__(self, store, provider, settings):
        self.store, self.provider, self.settings = store, provider, settings
        self.memory = MemoryEngine(store)
        self.proactive = MindBuffer(store)
        self.timeline = TimelineEngine(store)
        self.locks = defaultdict(threading.RLock)

    def chat(self, workspace_id, session_id, payload, config_override=None, *, smooth_episode_fade=True):
        with self.locks[workspace_id]:
            workspace = self.store.workspace(workspace_id)
            self.store.session(workspace_id, session_id)
            config = config_override or self.settings.snapshot()
            at = self.store.now(workspace_id)
            existing = self.store.one("SELECT * FROM turns WHERE workspace_id=? AND session_id=? AND request_id=?", (workspace_id, session_id, payload.request_id))
            if existing:
                original = self.store.one("SELECT content FROM messages WHERE id=?", (existing["user_message_id"],))
                if original["content"] != payload.content:
                    raise ValueError("同一个请求标识不能用于不同消息。")
                if existing["status"] == "completed":
                    message = self.store.one("SELECT * FROM messages WHERE id=?", (existing["assistant_message_id"],))
                    return {"message": message, "debug": json.loads(existing["debug_json"]), "cached": True}
                message_id, turn_id = existing["user_message_id"], existing["id"]
            else:
                message_id, turn_id = uid(), uid()
                with self.store.connect() as db:
                    db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (message_id, workspace_id, session_id, "user", payload.content, at, payload.request_id))
                    db.execute("INSERT INTO turns(id,workspace_id,session_id,request_id,user_message_id,status,created_at) VALUES(?,?,?,?,?,'pending',?)", (turn_id, workspace_id, session_id, payload.request_id, message_id, at))
                    db.execute("UPDATE sessions SET title=? WHERE id=? AND title='新的聊天'", (payload.content[:24], session_id))
            cutoff = self.store.one("""SELECT created_at FROM memory_changes WHERE workspace_id=? AND
              (action IN ('retracted','superseded','deleted') OR (action='user_edited' AND
              (json_extract(after_json,'$.status')='retracted' OR json_type(after_json,'$.content') IS NOT NULL)))
              ORDER BY rowid DESC LIMIT 1""", (workspace_id,))
            recent = [m for m in self.store.messages(workspace_id, session_id, limit=13)
                      if m["id"] != message_id and (not cutoff or m["created_at"] > cutoff["created_at"])]
            persona_mode = "v2_banter" if config.get("persona_mode") == "v2_direct" else config.get("persona_mode", "v2_banter")
            context_cutoff = cutoff["created_at"] if cutoff else None
            warnings, changed, consolidated_ids = [], [], []
            opened_loops, ext_resolved, auto_resolved = [], [], []
            try:
                if workspace["strategy"] != "none":
                    auto_resolved = self.proactive.handle_user_message_side_effects(workspace_id, payload.content, at)
                    pending_loops = [
                        {"key": item["loop_key"], "summary": item["summary"], "topic": item["topic"]}
                        for item in self.proactive.list_pending(workspace_id)
                    ]
                    known = [{k: m[k] for k in ["id", "kind", "memory_key", "content", "status"]}
                             for m in self.memory.list(workspace_id) if m["status"] in {"active", "archived"}]
                    try:
                        extraction = self.provider.extract(
                            workspace_id, payload.request_id, payload.content, recent, known, config,
                            existing_open_loops=pending_loops,
                        )
                        cand_embeddings = None
                        if extraction.memories and config.get("embedding_model", "").strip():
                            try:
                                texts_to_embed = [
                                    c.content + (" " + c.interaction_note if c.interaction_note else "")
                                    for c in extraction.memories
                                ]
                                cand_embeddings = self.provider.embed(workspace_id, payload.request_id, texts_to_embed, config)
                            except ProviderError as emb_exc:
                                warnings.append(str(emb_exc))
                        changed, rejected = self.memory.ingest(
                            workspace_id, message_id, extraction.memories,
                            auto_confirm=True, embeddings=cand_embeddings,
                        )
                        warnings += rejected
                        opened_loops, ext_resolved, loop_warnings = self.proactive.ingest_open_loops(
                            workspace_id, session_id, message_id, extraction.open_loops, at=at,
                        )
                        warnings += loop_warnings
                        if any(item.operation in {"correct", "retract"} for item in extraction.memories) and changed:
                            recent = []
                            context_cutoff = self.store.now(workspace_id)
                            self.proactive.sync_lifecycle(workspace_id, cutoff_created_at=context_cutoff)
                    except ProviderError as exc:
                        warnings.append(str(exc))

                    if workspace["strategy"] == "lifecycle":
                        for topic, episodes in self.memory.find_consolidation_candidates(workspace_id):
                            try:
                                item = self.provider.consolidate(workspace_id, payload.request_id, topic, episodes, config)
                                imp_emb = None
                                if config.get("embedding_model", "").strip():
                                    try:
                                        vecs = self.provider.embed(workspace_id, payload.request_id, [item.content], config)
                                        imp_emb = vecs[0] if vecs else None
                                    except ProviderError as emb_exc:
                                        warnings.append(str(emb_exc))
                                saved = self.memory.save_consolidation(workspace_id, topic, episodes, item, embedding=imp_emb)
                                if saved:
                                    consolidated_ids.append(saved["id"])
                            except ProviderError as exc:
                                warnings.append(str(exc))

                context, selected, retrieval_report = "", [], None
                if workspace["strategy"] == "lifecycle":
                    query_emb = None
                    retrieval_report = {}
                    has_searchable = any(m["status"] in {"active", "archived"} for m in self.memory.list(workspace_id))
                    if has_searchable and config.get("embedding_model", "").strip():
                        try:
                            vecs = self.provider.embed(workspace_id, payload.request_id, [payload.content], config)
                            query_emb = vecs[0] if vecs else None
                        except ProviderError as emb_exc:
                            warnings.append(str(emb_exc))
                    _, selected = self.memory.retrieve(
                        workspace_id, payload.content,
                        exclude_message_id=message_id, query_embedding=query_emb,
                        session_id=session_id,
                        episode_admission_seed=turn_id if smooth_episode_fade else None,
                        report=retrieval_report,
                    )
                    context = format_memory_for_reply(selected, budget=CONTEXT_BYTES)
                elif workspace["strategy"] == "summary":
                    records = [m for m in self.memory.list(workspace_id) if m["status"] == "active"]
                    workspace = self.store.workspace(workspace_id)
                    if workspace["summary_dirty"]:
                        try:
                            # 有界的候选输入。保留高重要性、习惯和近期内容，排除失效版本。
                            records.sort(key=lambda m: (m["kind"] in {"habit", "impression"}, m["importance"], m["updated_at"]), reverse=True)
                            _, summary_records = pack(records, budget=18000)
                            summary = self.provider.summarize(workspace_id, payload.request_id, summary_records, config)
                            context = fit_text(summary)
                            with self.store.connect() as db:
                                db.execute("UPDATE workspaces SET summary=?,summary_dirty=0 WHERE id=?", (context, workspace_id))
                        except ProviderError as exc:
                            warnings.append("摘要未更新：" + str(exc))
                            # 禁用旧摘要，避免在更正/撤回后继续使用已失效信息。
                            context = ""
                    else:
                        context = workspace["summary"]
                    selected = [m for m in records if m["content"] in context] if config["provider"] == "demo" else []
                cross_session_tail = []
                timeline_footprints = []
                question_key = companion_question_key(payload.content) if persona_mode != "v1_calm" else ""
                if workspace["strategy"] != "none":
                    if persona_mode == "v1_calm":
                        if len(recent) < 6:
                            cross_session_tail = self.store.recent_cross_session_messages(
                                workspace_id, session_id, at,
                                cutoff_created_at=context_cutoff,
                                limit=6,
                            )
                    else:
                        cross_session_tail = self.timeline.near_cross_session_messages(
                            workspace_id, session_id, at,
                            cutoff_created_at=context_cutoff,
                            question_key=question_key,
                            related_finder=related_cross_session_exchange,
                        )
                        timeline_footprints, fp_warnings = self.timeline.collect_mid_term_footprints(
                            workspace_id, payload.request_id, at, self.provider, config,
                            cutoff_created_at=context_cutoff,
                        )
                        warnings += fp_warnings
                familiarity = None
                familiarity_text = ""
                if workspace["strategy"] != "none" and persona_mode != "v1_calm":
                    familiarity = self.memory.interaction_profile(workspace_id)
                    familiarity_text = format_familiarity_context(familiarity)
                text = self.provider.reply(
                    workspace_id, payload.request_id, payload.content, recent, context, selected, config,
                    cross_session_tail=cross_session_tail,
                    familiarity_text=familiarity_text,
                    timeline_footprints=timeline_footprints,
                    now_iso=at,
                )
                reply_meta = self.provider.pop_reply_meta(payload.request_id) if hasattr(self.provider, "pop_reply_meta") else {}
                response_id = uid()
                at = self.store.now(workspace_id)
                turn_index = self.memory.next_turn_index(workspace_id, session_id)
                with self.store.connect() as db:
                    db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (response_id, workspace_id, session_id, "assistant", text, at, payload.request_id))
                if workspace["strategy"] == "lifecycle" and selected:
                    self.memory.record_delivered_recalls(
                        workspace_id, session_id, turn_index, selected,
                        explicit_recall=bool((retrieval_report or {}).get("explicit_recall")),
                        at=at,
                    )
                stance_ids: list[str] = []
                if (
                    workspace["strategy"] == "lifecycle"
                    and reply_meta.get("scene") != "identity"
                    and should_extract_stance(text)
                ):
                    try:
                        existing_stances = [
                            {k: m[k] for k in ["id", "memory_key", "content", "status"]}
                            for m in self.memory.list(workspace_id)
                            if m["kind"] == "agent_stance" and m["status"] in {"active", "archived"}
                        ]
                        stance_ext = self.provider.extract_agent_stance(
                            workspace_id, payload.request_id, payload.content, text, existing_stances, config,
                        )
                        stance_embs = None
                        if stance_ext.stances and config.get("embedding_model", "").strip():
                            try:
                                stance_embs = self.provider.embed(
                                    workspace_id, payload.request_id, [s.content for s in stance_ext.stances], config,
                                )
                            except ProviderError as emb_exc:
                                warnings.append(str(emb_exc))
                        stance_ids, stance_rejected = self.memory.ingest_agent_stances(
                            workspace_id, message_id, response_id, stance_ext.stances, embeddings=stance_embs,
                        )
                        warnings += stance_rejected
                    except ProviderError as exc:
                        warnings.append(str(exc))
                calls = self.store.rows("SELECT stage,provider,model,input_tokens,output_tokens,latency_ms,success FROM llm_calls WHERE workspace_id=? AND request_id=? ORDER BY rowid", (workspace_id, payload.request_id))
                debug = {
                    "strategy": workspace["strategy"],
                    "provider": config["provider"],
                    "model": config["model"] if config["provider"] == "api" else "rule-demo-v0.4",
                    "temperature": reply_meta.get("temperature"),
                    "memory_context": context,
                    "memory_bytes": len(context.encode("utf-8")),
                    "budget_bytes": CONTEXT_BYTES,
                    "selected_memories": [
                        {k: m.get(k) for k in ["id", "kind", "content", "scope", "habit_mode", "relevance",
                                              "score", "strength", "recalled_from_archive", "admission_probability"]}
                        for m in selected
                    ] if workspace["strategy"] == "lifecycle" else [],
                    "written_memory_ids": changed,
                    "consolidated_memory_ids": consolidated_ids,
                    "agent_stance_ids": stance_ids,
                    "buffered_open_loop_ids": opened_loops,
                    "resolved_open_loop_ids": list(dict.fromkeys(auto_resolved + ext_resolved)),
                    "familiarity": familiarity,
                    "retrieval_report": retrieval_report if workspace["strategy"] == "lifecycle" else None,
                    "warnings": warnings,
                    "calls": calls,
                    "recent_message_ids": [m["id"] for m in recent[-12:]],
                    "cross_session_tail_ids": [m["id"] for m in cross_session_tail],
                    "timeline_footprints": [
                        {k: fp[k] for k in ["day_key", "vibe", "summary", "message_count", "source_kind"]}
                        for fp in timeline_footprints
                    ],
                    "timeline_summary": {
                        "near_messages": len(cross_session_tail),
                        "mid_days": len(timeline_footprints),
                        "long_memories": len(selected) if workspace["strategy"] == "lifecycle" else 0,
                    },
                    "persona_mode": persona_mode,
                    "persona_version": reply_meta.get("persona_version") or PERSONA_VERSIONS[persona_mode],
                    "scene": reply_meta.get("scene"),
                    "scene_label": reply_meta.get("scene_label"),
                    "ai_ism_hits": reply_meta.get("ai_ism_hits", []),
                    "rewritten": reply_meta.get("rewritten", False),
                }
                with self.store.connect() as db:
                    db.execute("UPDATE turns SET assistant_message_id=?,status='completed',debug_json=? WHERE id=?", (response_id, dumps(debug), turn_id))
                message = self.store.one("SELECT * FROM messages WHERE id=?", (response_id,))
                return {"message": message, "debug": debug, "cached": False}
            except ProviderError:
                with self.store.connect() as db:
                    db.execute("UPDATE turns SET status='failed' WHERE id=?", (turn_id,))
                raise

    def check_proactive(
        self,
        workspace_id: str,
        session_id: str | None = None,
        *,
        manual: bool = False,
        allow_proactive: bool = True,
        config_override=None,
    ) -> dict:
        with self.locks[workspace_id]:
            config = config_override or self.settings.snapshot()
            return self.proactive.evaluate_and_act(
                workspace_id, session_id, self.provider, config,
                manual=manual, allow_proactive=allow_proactive,
            )

    def timeline_overview(self, workspace_id: str) -> dict:
        self.store.workspace(workspace_id)
        cutoff = self.store.one(
            """SELECT created_at FROM memory_changes WHERE workspace_id=? AND
              (action IN ('retracted','superseded','deleted') OR (action='user_edited' AND
              (json_extract(after_json,'$.status')='retracted' OR json_type(after_json,'$.content') IS NOT NULL)))
              ORDER BY rowid DESC LIMIT 1""",
            (workspace_id,),
        )
        cutoff_at = cutoff["created_at"] if cutoff else None
        footprints = self.timeline.list_footprints(workspace_id, cutoff_created_at=cutoff_at)
        return {"footprints": footprints, "cutoff_created_at": cutoff_at}

    def detail(self, workspace_id, memory_id):
        memory = self.memory.get(workspace_id, memory_id)
        sources = self.store.rows("SELECT s.*,m.role AS source_role,m.content AS original_content,m.session_id,m.created_at FROM memory_sources s JOIN messages m ON m.id=s.message_id WHERE s.memory_id=? AND m.workspace_id=? ORDER BY m.rowid", (memory_id, workspace_id))
        changes = self.store.rows("SELECT * FROM memory_changes WHERE memory_id=? AND workspace_id=? ORDER BY rowid DESC", (memory_id, workspace_id))
        return {"memory": memory, "sources": sources, "changes": changes}

    def export(self, workspace_id):
        workspace = self.store.workspace(workspace_id)
        parts = ["# " + workspace["name"], "", "此文件是数据库的只读导出；修改文件不会写回应用。", "", "## 当前可用记忆", ""]
        for memory in self.memory.list(workspace_id):
            if memory["status"] == "active":
                extra = f"（适用：{memory['scope']}）" if memory.get("scope") else ""
                parts.append(f"- [{memory['kind']}]{extra} {memory['content']}（来源：{memory['id']}）")
        parts += ["", "## 历史状态", ""]
        for memory in self.memory.list(workspace_id):
            if memory["status"] != "active":
                parts.append(f"- [{memory['status']}] {memory['content']}")
        return "\n".join(parts) + "\n"
