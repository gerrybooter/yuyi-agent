import json
import threading
from collections import defaultdict
from .store import uid, dumps
from .memory import MemoryEngine, CONTEXT_BYTES, pack, normalized, topic_tags, _bigram_overlap
from .provider import ProviderError, ProviderParseError, ToolsUnsupportedError, should_extract_stance
from .persona import PERSONA_VERSIONS, format_familiarity_context
from .profile import SELF_VOICE, compose, observe, overview, save_signals
from .holistic import (
    ASSISTANT_RECALL_RE,
    HOLISTIC_LOOKUP_TOOL,
    HOLISTIC_TOTAL_CHARS,
    HolisticEngine,
    LOOKUP_BUDGET_CHARS,
    is_minimal_greeting,
    resolve_past_policy,
)
from .proactive import MindBuffer
from .timeline import TimelineEngine, format_near_timeline, format_mid_timeline
from .digital_life import DigitalLifeEngine, format_digital_life_context


def saved_history_controls(turn):
    """Recover old button choices from 0.6.0. Unknown failed turns default to isolation."""
    if turn.get("history_mode") and turn.get("past_policy"):
        return turn["history_mode"], turn["past_policy"]
    debug = json.loads(turn.get("debug_json") or "{}")
    info = debug.get("holistic") or {}
    policy = info.get("past_policy")
    if policy not in {"normal", "implicit_only", "current_only"}:
        return "current_only", "current_only"
    mode = "auto"
    if info.get("policy_source") == "explicit_control":
        mode = {"current_only": "current_only", "implicit_only": "no_past_mention"}.get(policy, "auto")
    return mode, policy


def fit_text(text, budget=CONTEXT_BYTES):
    lines, used = [], 0
    for line in text.splitlines():
        size = len(line.encode("utf-8")) + int(bool(lines))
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
        self.holistic = HolisticEngine(store)
        self.proactive = MindBuffer(store)
        self.timeline = TimelineEngine(store)
        self.digital_life = DigitalLifeEngine(store)
        self.locks = defaultdict(threading.RLock)
        self._holistic_meta_lock = threading.Lock()
        self._holistic_threads: dict[str, threading.Thread] = {}
        self._holistic_reviewing: set[str] = set()
        self._holistic_status: dict[str, dict] = {}

    def is_holistic_reviewing(self, workspace_id: str) -> bool:
        with self._holistic_meta_lock:
            return workspace_id in self._holistic_reviewing

    def holistic_review_status(self, workspace_id: str) -> dict:
        with self._holistic_meta_lock:
            status = dict(
                self._holistic_status.get(
                    workspace_id,
                    {"state": "idle", "last_error": "", "last_reason": "", "last_succeeded_at": None, "last_warnings": []},
                )
            )
            status["reviewing"] = workspace_id in self._holistic_reviewing
            return status

    def wait_holistic_review(self, workspace_id: str, timeout: float = 60.0) -> None:
        while True:
            with self._holistic_meta_lock:
                thread = self._holistic_threads.get(workspace_id)
            if not thread or not thread.is_alive():
                break
            thread.join(timeout=timeout)
            if thread.is_alive():
                break
            # Check if a coalesced follow-up thread started right as the previous one exited.
            with self._holistic_meta_lock:
                next_thread = self._holistic_threads.get(workspace_id)
                if next_thread is thread or not next_thread or not next_thread.is_alive():
                    break

    def _schedule_holistic_review(
        self,
        workspace_id: str,
        request_id: str,
        config: dict,
        reason: str,
        *,
        sync: bool = False,
        allow_coalesce: bool = True,
    ) -> str:
        """在回复完成后触发整体复盘：demo 或评测模式同步执行，真模型日常聊天转后台非阻塞线程（记录状态与脱敏失败）。"""
        if sync or config.get("provider") == "demo" or config.get("sync_holistic_review"):
            try:
                with self.locks[workspace_id]:
                    state, rw, outcome = self.holistic.review_with_outcome(
                        workspace_id, request_id, self.provider, self.memory, config, reason=reason,
                    )
                rejected = outcome == "rejected"
                with self._holistic_meta_lock:
                    prev_ok = self._holistic_status.get(workspace_id, {}).get("last_succeeded_at")
                    self._holistic_status[workspace_id] = {
                        "state": "failed" if rejected else "succeeded",
                        "last_error": "review_validation_failed" if rejected else "",
                        "last_reason": reason,
                        "last_succeeded_at": prev_ok if rejected else state.get("updated_at"),
                        "last_warnings": rw[:6],
                    }
                return "rejected" if rejected else "sync"
            except Exception as exc:
                err_tag = type(exc).__name__
                with self._holistic_meta_lock:
                    prev_ok = self._holistic_status.get(workspace_id, {}).get("last_succeeded_at")
                    self._holistic_status[workspace_id] = {
                        "state": "failed",
                        "last_error": err_tag,
                        "last_reason": reason,
                        "last_succeeded_at": prev_ok,
                        "last_warnings": [],
                    }
                try:
                    with self.locks[workspace_id]:
                        if self.store.one("SELECT id FROM workspaces WHERE id=?", (workspace_id,)):
                            self.holistic.record_review_failure(
                                workspace_id,
                                reason=reason,
                                error=err_tag,
                                action="holistic_review_failed",
                                log_msg="同步整体复盘失败，已保留上一版有效认识",
                            )
                except Exception:
                    pass
                raise

        with self._holistic_meta_lock:
            if workspace_id in self._holistic_reviewing:
                return "already_running"
            self._holistic_reviewing.add(workspace_id)
            prev_ok = (self._holistic_status.get(workspace_id) or {}).get("last_succeeded_at")
            self._holistic_status[workspace_id] = {
                "state": "queued",
                "last_error": "",
                "last_reason": reason,
                "last_succeeded_at": prev_ok,
                "last_warnings": [],
            }

        cfg_copy = dict(config)
        req_id = f"{request_id}-bgrev"

        def _worker():
            needs_coalesced_rerun = False
            try:
                with self._holistic_meta_lock:
                    if workspace_id in self._holistic_status:
                        self._holistic_status[workspace_id]["state"] = "running"
                with self.locks[workspace_id]:
                    ws_now = self.store.workspace(workspace_id)
                    write_mode = self.effective_holistic_mode(ws_now, cfg_copy)
                    prepared = self.holistic.prepare_review_inputs(workspace_id, self.memory)
                if not prepared:
                    with self._holistic_meta_lock:
                        self._holistic_status[workspace_id]["state"] = "idle"
                    return
                output = self.provider.review_holistic(
                    workspace_id,
                    req_id,
                    prepared["prior"],
                    prepared["target_msgs"],
                    prepared["enriched_cards"],
                    cfg_copy,
                    lifecycle_notices=prepared["lifecycle_notices"],
                    has_more_batches=prepared["has_more_batches"],
                    persisted_tail_ids=prepared.get("persisted_tail_ids") or [],
                    existing_threads=prepared.get("existing_threads") or [],
                    write_mode=write_mode,
                    reason=reason,
                )
                with self.locks[workspace_id]:
                    state, rw, outcome = self.holistic.apply_review_output(
                        workspace_id, prepared, output, reason=reason, check_guard=True,
                        memory_engine=self.memory, proactive_engine=self.proactive, write_mode=write_mode,
                    )
                with self._holistic_meta_lock:
                    if outcome == "applied":
                        self._holistic_status[workspace_id] = {
                            "state": "succeeded",
                            "last_error": "",
                            "last_reason": reason,
                            "last_succeeded_at": state.get("updated_at"),
                            "last_warnings": rw[:6],
                        }
                    elif outcome == "rejected":
                        self._holistic_status[workspace_id] = {
                            "state": "failed",
                            "last_error": "review_validation_failed",
                            "last_reason": reason,
                            "last_succeeded_at": prev_ok,
                            "last_warnings": rw[:6],
                        }
                    else:
                        self._holistic_status[workspace_id] = {
                            "state": "discarded",
                            "last_error": "",
                            "last_reason": reason,
                            "last_succeeded_at": prev_ok,
                            "last_warnings": rw[:6],
                        }
                        # Schedule at most one coalesced rebuild when the workspace still exists & has valid messages.
                        needs_coalesced_rerun = bool(allow_coalesce and state)
            except Exception as exc:
                err_tag = type(exc).__name__
                with self._holistic_meta_lock:
                    self._holistic_status[workspace_id] = {
                        "state": "failed",
                        "last_error": err_tag,
                        "last_reason": reason,
                        "last_succeeded_at": prev_ok,
                        "last_warnings": [],
                    }
                try:
                    with self.locks[workspace_id]:
                        if self.store.one("SELECT id FROM workspaces WHERE id=?", (workspace_id,)):
                            self.holistic.record_review_failure(
                                workspace_id,
                                reason=reason,
                                error=err_tag,
                                action="holistic_review_failed",
                                log_msg="后台整体复盘失败，已保留上一版有效认识",
                            )
                except Exception:
                    pass
            finally:
                with self._holistic_meta_lock:
                    self._holistic_reviewing.discard(workspace_id)
            if needs_coalesced_rerun:
                self._schedule_holistic_review(
                    workspace_id, f"{request_id}-coalesced", cfg_copy, "coalesced_rebuild", allow_coalesce=False,
                )

        thread = threading.Thread(target=_worker, name=f"holistic-rev-{workspace_id[:8]}", daemon=True)
        with self._holistic_meta_lock:
            self._holistic_threads[workspace_id] = thread
        thread.start()
        return "background"

    @staticmethod
    def effective_holistic_mode(workspace: dict, config_override: dict | None = None) -> str:
        """统一读取空间生效的 holistic 写入模式：显式覆盖优先，其次按空间持久化字段（旧库默认 standard，新空间默认 candidate_b）。"""
        if config_override and config_override.get("holistic_write_mode"):
            return str(config_override["holistic_write_mode"])
        if workspace.get("strategy") != "holistic":
            return "standard"
        mode = str(workspace.get("holistic_mode") or "").strip()
        return mode if mode in {"standard", "no_stance", "candidate_a", "candidate_b"} else "standard"

    def workspace_config(self, workspace, override=None):
        config = dict(override) if override is not None else self.settings.snapshot()
        config["holistic_write_mode"] = self.effective_holistic_mode(workspace, config)
        if workspace["demo_only"]:
            return {**config, "provider": "demo", "embedding_model": "", "digital_life_enabled": False,
                    "persona_mode": "v2_banter",
                    "llm_memory_selector": False}
        return config

    def _resolve_explicit_withdrawal_target(
        self,
        workspace_id: str,
        session_id: str,
        current_message_id: str,
        control_intent: dict,
    ) -> dict:
        """把意图识别、目标解析与执行彻底分离：
        - 出现明确名称时优先按名称精确匹配，绝不被“那段经历”覆盖；
        - 名称匹配不到、命中多条、或与近指回指（刚才/上一条）冲突时一律不猜删，返回待澄清状态及可疑候选；
        - 仅在无名称且有明确同窗回指时取同窗最近一条有效用户消息。
        """
        if control_intent.get("kind") != "source_withdrawal":
            return {"status": "none", "target_id": None, "candidate_ids": [], "reason": ""}
        excluded_all = self.holistic.excluded_message_ids_with_paired(workspace_id)
        control_ids = self.holistic._control_message_ids(workspace_id)
        skip_ids = excluded_all | control_ids | {current_message_id}

        session_msgs = self.store.messages(workspace_id, session_id, limit=30)
        prior_session_users = [
            m for m in session_msgs
            if m.get("role") == "user" and m.get("id") not in skip_ids
        ]
        last_session_user_id = prior_session_users[-1]["id"] if prior_session_users else None

        named = (control_intent.get("named_target") or "").strip()
        if named:
            all_users = self.store.rows(
                "SELECT id, content FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC",
                (workspace_id,),
            )
            matches = [m["id"] for m in all_users if m["id"] not in skip_ids and named in (m.get("content") or "")]
            if len(matches) == 0:
                return {"status": "not_found", "target_id": None, "candidate_ids": [], "reason": "named_target_not_found"}
            if len(matches) > 1:
                return {"status": "ambiguous", "target_id": None, "candidate_ids": matches, "reason": "named_target_multiple_matches"}
            matched_id = matches[0]
            if control_intent.get("recency_backref") and last_session_user_id and matched_id != last_session_user_id:
                return {
                    "status": "conflict",
                    "target_id": None,
                    "candidate_ids": [matched_id, last_session_user_id],
                    "reason": "named_and_recency_conflict",
                }
            return {"status": "resolved", "target_id": matched_id, "candidate_ids": [matched_id], "reason": "named_target_unique"}

        if control_intent.get("explicit_backref"):
            if last_session_user_id:
                return {
                    "status": "resolved",
                    "target_id": last_session_user_id,
                    "candidate_ids": [last_session_user_id],
                    "reason": "same_session_backref",
                }
            return {"status": "not_found", "target_id": None, "candidate_ids": [], "reason": "no_prior_session_message"}

        return {
            "status": "ambiguous",
            "target_id": None,
            "candidate_ids": [m["id"] for m in prior_session_users[-4:]],
            "reason": "unresolved_target_or_modifier",
        }

    def _run_turn_controls_and_extract(
        self,
        workspace: dict,
        session_id: str,
        turn_id: str,
        message_id: str,
        request_id: str,
        user_text: str,
        at: str,
        *,
        history_mode: str,
        turn_policy: str,
        config: dict,
        skip_extract: bool,
        use_profile: bool,
    ) -> dict:
        """chat() 与 replay_fixed_turn() 共用的前段控制、过滤与抽取管线（按 turn_id 绑定幂等回执）：
        1) 若 turns.control_receipt_json 已落盘，只读回执，绝不在失败重试/同请求重发/重生成/重启后重复执行控制；
        2) 首次执行时在同一原子 SQLite 事务内完成提醒控制、目标明确的来源撤回/单源撤卡与回执持久化；
        3) 目标不明/多命中/冲突时不永久排除，仅在当轮临时隐藏可疑候选并提示澄清；
        4) 刷新快照、重建 recent 与 known 后再按需执行前台抽取。
        """
        workspace_id = workspace["id"]
        current_only = turn_policy == "current_only"
        write_mode = self.effective_holistic_mode(workspace, config)
        warnings: list[str] = []
        changed: list[str] = []
        consolidated_ids: list[str] = []
        observations: list = []
        habit_report: dict = {}
        opened_loops, ext_resolved, auto_resolved = [], [], []
        control_intent = self.holistic.classify_user_control_intent(user_text, history_mode)
        excluded_target_id: str | None = None
        local_withdrawal_executed = False
        withdrawal_resolution = "none"
        suspect_candidate_ids: list[str] = []
        control_receipt_state = "noop"

        # 1) 按稳定 turn_id 检查是否已有持久化控制回执（重试会更换 request_id，绝不依赖 request_id 去重）
        turn_row = self.store.one("SELECT control_receipt_json FROM turns WHERE id=?", (turn_id,))
        saved_receipt = None
        if turn_row and (turn_row.get("control_receipt_json") or "").strip():
            try:
                parsed_receipt = json.loads(turn_row["control_receipt_json"])
                if isinstance(parsed_receipt, dict) and parsed_receipt.get("state") in {"applied", "clarification_needed", "noop"}:
                    saved_receipt = parsed_receipt
            except ValueError:
                saved_receipt = None

        if saved_receipt is not None:
            control_receipt_state = str(saved_receipt.get("state") or "noop")
            withdrawal_resolution = str(saved_receipt.get("resolution_status") or "none")
            excluded_target_id = saved_receipt.get("excluded_target_id") or None
            local_withdrawal_executed = bool(saved_receipt.get("local_withdrawal_executed"))
            suspect_candidate_ids = [str(x) for x in (saved_receipt.get("candidate_ids") or []) if str(x)]
            changed.extend(str(x) for x in (saved_receipt.get("retracted_card_ids") or []) if str(x))
            auto_resolved = [str(x) for x in (saved_receipt.get("auto_resolved_loop_ids") or []) if str(x)]
        elif workspace["strategy"] != "none" and not current_only and not skip_extract:
            resolution = (
                self._resolve_explicit_withdrawal_target(workspace_id, session_id, message_id, control_intent)
                if control_intent["kind"] == "source_withdrawal"
                else {"status": "none", "target_id": None, "candidate_ids": [], "reason": ""}
            )
            withdrawal_resolution = resolution["status"]
            target_id = resolution.get("target_id")
            suspect_candidate_ids = list(resolution.get("candidate_ids") or [])

            with self.store.connect() as db:
                db.execute("BEGIN IMMEDIATE")
                # 1a) 本地提醒抑制/闭环（0 LLM 调用，从前台抽卡解耦）
                auto_resolved = self.proactive.handle_user_message_side_effects(
                    workspace_id, user_text, at, connection=db,
                )
                retracted_cards: list[str] = []
                # 1b) 仅在肯定命令且目标唯一明确时执行永久排除与单源撤卡
                if control_intent["kind"] == "source_withdrawal" and withdrawal_resolution == "resolved" and target_id:
                    all_rows = [
                        dict(r)
                        for r in db.execute(
                            "SELECT rowid, id, session_id, role, content, created_at, request_id FROM messages WHERE workspace_id=? ORDER BY rowid ASC",
                            (workspace_id,),
                        ).fetchall()
                    ]
                    paired_asst = self.holistic._paired_assistant_ids(all_rows, {target_id})
                    retracted_cards = self.memory.retract_single_source_cards_for_messages(
                        workspace_id,
                        {target_id, *paired_asst},
                        reason="用户自然语言明确撤回该段经历来源",
                        at=at,
                        connection=db,
                    )
                    if workspace["strategy"] == "holistic":
                        self.holistic.exclude_evidence(workspace_id, target_id, connection=db, at=at)
                        self.store.log(
                            db, workspace_id, None, "holistic_source_invalidated",
                            "用户自然语言明确要求撤回或不再使用旧经历，已先行排除并作废旧快照",
                            None, {"message_id": message_id, "turn_id": turn_id, "excluded_target_id": target_id}, at,
                        )
                    excluded_target_id = target_id
                    local_withdrawal_executed = True
                    changed.extend(retracted_cards)
                    control_receipt_state = "applied"
                elif control_intent["kind"] == "source_withdrawal" and withdrawal_resolution in {"not_found", "ambiguous", "conflict"}:
                    control_receipt_state = "clarification_needed"
                else:
                    control_receipt_state = "applied" if auto_resolved else "noop"

                if workspace["strategy"] == "holistic" and control_intent.get("is_control_command"):
                    self.store.log(
                        db, workspace_id, None, "holistic_control_message",
                        "纯记忆控制指令，不作为普通经历写入记忆或复盘",
                        None,
                        {
                            "message_id": message_id,
                            "turn_id": turn_id,
                            "excluded_target_id": excluded_target_id,
                            "resolution_status": withdrawal_resolution,
                        },
                        at,
                    )

                receipt_payload = {
                    "state": control_receipt_state,
                    "turn_id": turn_id,
                    "user_message_id": message_id,
                    "control_intent_kind": control_intent["kind"],
                    "resolution_status": withdrawal_resolution,
                    "excluded_target_id": excluded_target_id,
                    "candidate_ids": suspect_candidate_ids if control_receipt_state == "clarification_needed" else [],
                    "local_withdrawal_executed": local_withdrawal_executed,
                    "retracted_card_ids": retracted_cards,
                    "auto_resolved_loop_ids": auto_resolved,
                }
                db.execute(
                    "UPDATE turns SET control_receipt_json=? WHERE id=?",
                    (dumps(receipt_payload), turn_id),
                )

        # 2) 在本地控制全部落库后再构建当轮可见 recent、snapshot 与 known（当轮绝不泄露刚排除的原话）
        context_cutoff = self.store.context_cutoff(workspace_id)
        recent = [
            m for m in self.store.messages(workspace_id, session_id, limit=13)
            if m["id"] != message_id and (not context_cutoff or m["created_at"] > context_cutoff)
        ]
        holistic_turn_snap = None
        stale_window_dropped = 0
        temp_hide_ids: set[str] = set()
        if current_only:
            recent = []
        elif workspace["strategy"] == "holistic":
            self.memory.maintain(workspace_id)
            holistic_turn_snap = self.holistic.build_turn_snapshot(workspace_id)
            # 目标不明/冲突时：不永久排除，仅在当轮内存快照中临时避开可疑候选及其配对回复
            if control_receipt_state == "clarification_needed" and suspect_candidate_ids:
                paired_suspect = self.holistic._paired_assistant_ids(
                    holistic_turn_snap["all_rows"], set(suspect_candidate_ids),
                )
                temp_hide_ids = set(suspect_candidate_ids) | paired_suspect
                holistic_turn_snap["excluded_all"] = set(holistic_turn_snap["excluded_all"]) | temp_hide_ids
            excluded = self.holistic.excluded_message_ids_with_paired(workspace_id, snapshot=holistic_turn_snap)
            recent = [m for m in recent if m["id"] not in excluded]
            recent, stale_window_dropped = self.holistic.filter_recent_window_messages(
                workspace_id, recent, snapshot=holistic_turn_snap,
            )
        elif control_receipt_state == "clarification_needed" and suspect_candidate_ids:
            temp_hide_ids = set(suspect_candidate_ids)
            recent = [m for m in recent if m["id"] not in temp_hide_ids]

        clarification_notice = ""
        if control_receipt_state == "clarification_needed":
            clarification_notice = (
                "【控制目标待澄清】用户本轮表达了撤回或删除记忆的意向，但未能唯一定位目标（未执行任何永久排除或删卡）。"
                "严禁向用户声称“已撤回/已删除/不再使用”；请避开可疑旧经历，直接请用户指明具体想撤回哪一条内容。"
            )

        run_foreground_extract = (
            workspace["strategy"] != "none"
            and not skip_extract
            and not current_only
            and not control_intent.get("is_control_command")
            and self._should_run_foreground_extract(workspace["strategy"], user_text, config, history_mode=history_mode)
        )
        immediate_correction_triggered = bool(
            workspace["strategy"] == "holistic"
            and write_mode in {"candidate_a", "candidate_b"}
            and (run_foreground_extract or local_withdrawal_executed)
        )

        if workspace["strategy"] == "none":
            extract_skip_reason = "strategy_none"
        elif skip_extract:
            extract_skip_reason = "skip_extract"
        elif current_only:
            extract_skip_reason = "current_only"
        elif control_intent.get("is_control_command"):
            extract_skip_reason = "control_command"
        else:
            extract_skip_reason = "write_mode_policy"
        extract_stage = {
            "stage": "extract",
            "status": "skipped_by_policy",
            "reason": extract_skip_reason,
            "error": "",
            "candidate_count": 0,
            "written_count": 0,
        }

        allow_extract_retract = bool(
            control_intent.get("kind") == "source_withdrawal"
            and withdrawal_resolution == "resolved"
        )
        if run_foreground_extract:
            pending_loops = [
                {"key": item["loop_key"], "summary": item["summary"], "topic": item["topic"]}
                for item in self.proactive.list_pending(workspace_id)
            ]
            known_cards = (
                self.holistic.eligible_cards(workspace_id, self.memory, include_archived=True, snapshot=holistic_turn_snap)
                if workspace["strategy"] == "holistic"
                else [m for m in self.memory.list(workspace_id) if m["status"] in {"active", "archived"}]
            )
            known = [{k: m[k] for k in ["id", "kind", "memory_key", "content", "status"]} for m in known_cards]
            try:
                extraction = self.provider.extract(
                    workspace_id, request_id, user_text, recent, known, config,
                    existing_open_loops=pending_loops,
                )
                if use_profile:
                    observations = observe(user_text, extraction.observations)
                cand_embeddings = None
                if extraction.memories and config.get("embedding_model", "").strip():
                    try:
                        texts_to_embed = [
                            c.content + (" " + c.interaction_note if c.interaction_note else "")
                            for c in extraction.memories
                        ]
                        cand_embeddings = self.provider.embed(workspace_id, request_id, texts_to_embed, config)
                    except ProviderError as emb_exc:
                        warnings.append(str(emb_exc))
                ext_changed, rejected = self.memory.ingest(
                    workspace_id, message_id, extraction.memories,
                    auto_confirm=True, embeddings=cand_embeddings, habit_report=habit_report,
                    allow_retract=allow_extract_retract,
                )
                changed.extend(ext_changed)
                warnings += rejected
                opened_loops, ext_resolved, loop_warnings = self.proactive.ingest_open_loops(
                    workspace_id, session_id, message_id, extraction.open_loops, at=at,
                )
                warnings += loop_warnings
                if any(item.operation in {"correct", "retract"} for item in extraction.memories) and ext_changed:
                    recent = []
                    context_cutoff = self.store.now(workspace_id)
                    self.proactive.sync_lifecycle(workspace_id, cutoff_created_at=context_cutoff)
                cand_count = len(extraction.memories) + len(extraction.open_loops)
                extract_stage = {
                    "stage": "extract",
                    "status": "succeeded" if cand_count > 0 else "succeeded_empty",
                    "reason": "extracted" if cand_count > 0 else "no_candidates",
                    "error": "",
                    "candidate_count": cand_count,
                    "written_count": len(ext_changed),
                }
            except ProviderParseError as exc:
                warnings.append(str(exc))
                extract_stage = {
                    "stage": "extract",
                    "status": "parse_error",
                    "reason": "invalid_extract_json",
                    "error": type(exc).__name__,
                    "candidate_count": 0,
                    "written_count": 0,
                }
            except ProviderError as exc:
                warnings.append(str(exc))
                extract_stage = {
                    "stage": "extract",
                    "status": "provider_error",
                    "reason": "extract_provider_error",
                    "error": type(exc).__name__,
                    "candidate_count": 0,
                    "written_count": 0,
                }

            if workspace["strategy"] == "lifecycle":
                for topic, episodes in self.memory.find_consolidation_candidates(workspace_id):
                    try:
                        item = self.provider.consolidate(workspace_id, request_id, topic, episodes, config)
                        imp_emb = None
                        if config.get("embedding_model", "").strip():
                            try:
                                vecs = self.provider.embed(workspace_id, request_id, [item.content], config)
                                imp_emb = vecs[0] if vecs else None
                            except ProviderError as emb_exc:
                                warnings.append(str(emb_exc))
                        saved = self.memory.save_consolidation(workspace_id, topic, episodes, item, embedding=imp_emb)
                        if saved:
                            consolidated_ids.append(saved["id"])
                    except ProviderError as exc:
                        warnings.append(str(exc))

        # 若抽取更新了卡片/阻断状态，同步刷新 snapshot 并重过滤 recent
        if workspace["strategy"] == "holistic" and not current_only:
            if holistic_turn_snap is None or changed:
                if holistic_turn_snap is None:
                    self.memory.maintain(workspace_id)
                holistic_turn_snap = self.holistic.build_turn_snapshot(workspace_id)
                if temp_hide_ids:
                    holistic_turn_snap["excluded_all"] = set(holistic_turn_snap["excluded_all"]) | temp_hide_ids
                excluded = self.holistic.excluded_message_ids_with_paired(workspace_id, snapshot=holistic_turn_snap)
                recent = [m for m in recent if m["id"] not in excluded]
                recent, extra_stale = self.holistic.filter_recent_window_messages(
                    workspace_id, recent, snapshot=holistic_turn_snap,
                )
                stale_window_dropped += extra_stale

        corrected_this_turn = bool(
            workspace["strategy"] == "holistic"
            and (
                immediate_correction_triggered
                or local_withdrawal_executed
                or (
                    not skip_extract
                    and bool(changed)
                    and self.store.one(
                        "SELECT 1 FROM memory_changes WHERE workspace_id=? AND action IN ('superseded','retracted') AND created_at>=? LIMIT 1",
                        (workspace_id, at),
                    )
                )
            )
        )
        return {
            "control_intent": control_intent,
            "withdrawal_resolution": withdrawal_resolution,
            "control_receipt_state": control_receipt_state,
            "clarification_notice": clarification_notice,
            "excluded_target_id": excluded_target_id,
            "temp_hide_ids": temp_hide_ids,
            "local_withdrawal_executed": local_withdrawal_executed,
            "context_cutoff": context_cutoff,
            "recent": recent,
            "holistic_turn_snap": holistic_turn_snap,
            "stale_window_dropped": stale_window_dropped,
            "run_foreground_extract": run_foreground_extract,
            "immediate_correction_triggered": immediate_correction_triggered,
            "corrected_this_turn": corrected_this_turn,
            "observations": observations,
            "warnings": warnings,
            "changed": changed,
            "consolidated_ids": consolidated_ids,
            "habit_report": habit_report,
            "opened_loops": opened_loops,
            "ext_resolved": ext_resolved,
            "auto_resolved": auto_resolved,
            "extract_stage": extract_stage,
        }

    def _run_post_reply_memory_updates(
        self,
        workspace: dict,
        session_id: str,
        message_id: str,
        response_id: str,
        request_id: str,
        user_text: str,
        assistant_text: str,
        config: dict,
        *,
        turn_policy: str,
        skip_extract: bool,
        disable_stance: bool,
        persona_mode: str,
        corrected_this_turn: bool,
        holistic_turn_snap: dict | None,
        reply_meta: dict,
        sync_review: bool = False,
    ) -> dict:
        """chat() 与 replay_fixed_turn() 共用的回复后写入管线（立场抽取 + 复盘计数与触发）。"""
        workspace_id = workspace["id"]
        current_only = turn_policy == "current_only"
        warnings: list[str] = []
        stance_ids: list[str] = []
        if workspace["strategy"] not in {"lifecycle", "holistic"}:
            stance_skip_reason = "strategy_unsupported"
        elif disable_stance:
            stance_skip_reason = "disabled_by_mode"
        elif current_only:
            stance_skip_reason = "current_only"
        elif persona_mode == "v1_calm":
            stance_skip_reason = "v1_calm"
        elif reply_meta.get("scene") == "identity":
            stance_skip_reason = "identity_scene"
        else:
            stance_skip_reason = "no_stance_cue"
        stance_stage = {
            "stage": "extract_stance",
            "status": "skipped_by_policy",
            "reason": stance_skip_reason,
            "error": "",
            "candidate_count": 0,
            "written_count": 0,
        }
        if (
            workspace["strategy"] in {"lifecycle", "holistic"}
            and not disable_stance
            and not current_only
            and persona_mode != "v1_calm"
            and reply_meta.get("scene") != "identity"
            and should_extract_stance(assistant_text)
        ):
            try:
                stance_cards = (
                    self.holistic.eligible_cards(workspace_id, self.memory)
                    if workspace["strategy"] == "holistic"
                    else self.memory.list(workspace_id)
                )
                existing_stances = [
                    {k: m[k] for k in ["id", "memory_key", "content", "status"]}
                    for m in stance_cards
                    if m["kind"] == "agent_stance" and m["status"] in {"active", "archived"}
                ]
                stance_ext = self.provider.extract_agent_stance(
                    workspace_id, request_id, user_text, assistant_text, existing_stances, config,
                )
                stance_embs = None
                if stance_ext.stances and config.get("embedding_model", "").strip():
                    try:
                        stance_embs = self.provider.embed(
                            workspace_id, request_id, [s.content for s in stance_ext.stances], config,
                        )
                    except ProviderError as emb_exc:
                        warnings.append(str(emb_exc))
                stance_ids, stance_rejected = self.memory.ingest_agent_stances(
                    workspace_id, message_id, response_id, stance_ext.stances, embeddings=stance_embs,
                )
                warnings += stance_rejected
                stance_stage = {
                    "stage": "extract_stance",
                    "status": "succeeded" if stance_ext.stances else "succeeded_empty",
                    "reason": "extracted" if stance_ext.stances else "no_stances",
                    "error": "",
                    "candidate_count": len(stance_ext.stances),
                    "written_count": len(stance_ids),
                }
            except ProviderParseError as exc:
                warnings.append(str(exc))
                stance_stage = {
                    "stage": "extract_stance",
                    "status": "parse_error",
                    "reason": "invalid_stance_json",
                    "error": type(exc).__name__,
                    "candidate_count": 0,
                    "written_count": 0,
                }
            except ProviderError as exc:
                warnings.append(str(exc))
                stance_stage = {
                    "stage": "extract_stance",
                    "status": "provider_error",
                    "reason": "stance_provider_error",
                    "error": type(exc).__name__,
                    "candidate_count": 0,
                    "written_count": 0,
                }

        review_mode = "skipped"
        rev_reason = "current_only" if current_only else ("skip_extract" if skip_extract else "not_due")
        review_stage = {
            "stage": "holistic_review",
            "status": "skipped_by_policy",
            "reason": rev_reason,
            "outcome": "",
            "error": "",
        }
        if workspace["strategy"] == "holistic" and not skip_extract and not current_only:
            self.holistic.bump_turn(workspace_id)
            need_rev, rev_reason = self.holistic.should_review(
                workspace_id,
                user_text,
                corrected=corrected_this_turn,
                snapshot=holistic_turn_snap,
            )
            review_stage["reason"] = rev_reason
            if need_rev:
                try:
                    review_mode = self._schedule_holistic_review(
                        workspace_id, request_id, config, rev_reason, sync=sync_review,
                    )
                    if review_mode == "sync":
                        review_stage.update(status="succeeded", outcome="applied")
                    elif review_mode == "async":
                        review_stage.update(status="queued", outcome="async")
                    elif review_mode == "rejected":
                        review_stage.update(status="rejected", outcome="rejected", error="review_validation_failed")
                    elif review_mode == "already_running":
                        review_stage.update(status="skipped_by_policy", outcome="already_running")
                    else:
                        review_stage.update(status="succeeded", outcome=review_mode)
                except ProviderParseError as exc:
                    warnings.append("整体复盘未更新：" + str(exc))
                    review_mode = "failed"
                    review_stage.update(status="parse_error", outcome="failed", error=type(exc).__name__)
                except ProviderError as exc:
                    warnings.append("整体复盘未更新：" + str(exc))
                    review_mode = "failed"
                    review_stage.update(status="provider_error", outcome="failed", error=type(exc).__name__)
            if review_mode in {"sync", "rejected"}:
                warnings.extend(self.holistic_review_status(workspace_id)["last_warnings"])
        return {
            "stance_ids": stance_ids,
            "review_mode": review_mode,
            "review_reason": rev_reason,
            "warnings": warnings,
            "stance_stage": stance_stage,
            "review_stage": review_stage,
        }

    def chat(self, workspace_id, session_id, payload, config_override=None, *, smooth_episode_fade=True, skip_extract=False):
        with self.locks[workspace_id]:
            workspace = self.store.workspace(workspace_id)
            self.store.session(workspace_id, session_id)
            config = self.workspace_config(workspace, config_override)
            at = self.store.now(workspace_id)
            requested_mode = payload.history_mode
            history_mode = requested_mode
            turn_policy, turn_policy_source = resolve_past_policy(payload.content, history_mode)
            existing = self.store.one("SELECT * FROM turns WHERE workspace_id=? AND session_id=? AND request_id=?", (workspace_id, session_id, payload.request_id))
            if existing:
                original = self.store.one("SELECT content FROM messages WHERE id=?", (existing["user_message_id"],))
                if original["content"] != payload.content:
                    raise ValueError("同一个请求标识不能用于不同消息。")
                saved_mode, saved_policy = saved_history_controls(existing)
                if requested_mode != saved_mode:
                    raise ValueError("本次请求的历史设置已改变，请使用新的请求标识。")
                # A future change to the natural-language rules cannot weaken a retry.
                if saved_policy == "current_only" and turn_policy != "current_only":
                    history_mode, turn_policy, turn_policy_source = "current_only", saved_policy, "saved"
                elif saved_policy == "implicit_only" and turn_policy == "normal":
                    history_mode, turn_policy, turn_policy_source = "no_past_mention", saved_policy, "saved"
                if existing["status"] == "completed":
                    if saved_policy != turn_policy:
                        raise ValueError("原回复不符合当前历史限制，请使用新的请求标识。")
                    message = self.store.one("SELECT * FROM messages WHERE id=?", (existing["assistant_message_id"],))
                    return {"message": message, "debug": json.loads(existing["debug_json"]), "turn_id": existing["id"], "cached": True}
                message_id, turn_id = existing["user_message_id"], existing["id"]
            else:
                message_id, turn_id = uid(), uid()
                with self.store.connect() as db:
                    db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (message_id, workspace_id, session_id, "user", payload.content, at, payload.request_id))
                    db.execute("""INSERT INTO turns(id,workspace_id,session_id,request_id,user_message_id,status,
                               created_at,history_mode,past_policy) VALUES(?,?,?,?,?,'pending',?,?,?)""",
                               (turn_id, workspace_id, session_id, payload.request_id, message_id, at,
                                requested_mode, turn_policy))
                    db.execute("UPDATE sessions SET title=? WHERE id=? AND title='新的聊天'", (payload.content[:24], session_id))
            current_only = turn_policy == "current_only"
            persona_mode = "v2_banter" if config.get("persona_mode") == "v2_direct" else config.get("persona_mode", "v2_banter")
            write_mode = self.effective_holistic_mode(workspace, config)
            disable_stance = bool(
                config.get("disable_stance_extract")
                or (workspace["strategy"] == "holistic" and write_mode in {"no_stance", "candidate_a", "candidate_b"})
            )
            use_profile = bool(not current_only and workspace["profile_enabled"] and workspace["strategy"] == "lifecycle"
                               and persona_mode == "v2_banter")
            config = {**config, "profile_enabled": use_profile}
            if turn_policy != "normal":
                config["mention_policy"] = "no_past_mention"
            try:
                pre = self._run_turn_controls_and_extract(
                    workspace, session_id, turn_id, message_id, payload.request_id, payload.content, at,
                    history_mode=history_mode, turn_policy=turn_policy, config=config,
                    skip_extract=skip_extract, use_profile=use_profile,
                )
                control_intent = pre["control_intent"]
                withdrawal_resolution = pre["withdrawal_resolution"]
                control_receipt_state = pre["control_receipt_state"]
                clarification_notice = pre["clarification_notice"]
                excluded_target_id = pre["excluded_target_id"]
                temp_hide_ids = pre["temp_hide_ids"]
                local_withdrawal_executed = pre["local_withdrawal_executed"]
                context_cutoff = pre["context_cutoff"]
                recent = pre["recent"]
                holistic_turn_snap = pre["holistic_turn_snap"]
                stale_window_dropped = pre["stale_window_dropped"]
                run_foreground_extract = pre["run_foreground_extract"]
                immediate_correction_triggered = pre["immediate_correction_triggered"]
                corrected_this_turn = pre["corrected_this_turn"]
                observations = pre["observations"]
                warnings = pre["warnings"]
                changed = pre["changed"]
                consolidated_ids = pre["consolidated_ids"]
                habit_report = pre["habit_report"]
                opened_loops = pre["opened_loops"]
                ext_resolved = pre["ext_resolved"]
                auto_resolved = pre["auto_resolved"]

                context, selected, retrieval_report = "", [], None
                profile = None
                holistic_debug = None
                can_tool_lookup = False
                is_clarification_turn = control_receipt_state == "clarification_needed"
                if is_clarification_turn:
                    # 澄清回合只给回复模型当前指令与限制，跳过全部历史窗口、卡片、查档、工具与向量路径
                    recent = []
                    context = clarification_notice
                    selected = []
                    can_tool_lookup = False
                    if workspace["strategy"] == "holistic":
                        h_state = self.holistic.get_state(
                            workspace_id,
                            snapshot=holistic_turn_snap,
                            memory_engine=self.memory,
                            write_mode=write_mode,
                            query=payload.content,
                        )
                        lookup_info = {
                            "need_lookup": False,
                            "queries": [],
                            "note_ids": [],
                            "include_assistant": False,
                            "reason": "撤回目标待澄清，跳过全部历史查档、工具与向量检索。",
                            "hits": [],
                            "mode": "skipped",
                        }
                        config = {**config, "mention_policy": "no_past_mention"}
                        holistic_debug = {
                            "version": h_state.get("version", 0),
                            "reviewed_this_turn": False,
                            "review_queued": False,
                            "review_mode": "skipped",
                            "review_reason": "clarification_needed",
                            "scene_tier": "clarification",
                            "scene_reason": "撤回目标待澄清，跳过全部历史查档与背景注入。",
                            "mention_policy": "no_past_mention",
                            "past_policy": "implicit_only",
                            "policy_source": "withdrawal_clarification",
                            "used_sections": [],
                            "recent_digest_mode": "skipped",
                            "rendered_note_ids": [],
                            "note_alias_bindings": {},
                            "stale_window_dropped": stale_window_dropped,
                            "stale_unreviewed_skipped": 0,
                            "faded_claims_count": 0,
                            "legacy_unstructured": bool(h_state.get("legacy_unstructured")),
                            "filtered_excluded_count": len(temp_hide_ids),
                            "total_chars": len(context),
                            "budget_limit": HOLISTIC_TOTAL_CHARS,
                            "budget_used": {},
                            "temp_override": False,
                            "lookup": lookup_info,
                            "referenced_past_quotes": [],
                            "referenced_past_quotes_is_heuristic": True,
                        }
                elif workspace["strategy"] == "lifecycle" and turn_policy == "normal":
                    card_budget = CONTEXT_BYTES
                    if use_profile:
                        # 本轮只能用先前成功的对话。当前用户消息在回复成功后才参与下次计算。
                        profile = compose(overview(self.store, workspace_id, exclude=message_id), payload.content)
                        if profile["context"]:
                            card_budget -= len(profile["context"].encode("utf-8")) + 2
                    query_emb = None
                    retrieval_report = {}
                    has_searchable = any(m["status"] in {"active", "archived"} for m in self.memory.list(workspace_id))
                    if has_searchable and config.get("embedding_model", "").strip():
                        try:
                            vecs = self.provider.embed(workspace_id, payload.request_id, [payload.content], config)
                            query_emb = vecs[0] if vecs else None
                        except ProviderError as emb_exc:
                            warnings.append(str(emb_exc))
                    used_llm_selector = False
                    if has_searchable and config.get("provider") == "api" and config.get("llm_memory_selector"):
                        prepared = self.memory.prepare_llm_selector_candidates(
                            workspace_id,
                            payload.content,
                            exclude_message_id=message_id,
                            query_embedding=query_emb,
                            episode_admission_seed=turn_id if smooth_episode_fade else None,
                            session_id=session_id,
                        )
                        try:
                            selection = self.provider.select_memories(
                                workspace_id,
                                payload.request_id,
                                payload.content,
                                recent,
                                prepared["active_pool"],
                                prepared["archived_pool"],
                                config,
                            )
                            context, selected = self.memory.finalize_llm_selection(
                                workspace_id, prepared, selection, budget=card_budget, report=retrieval_report, for_reply=True,
                            )
                            used_llm_selector = True
                        except ProviderError as sel_exc:
                            warnings.append(str(sel_exc))
                    if not used_llm_selector:
                        context, selected = self.memory.retrieve(
                            workspace_id, payload.content,
                            exclude_message_id=message_id, query_embedding=query_emb,
                            session_id=session_id,
                            episode_admission_seed=turn_id if smooth_episode_fade else None,
                            budget=card_budget, report=retrieval_report, for_reply=True,
                        )
                        if retrieval_report is not None:
                            retrieval_report.setdefault("selector_mode", "vector" if query_emb else "local")
                    if profile and profile["context"]:
                        context = "\n\n".join(filter(None, (profile["context"], context)))
                elif workspace["strategy"] == "summary" and turn_policy == "normal":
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
                elif workspace["strategy"] == "holistic":
                    if holistic_turn_snap is None:
                        self.memory.maintain(workspace_id)
                        holistic_turn_snap = self.holistic.build_turn_snapshot(workspace_id)
                    minimal_greet = bool(turn_policy == "normal" and is_minimal_greeting(payload.content))
                    h_state = self.holistic.get_state(
                        workspace_id,
                        snapshot=holistic_turn_snap,
                        memory_engine=self.memory,
                        write_mode=write_mode,
                        query=payload.content,
                    )
                    working_audit = {"route": "none"}
                    if write_mode == "candidate_b":
                        recent = self.holistic.working_dialogue(
                            workspace_id, payload.content, message_id, snapshot=holistic_turn_snap,
                            history_mode=history_mode, state=h_state, audit=working_audit,
                        )
                    if minimal_greet or current_only:
                        active_cards = []
                        has_older = False
                        recent_ids_for_lookup = {m["id"] for m in recent} | {message_id}
                    else:
                        active_cards = self.holistic.eligible_cards(
                            workspace_id, self.memory, include_archived=False, snapshot=holistic_turn_snap,
                        )
                        has_older, recent_ids_for_lookup = self.holistic.has_older_history(
                            workspace_id, h_state, recent, self.memory,
                            exclude_message_id=message_id, snapshot=holistic_turn_snap,
                        )
                    has_active_claims = bool(h_state.get("claims"))
                    forced_mp = config.get("mention_policy") if config_override and "mention_policy" in config_override else None
                    can_tool_lookup = (
                        config.get("provider") == "api"
                        and persona_mode != "v1_calm"
                        and turn_policy == "normal"
                        and not minimal_greet
                        and control_receipt_state != "clarification_needed"
                        and (has_older or has_active_claims)
                        and config.get("holistic_tool_lookup", True)
                        and hasattr(self.provider, "reply_with_tools")
                    )
                    if minimal_greet:
                        lookup_info = {
                            "need_lookup": False, "queries": [], "note_ids": [], "include_assistant": False,
                            "reason": "日常短寒暄，跳过历史翻库。", "hits": [], "mode": "skipped",
                        }
                    elif current_only:
                        lookup_info = {
                            "need_lookup": False, "queries": [], "note_ids": [], "include_assistant": False,
                            "reason": "用户明确要求本轮仅看当前内容，跳过历史翻库。", "hits": [], "mode": "skipped",
                        }
                    elif can_tool_lookup:
                        lookup_info = {
                            "need_lookup": False, "queries": [], "note_ids": [], "include_assistant": False,
                            "reason": "由回复模型按需通过只读工具决定是否核对原话或补查。", "hits": [], "mode": "tool",
                        }
                    else:
                        lookup_info = self.holistic.decide_and_lookup(
                            workspace_id, payload.request_id, payload.content, h_state, recent,
                            self.provider, self.memory, config,
                            exclude_message_id=message_id, history_mode=history_mode,
                            snapshot=holistic_turn_snap,
                        )
                    assembled = self.holistic.assemble_context(
                        workspace_id, payload.content, h_state, recent, lookup_info,
                        active_cards=active_cards, exclude_message_id=message_id,
                        history_mode=history_mode, forced_mention_policy=forced_mp,
                        snapshot=holistic_turn_snap, write_mode=write_mode,
                    )
                    context = assembled["context"]
                    if clarification_notice:
                        context = "\n\n".join(filter(None, (clarification_notice, context)))
                    allowed_note_ids = set(assembled.get("rendered_note_ids") or [])
                    note_alias_map = dict(assembled.get("note_alias_map") or {})
                    config = {**config, "mention_policy": assembled["mention_policy"]}
                    holistic_debug = {
                        "version": assembled["version"],
                        "reviewed_this_turn": False,
                        "review_queued": False,
                        "review_mode": "pending_check",
                        "review_reason": "pending_check",
                        "scene_tier": assembled["scene_tier"],
                        "scene_reason": assembled["scene_reason"],
                        "mention_policy": assembled["mention_policy"],
                        "past_policy": assembled["past_policy"],
                        "policy_source": assembled["policy_source"],
                        "used_sections": assembled["used_sections"],
                        "recent_digest_mode": assembled.get("recent_digest_mode", "stored_claims"),
                        "working_memory": {
                            **working_audit,
                            "turns": len(recent) // 2,
                            "chars": sum(len(m["content"]) for m in recent),
                            "cross_turns": sum(m["role"] == "user" and m["session_id"] != session_id for m in recent),
                        } if write_mode == "candidate_b" else None,
                        "recent_digest_dedup_skipped": assembled.get("recent_digest_dedup_skipped", []),
                        "recent_digest_event_ids": list(assembled.get("recent_digest_event_ids") or []),
                        "recent_digest_thread_keys": list(assembled.get("recent_digest_thread_keys") or []),
                        "rendered_note_ids": list(assembled.get("rendered_note_ids") or []),
                        "note_alias_bindings": {
                            k: {"claim_id": v.get("claim_id", ""), "state_version": v.get("state_version", 0)}
                            for k, v in note_alias_map.items()
                        },
                        "stale_window_dropped": stale_window_dropped,
                        "stale_unreviewed_skipped": int(assembled.get("stale_unreviewed_skipped") or 0),
                        "faded_claims_count": len(h_state.get("faded_claims") or []),
                        "legacy_unstructured": bool(h_state.get("legacy_unstructured")),
                        "filtered_excluded_count": assembled["filtered_excluded_count"],
                        "total_chars": assembled["total_chars"],
                        "budget_limit": assembled["budget_limit"],
                        "budget_used": assembled["budget_used"],
                        "temp_override": assembled["temp_override"],
                        "lookup": assembled["lookup"],
                        "referenced_past_quotes": [],
                        "referenced_past_quotes_is_heuristic": True,
                    }
                    if workspace["demo_only"] and workspace["name"] == "体验示例 · 整体认识协同":
                        config["demo_holistic_info"] = {
                            "hits": lookup_info.get("hits") or [],
                            "current_only": turn_policy == "current_only",
                            "implicit_only": turn_policy == "implicit_only",
                        }
                cross_session_tail = []
                timeline_footprints = []
                question_key = companion_question_key(payload.content) if persona_mode != "v1_calm" else ""
                if workspace["strategy"] not in {"none", "holistic"} and turn_policy == "normal" and not is_clarification_turn:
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
                digital_life_notes = []
                if workspace["strategy"] != "none" and persona_mode != "v1_calm" and not current_only and not is_clarification_turn:
                    familiarity = self.memory.interaction_profile(workspace_id)
                    familiarity_text = format_familiarity_context(familiarity)
                    if use_profile:
                        familiarity_text += "\n" + SELF_VOICE
                    if config.get("digital_life_enabled", False):
                        digital_life_notes = self.digital_life.recent_notes_for_prompt(workspace_id, at)
                if workspace["demo_only"] and workspace["name"] == "体验示例 · 跨话题理解":
                    config["demo_profile_used"] = bool(profile and profile["used"])
                if workspace["strategy"] == "holistic" and can_tool_lookup:
                    rejected_note_ids_capture: list[str] = []

                    def _run_tool_search(
                        queries: list[str],
                        include_asst: bool,
                        _reason: str,
                        note_ids: list[str] | None = None,
                    ) -> tuple[str, list[dict]]:
                        req_notes = list(note_ids or [])
                        if not queries and not req_notes:
                            return "未提供检索词或认识编号。", []
                        remaining = min(LOOKUP_BUDGET_CHARS, HOLISTIC_TOTAL_CHARS - len(context) - 2)
                        if remaining < 100:
                            return "本轮历史背景已满，无法核实其他内容。", []
                        combined_hits: list[dict] = []
                        used_chars = 0
                        if req_notes:
                            note_hits, rej_ids = self.holistic.resolve_note_ids(
                                workspace_id,
                                req_notes,
                                allowed_note_ids=allowed_note_ids,
                                note_alias_map=note_alias_map,
                                char_budget=remaining - 48,
                            )
                            rejected_note_ids_capture.extend(rej_ids)
                            for nh in note_hits:
                                combined_hits.append(nh)
                                used_chars += len(nh["content"]) + 48
                        if queries and remaining - used_chars >= 120:
                            q_embs = None
                            if config.get("embedding_model", "").strip():
                                try:
                                    q_embs = self.provider.embed(workspace_id, payload.request_id, queries[:2], config)
                                except Exception:
                                    q_embs = None
                            allow_asst = bool(include_asst or ASSISTANT_RECALL_RE.search(payload.content))
                            search_hits = self.holistic.controlled_search(
                                workspace_id,
                                self.memory,
                                queries[:2],
                                exclude_message_ids=recent_ids_for_lookup,
                                query_embeddings=q_embs,
                                char_budget=max(100, remaining - used_chars - 48),
                                include_assistant=allow_asst,
                                recall_context=payload.content if write_mode == "candidate_b" else "",
                            )
                            seen_ids = {(h.get("id"), h.get("content")) for h in combined_hits}
                            for sh in search_hits:
                                if (sh.get("id"), sh.get("content")) not in seen_ids:
                                    seen_ids.add((sh.get("id"), sh.get("content")))
                                    combined_hits.append(sh)
                        rejection_msg = (
                            f"以下认识编号不在本轮允许核对范围内、对应条目已变更过期或原话已被排除，已拒绝访问（不按同名编号读取新内容）：{', '.join(rejected_note_ids_capture)}。"
                            if rejected_note_ids_capture else ""
                        )
                        if not combined_hits:
                            base_empty = "未在有效历史原话或归档卡片中查到相关记录，请诚实说明没记到，不要编造。"
                            return (f"{rejection_msg}\n{base_empty}".strip() if rejection_msg else base_empty), []
                        formatted = self.holistic.format_lookup_hits(combined_hits, remaining)
                        if rejection_msg:
                            formatted = f"{formatted}\n{rejection_msg}"
                        return formatted, combined_hits

                    try:
                        text, tool_lookup = self.provider.reply_with_tools(
                            workspace_id, payload.request_id, payload.content, recent, context, selected, config,
                            tools=[HOLISTIC_LOOKUP_TOOL],
                            tool_executor=_run_tool_search,
                            cross_session_tail=cross_session_tail,
                            familiarity_text=familiarity_text,
                            timeline_footprints=timeline_footprints,
                            digital_life_notes=digital_life_notes,
                            now_iso=at,
                        )
                        if rejected_note_ids_capture:
                            tool_lookup["rejected_note_ids"] = list(dict.fromkeys(rejected_note_ids_capture))
                        lookup_info = tool_lookup
                        if holistic_debug is not None:
                            holistic_debug["lookup"] = tool_lookup
                            if tool_lookup.get("hits"):
                                remaining = min(LOOKUP_BUDGET_CHARS, HOLISTIC_TOTAL_CHARS - len(context) - 2)
                                hit_block = self.holistic.format_lookup_hits(tool_lookup["hits"], remaining)
                                if hit_block:
                                    context = (context + "\n\n" + hit_block).strip()
                                    holistic_debug["budget_used"]["lookup_quotes"] = len(hit_block)
                                    holistic_debug["total_chars"] = len(context)
                                    if "lookup_quotes" not in holistic_debug["used_sections"]:
                                        holistic_debug["used_sections"].append("lookup_quotes")
                    except ToolsUnsupportedError:
                        # 服务端不支持 tools 参数时，自动退回受控 JSON 检索判断，无需更换模型服务
                        warnings.append("当前模型接口不支持只读工具调用，已自动退回受控 JSON 补查模式。")
                        lookup_info = self.holistic.decide_and_lookup(
                            workspace_id, payload.request_id, payload.content, h_state, recent,
                            self.provider, self.memory, config,
                            exclude_message_id=message_id, history_mode=history_mode,
                        )
                        assembled = self.holistic.assemble_context(
                            workspace_id, payload.content, h_state, recent, lookup_info,
                            active_cards=active_cards, exclude_message_id=message_id,
                            history_mode=history_mode, forced_mention_policy=forced_mp,
                            snapshot=holistic_turn_snap, write_mode=write_mode,
                        )
                        context = assembled["context"]
                        if clarification_notice:
                            context = "\n\n".join(filter(None, (clarification_notice, context)))
                        if holistic_debug is not None:
                            holistic_debug["lookup"] = assembled["lookup"]
                            for key in ("recent_digest_event_ids", "recent_digest_thread_keys", "recent_digest_dedup_skipped"):
                                holistic_debug[key] = assembled.get(key, [])
                            holistic_debug["budget_used"] = assembled["budget_used"]
                            holistic_debug["total_chars"] = assembled["total_chars"]
                            holistic_debug["used_sections"] = assembled["used_sections"]
                        text = self.provider.reply(
                            workspace_id, payload.request_id, payload.content, recent, context, selected, config,
                            cross_session_tail=cross_session_tail,
                            familiarity_text=familiarity_text,
                            timeline_footprints=timeline_footprints,
                            digital_life_notes=digital_life_notes,
                            now_iso=at,
                        )
                else:
                    text = self.provider.reply(
                        workspace_id, payload.request_id, payload.content, recent, context, selected, config,
                        cross_session_tail=cross_session_tail,
                        familiarity_text=familiarity_text,
                        timeline_footprints=timeline_footprints,
                        digital_life_notes=digital_life_notes,
                        now_iso=at,
                    )
                if holistic_debug is not None and not current_only:
                    seen_sections = set(holistic_debug["used_sections"])
                    visible = [ev for ev in h_state.get("evidence", []) if ev["section"] in seen_sections]
                    holistic_debug["referenced_past_quotes"] = self.holistic.post_reply_audit(
                        text, {"evidence": visible}, lookup_info,
                    )
                reply_meta = self.provider.pop_reply_meta(payload.request_id) if hasattr(self.provider, "pop_reply_meta") else {}
                response_id = uid()
                at = self.store.now(workspace_id)
                turn_index = self.memory.next_turn_index(workspace_id, session_id)
                with self.store.connect() as db:
                    db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (response_id, workspace_id, session_id, "assistant", text, at, payload.request_id))
                    asst_rowid = db.execute("SELECT rowid FROM messages WHERE id=?", (response_id,)).fetchone()["rowid"]
                if holistic_turn_snap is not None:
                    holistic_turn_snap["all_rows"].append({
                        "rowid": asst_rowid, "id": response_id, "session_id": session_id,
                        "role": "assistant", "content": text, "created_at": at, "request_id": payload.request_id,
                    })
                if workspace["strategy"] == "lifecycle" and selected:
                    self.memory.record_delivered_recalls(
                        workspace_id, session_id, turn_index, selected,
                        explicit_recall=bool((retrieval_report or {}).get("explicit_recall")),
                        at=at,
                    )
                post = self._run_post_reply_memory_updates(
                    workspace, session_id, message_id, response_id, payload.request_id,
                    payload.content, text, config,
                    turn_policy=turn_policy, skip_extract=(skip_extract or is_clarification_turn),
                    disable_stance=(disable_stance or is_clarification_turn), persona_mode=persona_mode,
                    corrected_this_turn=corrected_this_turn,
                    holistic_turn_snap=holistic_turn_snap,
                    reply_meta=reply_meta,
                    sync_review=False,
                )
                stance_ids = post["stance_ids"]
                review_mode = post["review_mode"]
                rev_reason = post["review_reason"]
                warnings.extend(post["warnings"])
                calls = self.store.rows("SELECT stage,provider,model,input_tokens,output_tokens,latency_ms,success FROM llm_calls WHERE workspace_id=? AND request_id=? ORDER BY rowid", (workspace_id, payload.request_id))
                if holistic_debug is not None:
                    holistic_debug["write_mode"] = write_mode
                    holistic_debug["view_mode"] = h_state.get("view_mode", "storage")
                    holistic_debug["control_intent"] = control_intent["kind"]
                    holistic_debug["withdrawal_resolution"] = withdrawal_resolution
                    holistic_debug["control_receipt_state"] = control_receipt_state
                    holistic_debug["local_withdrawal_executed"] = local_withdrawal_executed
                    holistic_debug["excluded_target_id"] = excluded_target_id
                    holistic_debug["foreground_extract_ran"] = bool(run_foreground_extract)
                    holistic_debug["stance_extract_enabled"] = not disable_stance
                    holistic_debug["immediate_correction_triggered"] = immediate_correction_triggered
                    holistic_debug["reviewed_this_turn"] = review_mode == "sync"
                    holistic_debug["review_queued"] = review_mode == "background"
                    holistic_debug["review_mode"] = review_mode
                    holistic_debug["review_reason"] = rev_reason
                recent_window_msgs = recent
                near_tl_text = format_near_timeline(cross_session_tail, now_iso=at) if cross_session_tail else ""
                mid_tl_text = format_mid_timeline(timeline_footprints, now_iso=at) if timeline_footprints else ""
                lookup_hits_dbg = (holistic_debug.get("lookup") or {}).get("hits") or [] if holistic_debug else []
                context_breakdown = {
                    "long_term": {
                        "chars": len(context),
                        "bytes": len(context.encode("utf-8")),
                        "limit": HOLISTIC_TOTAL_CHARS if workspace["strategy"] == "holistic" else CONTEXT_BYTES,
                        "unit": "chars" if workspace["strategy"] == "holistic" else "bytes",
                        "sections": list(holistic_debug.get("used_sections") or []) if holistic_debug else [],
                        "selected_cards": len(selected) if workspace["strategy"] == "lifecycle" else 0,
                    },
                    "current_window": {
                        "messages": len(recent_window_msgs),
                        "chars": sum(len(m["content"]) for m in recent_window_msgs),
                    },
                    "cross_window": {
                        "near_messages": len(cross_session_tail),
                        "near_chars": len(near_tl_text),
                        "mid_days": len(timeline_footprints),
                        "mid_chars": len(mid_tl_text),
                        "unreviewed_verbatim_chars": (holistic_debug.get("budget_used") or {}).get("cross_recent_verbatim", 0) if holistic_debug else 0,
                    },
                    "tool_results": {
                        "hits": len(lookup_hits_dbg),
                        "chars": (holistic_debug.get("budget_used") or {}).get("lookup_quotes", 0) if holistic_debug else 0,
                        "note_ids": list((holistic_debug.get("lookup") or {}).get("note_ids") or []) if holistic_debug else [],
                        "queries": list((holistic_debug.get("lookup") or {}).get("queries") or []) if holistic_debug else [],
                        "rejected_note_ids": list((holistic_debug.get("lookup") or {}).get("rejected_note_ids") or []) if holistic_debug else [],
                    },
                }
                debug = {
                    "strategy": workspace["strategy"],
                    "history_mode": requested_mode,
                    "past_policy": turn_policy,
                    "policy_source": turn_policy_source,
                    "provider": config["provider"],
                    "model": config["model"] if config["provider"] == "api" else "rule-demo-v0.4",
                    "temperature": reply_meta.get("temperature"),
                    "reasoning_effort": reply_meta.get("reasoning_effort"),
                    "reasoning": reply_meta.get("reasoning"),
                    "context_breakdown": context_breakdown,
                    "memory_context": context,
                    "memory_bytes": len(context.encode("utf-8")),
                    "budget_bytes": HOLISTIC_TOTAL_CHARS if workspace["strategy"] == "holistic" else CONTEXT_BYTES,
                    "selected_memories": [
                        {k: m.get(k) for k in ["id", "kind", "content", "scope", "habit_mode", "relevance",
                                              "score", "strength", "recalled_from_archive", "admission_probability",
                                              "recall_anchor", "source_quote", "source_date"]}
                        for m in selected
                    ] if workspace["strategy"] == "lifecycle" else [],
                    "written_memory_ids": changed,
                    "habit_report": habit_report,
                    "profile": profile,
                    "holistic": holistic_debug,
                    "consolidated_memory_ids": consolidated_ids,
                    "agent_stance_ids": stance_ids,
                    "buffered_open_loop_ids": opened_loops,
                    "resolved_open_loop_ids": list(dict.fromkeys(auto_resolved + ext_resolved)),
                    "familiarity": familiarity,
                    "retrieval_report": retrieval_report if workspace["strategy"] == "lifecycle" else None,
                    "warnings": warnings,
                    "stage_outcomes": {
                        "extract": pre["extract_stage"],
                        "extract_stance": post["stance_stage"],
                        "holistic_review": post["review_stage"],
                    },
                    "calls": calls,
                    "recent_message_ids": [m["id"] for m in recent_window_msgs],
                    "cross_session_tail_ids": [m["id"] for m in cross_session_tail],
                    "cross_session_tail_preview": [
                        {"role": m["role"], "content": m["content"][:120], "created_at": m["created_at"]}
                        for m in cross_session_tail
                    ],
                    "near_timeline_context": near_tl_text,
                    "mid_timeline_context": mid_tl_text,
                    "digital_life_context": format_digital_life_context(digital_life_notes, now_iso=at) if digital_life_notes else "",
                    "digital_life_ids": [n["id"] for n in digital_life_notes],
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
                    "response_posture": reply_meta.get("response_posture"),
                    "response_posture_label": reply_meta.get("response_posture_label"),
                    "ai_ism_hits": reply_meta.get("ai_ism_hits", []),
                    "rewritten": reply_meta.get("rewritten", False),
                }
                with self.store.connect() as db:
                    if use_profile:
                        save_signals(db, message_id, observations)
                    db.execute("UPDATE turns SET assistant_message_id=?,status='completed',debug_json=? WHERE id=?", (response_id, dumps(debug), turn_id))
                message = self.store.one("SELECT * FROM messages WHERE id=?", (response_id,))
                return {"message": message, "debug": debug, "turn_id": turn_id, "cached": False}
            except ProviderError:
                with self.store.connect() as db:
                    db.execute("UPDATE turns SET status='failed' WHERE id=?", (turn_id,))
                raise

    def replay_fixed_turn(
        self,
        workspace_id: str,
        session_id: str,
        user_text: str,
        fixed_assistant_text: str,
        request_id: str,
        config_override: dict | None = None,
        *,
        history_mode: str = "auto",
    ) -> dict:
        """固定双方历史原话的回放适配器（供公平对照脚本使用）：
        固定回复仅替代回复生成，控制、过滤、抽取、立场与定期复盘完全复用 chat() 的同一条管线。
        """
        with self.locks[workspace_id]:
            workspace = self.store.workspace(workspace_id)
            self.store.session(workspace_id, session_id)
            config = self.workspace_config(workspace, config_override)
            at = self.store.now(workspace_id)
            turn_policy, _ = resolve_past_policy(user_text, history_mode)
            message_id, response_id, turn_id = uid(), uid(), uid()
            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                    (message_id, workspace_id, session_id, "user", user_text, at, request_id),
                )
                db.execute(
                    """INSERT INTO turns(id,workspace_id,session_id,request_id,user_message_id,status,
                       created_at,history_mode,past_policy) VALUES(?,?,?,?,?,'pending',?,?,?)""",
                    (turn_id, workspace_id, session_id, request_id, message_id, at, history_mode, turn_policy),
                )
                db.execute("UPDATE sessions SET title=? WHERE id=? AND title='新的聊天'", (user_text[:24], session_id))

            persona_mode = "v2_banter" if config.get("persona_mode") == "v2_direct" else config.get("persona_mode", "v2_banter")
            write_mode = self.effective_holistic_mode(workspace, config)
            disable_stance = bool(
                config.get("disable_stance_extract")
                or (workspace["strategy"] == "holistic" and write_mode in {"no_stance", "candidate_a", "candidate_b"})
            )
            use_profile = bool(
                turn_policy != "current_only"
                and workspace["profile_enabled"]
                and workspace["strategy"] == "lifecycle"
                and persona_mode == "v2_banter"
            )
            pre = self._run_turn_controls_and_extract(
                workspace, session_id, turn_id, message_id, request_id, user_text, at,
                history_mode=history_mode, turn_policy=turn_policy, config=config,
                skip_extract=False, use_profile=use_profile,
            )
            holistic_turn_snap = pre["holistic_turn_snap"]
            warnings = list(pre["warnings"])
            changed = list(pre["changed"])

            with self.store.connect() as db:
                db.execute(
                    "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                    (response_id, workspace_id, session_id, "assistant", fixed_assistant_text, at, request_id),
                )
                asst_rowid = db.execute("SELECT rowid FROM messages WHERE id=?", (response_id,)).fetchone()["rowid"]
                if use_profile and pre["observations"]:
                    save_signals(db, message_id, pre["observations"])
            if holistic_turn_snap is not None:
                holistic_turn_snap["all_rows"].append({
                    "rowid": asst_rowid, "id": response_id, "session_id": session_id,
                    "role": "assistant", "content": fixed_assistant_text, "created_at": at, "request_id": request_id,
                })

            post = self._run_post_reply_memory_updates(
                workspace, session_id, message_id, response_id, request_id,
                user_text, fixed_assistant_text, config,
                turn_policy=turn_policy, skip_extract=False,
                disable_stance=disable_stance, persona_mode=persona_mode,
                corrected_this_turn=pre["corrected_this_turn"],
                holistic_turn_snap=holistic_turn_snap,
                reply_meta={},
                sync_review=True,
            )
            stance_ids = post["stance_ids"]
            review_mode = post["review_mode"]
            rev_reason = post["review_reason"]
            warnings.extend(post["warnings"])

            with self.store.connect() as db:
                db.execute(
                    "UPDATE turns SET assistant_message_id=?,status='completed',debug_json=? WHERE id=?",
                    (
                        response_id,
                        dumps({
                            "fixed_replay": True,
                            "write_mode": write_mode,
                            "control_intent": pre["control_intent"]["kind"],
                            "local_withdrawal_executed": pre["local_withdrawal_executed"],
                            "excluded_target_id": pre["excluded_target_id"],
                            "review_mode": review_mode,
                            "review_reason": rev_reason,
                        }),
                        turn_id,
                    ),
                )

            calls = self.store.rows(
                """SELECT stage,provider,model,input_tokens,output_tokens,latency_ms,success
                   FROM llm_calls WHERE workspace_id=? AND request_id=? ORDER BY rowid""",
                (workspace_id, request_id),
            )
            return {
                "turn_id": turn_id,
                "user_message_id": message_id,
                "assistant_message_id": response_id,
                "written_memory_ids": changed,
                "agent_stance_ids": stance_ids,
                "control_intent": pre["control_intent"]["kind"],
                "local_withdrawal_executed": pre["local_withdrawal_executed"],
                "excluded_target_id": pre["excluded_target_id"],
                "review_mode": review_mode,
                "review_reason": rev_reason,
                "stage_outcomes": {
                    "extract": pre["extract_stage"],
                    "extract_stance": post["stance_stage"],
                    "holistic_review": post["review_stage"],
                },
                "warnings": warnings,
                "calls": calls,
            }

    def _should_run_foreground_extract(
        self,
        strategy: str,
        user_text: str,
        config: dict,
        *,
        history_mode: str = "auto",
    ) -> bool:
        """统一判断普通轮是否需要跑前台逐轮抽取（v0.6.4 默认全跑；候选 A/B 仅在明确事实更正/改口/长期称呼约定时运行）。"""
        if strategy == "none":
            return False
        write_mode = str(config.get("holistic_write_mode") or "standard")
        if strategy == "holistic" and write_mode in {"candidate_a", "candidate_b"}:
            return self.holistic.needs_immediate_turn_extract(user_text, history_mode)
        return True

    def retry_turn(self, workspace_id: str, session_id: str, turn_id: str, config_override=None):
        """重新生成当前会话最后一轮回复（同时支持失败轮次重试与已完成轮次重新生成），不重复写入用户消息。"""
        from .models import ChatInput

        with self.locks[workspace_id]:
            self.store.workspace(workspace_id)
            self.store.session(workspace_id, session_id)
            latest = self.store.one(
                "SELECT * FROM turns WHERE workspace_id=? AND session_id=? ORDER BY rowid DESC LIMIT 1",
                (workspace_id, session_id),
            )
            if not latest or latest["id"] != turn_id:
                raise ValueError("仅支持重试当前对话的最后一轮消息。")
            user_msg = self.store.one("SELECT * FROM messages WHERE id=?", (latest["user_message_id"],))
            if not user_msg:
                raise LookupError("原始用户消息不存在。")
            was_completed = latest["status"] == "completed"
            history_mode, saved_policy = saved_history_controls(latest)
            old_assistant_id = latest.get("assistant_message_id")
            new_req_id = uid()
            with self.store.connect() as db:
                db.execute(
                    """UPDATE turns SET request_id=?, assistant_message_id=NULL, status='pending',
                       debug_json='{}', history_mode=?, past_policy=? WHERE id=?""",
                    (new_req_id, history_mode, saved_policy, turn_id),
                )
                if old_assistant_id:
                    old_asst = db.execute("SELECT created_at FROM messages WHERE id=?", (old_assistant_id,)).fetchone()
                    affected = [
                        row["memory_id"]
                        for row in db.execute(
                            "SELECT DISTINCT memory_id FROM memory_sources WHERE message_id=?",
                            (old_assistant_id,),
                        ).fetchall()
                    ]
                    db.execute("DELETE FROM memory_sources WHERE message_id=?", (old_assistant_id,))
                    for mid in affected:
                        rem = db.execute("SELECT COUNT(*) AS count FROM memory_sources WHERE memory_id=?", (mid,)).fetchone()["count"]
                        if rem == 0:
                            db.execute("DELETE FROM memories WHERE workspace_id=? AND id=?", (workspace_id, mid))
                    if old_asst:
                        db.execute(
                            "DELETE FROM recall_ledger WHERE workspace_id=? AND session_id=? AND delivered_at=?",
                            (workspace_id, session_id, old_asst["created_at"]),
                        )
                    db.execute("DELETE FROM messages WHERE workspace_id=? AND id=?", (workspace_id, old_assistant_id))
                    # P0 FIX (Item C, v0.5.3): ALWAYS emit an invalidation event on retry_turn for holistic
                    # spaces so any in-flight background review snapshot referencing old_assistant_id is rejected!
                    ws_cur = db.execute("SELECT strategy FROM workspaces WHERE id=?", (workspace_id,)).fetchone()
                    if ws_cur and ws_cur["strategy"] == "holistic":
                        stamp = self.store.now(workspace_id)
                        self.store.log(
                            db, workspace_id, None, "holistic_source_invalidated",
                            "重新生成助手回复，使进行中的旧整体复盘快照失效",
                            None, {"message_id": old_assistant_id, "reason": "retry_turn"}, stamp,
                        )
                        hrow = db.execute("SELECT evidence_json FROM holistic_state WHERE workspace_id=?", (workspace_id,)).fetchone()
                        if hrow and old_assistant_id in (hrow["evidence_json"] or ""):
                            self.holistic.mark_dirty(db, workspace_id, {old_assistant_id}, clear_stale=True, at=stamp)
                db.execute("UPDATE messages SET request_id=? WHERE id=?", (new_req_id, user_msg["id"]))
            return self.chat(
                workspace_id,
                session_id,
                ChatInput(content=user_msg["content"], request_id=new_req_id, history_mode=history_mode),
                config_override=config_override,
                skip_extract=was_completed,
            )

    def refresh_digital_life(self, workspace_id: str, *, force: bool = False, config_override=None, feed_fetcher=None) -> dict:
        with self.locks[workspace_id]:
            workspace = self.store.workspace(workspace_id)
            if workspace["demo_only"]:
                return {"action": "SKIPPED", "note": None, "reason": "离线演示空间不访问外部资讯。"}
            config = self.workspace_config(workspace, config_override)
            return self.digital_life.refresh_daily(
                workspace_id, self.provider, config, force=force, feed_fetcher=feed_fetcher,
            )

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
            config = self.workspace_config(self.store.workspace(workspace_id), config_override)
            return self.proactive.evaluate_and_act(
                workspace_id, session_id, self.provider, config,
                manual=manual, allow_proactive=allow_proactive,
            )

    def timeline_overview(self, workspace_id: str) -> dict:
        self.store.workspace(workspace_id)
        cutoff_at = self.store.context_cutoff(workspace_id)
        footprints = self.timeline.list_footprints(workspace_id, cutoff_created_at=cutoff_at)
        return {"footprints": footprints, "cutoff_created_at": cutoff_at}

    def delete_session(self, workspace_id: str, session_id: str) -> dict:
        """删除单条会话，失效涉及该会话的派生印象，保留有独立支撑的原始记忆。"""
        with self.locks[workspace_id]:
            self.store.workspace(workspace_id)
            target = self.store.session(workspace_id, session_id)
            at = self.store.now(workspace_id)
            with self.store.connect() as db:
                msg_rows = db.execute(
                    "SELECT id, created_at FROM messages WHERE workspace_id=? AND session_id=?",
                    (workspace_id, session_id),
                ).fetchall()
                msg_ids = [row["id"] for row in msg_rows]
                affected_days = sorted({row["created_at"][:10] for row in msg_rows if row["created_at"]})
                first_sources = {}
                if msg_ids:
                    placeholders = ",".join("?" * len(msg_ids))
                    first_sources = {r["id"]: r for r in db.execute("""
                        SELECT m.id, m.kind, m.embedding_json IS NOT NULL AS embedded,
                            (SELECT s.message_id FROM memory_sources s
                             WHERE s.memory_id=m.id ORDER BY s.rowid LIMIT 1) AS original_id
                        FROM memories m WHERE workspace_id=? AND id IN (
                            SELECT memory_id FROM memory_sources WHERE message_id IN (SELECT value FROM json_each(?))
                        )
                    """, (workspace_id, dumps(msg_ids)))}
                    self.memory.invalidate_stances(db, workspace_id, set(msg_ids), set(first_sources), at)
                    # 其余窗口曾引用被删内容的助手回复不应再从近期流水原样带回。
                    # 只在有相应证据时截断至最后一条受影响的回复，保留更晚的新对话。
                    cutoff = db.execute("""
                        SELECT MAX(a.created_at) FROM turns t JOIN messages a ON a.id=t.assistant_message_id
                        WHERE t.workspace_id=? AND t.session_id<>? AND json_valid(t.debug_json)
                          AND (EXISTS (SELECT 1 FROM json_each(t.debug_json,'$.cross_session_tail_ids') j
                                WHERE j.value IN (SELECT value FROM json_each(?)))
                            OR EXISTS (SELECT 1 FROM json_each(t.debug_json,'$.recent_message_ids') j
                                WHERE j.value IN (SELECT value FROM json_each(?)))
                            OR EXISTS (SELECT 1 FROM json_each(t.debug_json,'$.selected_memories') j
                                WHERE json_extract(j.value,'$.id') IN (SELECT value FROM json_each(?))))
                    """, (workspace_id, session_id, dumps(msg_ids), dumps(msg_ids), dumps(list(first_sources)))).fetchone()[0]
                    if cutoff:
                        self.store.log(db, workspace_id, None, "context_reset", "停止引用已删除会话的旧回复", at=cutoff)
                    self.memory.invalidate_impressions(db, workspace_id, msg_ids, at)
                    db.execute(
                        f"DELETE FROM memory_sources WHERE message_id IN ({placeholders})",
                        msg_ids,
                    )
                    db.execute(
                        f"DELETE FROM mind_buffer WHERE workspace_id=? AND source_message_id IN ({placeholders})",
                        [workspace_id, *msg_ids],
                    )
                db.execute(
                    "UPDATE mind_buffer SET delivered_session_id=NULL, delivered_message_id=NULL WHERE workspace_id=? AND delivered_session_id=?",
                    (workspace_id, session_id),
                )
                db.execute("DELETE FROM mind_buffer WHERE workspace_id=? AND session_id=?", (workspace_id, session_id))
                db.execute("DELETE FROM recall_ledger WHERE workspace_id=? AND session_id=?", (workspace_id, session_id))
                db.execute("DELETE FROM turns WHERE workspace_id=? AND session_id=?", (workspace_id, session_id))
                db.execute("DELETE FROM messages WHERE workspace_id=? AND session_id=?", (workspace_id, session_id))
                db.execute("DELETE FROM sessions WHERE workspace_id=? AND id=?", (workspace_id, session_id))

                removed_orphan_memories = 0
                needs_vectors = 0
                for mem_id, source in first_sources.items():
                    if source["kind"] == "impression":
                        continue
                    remaining = db.execute("""
                        SELECT s.quote, msg.created_at FROM memory_sources s
                        JOIN messages msg ON s.message_id=msg.id
                        WHERE s.memory_id=? AND msg.workspace_id=? ORDER BY msg.rowid LIMIT 1
                    """, (mem_id, workspace_id)).fetchone()
                    if remaining is None:
                        db.execute("DELETE FROM memories WHERE workspace_id=? AND id=?", (workspace_id, mem_id))
                        removed_orphan_memories += 1
                    elif source["original_id"] in msg_ids or db.execute(
                        """SELECT 1 FROM memory_changes WHERE memory_id=?
                           AND action IN ('holistic_episode_created','holistic_episode_merged')""", (mem_id,)
                    ).fetchone():
                        # 原始卡片的首条引文也可能已删除。仅使用仍有来源的文字，
                        # 不从另一次提及推断已删除的修饰语，也不覆盖用户手动修订。
                        quote = remaining["quote"][:600]
                        updated = db.execute("""
                            UPDATE memories SET content=?,topics=?,event_time=NULL,emotion='',
                                interaction_note='',embedding_json=NULL,consolidated=0,created_at=?,updated_at=?
                            WHERE id=? AND workspace_id=? AND NOT EXISTS (
                                SELECT 1 FROM memory_changes WHERE memory_id=? AND action='user_edited'
                                AND json_type(after_json,'$.content') IS NOT NULL
                            )
                        """, (quote, dumps(topic_tags(quote)), remaining["created_at"], at, mem_id, workspace_id, mem_id))
                        if updated.rowcount and source["embedded"]:
                            needs_vectors += 1

                for day_key in affected_days:
                    db.execute(
                        "DELETE FROM timeline_footprints WHERE workspace_id=? AND day_key=?",
                        (workspace_id, day_key),
                    )
                db.execute("UPDATE workspaces SET summary='',summary_dirty=1 WHERE id=?", (workspace_id,))
                self.holistic.reconcile_threads_in_db(db, workspace_id, at)
                self.holistic.mark_dirty(db, workspace_id, msg_ids, clear_stale=True, at=at)
                self.store.log(
                    db,
                    workspace_id,
                    None,
                    "session_deleted",
                    f"用户删除对话「{target['title'][:40]}」",
                    {"session_id": session_id, "title": target["title"], "message_count": len(msg_ids)},
                    {"removed_orphan_memories": removed_orphan_memories, "vectors_invalidated": needs_vectors},
                    at,
                )

            remaining_sessions = self.store.rows(
                "SELECT * FROM sessions WHERE workspace_id=? ORDER BY rowid DESC",
                (workspace_id,),
            )
            if remaining_sessions:
                next_session = remaining_sessions[0]
            else:
                next_session = self.store.create_session(workspace_id)
                remaining_sessions = [next_session]
            return {
                "deleted": True,
                "session_id": session_id,
                "removed_messages": len(msg_ids),
                "removed_orphan_memories": removed_orphan_memories,
                "vectors_invalidated": needs_vectors,
                "next_session": next_session,
                "sessions": remaining_sessions,
            }

    def reindex_embeddings(self, workspace_id: str, *, force: bool = False, config_override=None) -> dict:
        """为当前记忆空间的活跃与已归档记录补算（或全量重算）语义向量。"""
        with self.locks[workspace_id]:
            workspace = self.store.workspace(workspace_id)
            if workspace["demo_only"]:
                raise ValueError("离线演示空间不请求向量接口。请切换到普通空间。")
            config = self.workspace_config(workspace, config_override)
            emb_model = (config.get("embedding_model") or "").strip()
            if config.get("provider") != "api" or not emb_model:
                raise ValueError("请先在模型设置中切换到真实大模型，并填写 Embedding 模型名称。")
            records = [m for m in self.memory.list(workspace_id) if m["status"] in {"active", "archived"}]
            targets = [m for m in records if force or not m.get("embedding")]
            if not targets:
                return {"updated": 0, "skipped": len(records), "total": len(records), "model": emb_model}
            req_id = f"reindex:{uid()}"
            updated = 0
            chunk_size = 24
            for offset in range(0, len(targets), chunk_size):
                batch = targets[offset : offset + chunk_size]
                texts = [
                    m["content"] + (" " + m["interaction_note"] if m.get("interaction_note") else "")
                    for m in batch
                ]
                vectors = self.provider.embed(workspace_id, req_id, texts, config)
                if not vectors or len(vectors) != len(batch):
                    raise ProviderError("Embedding 返回向量条数与待补算记忆数量不一致。")
                with self.store.connect() as db:
                    for mem, vec in zip(batch, vectors):
                        db.execute(
                            "UPDATE memories SET embedding_json=? WHERE id=? AND workspace_id=?",
                            (dumps(vec), mem["id"], workspace_id),
                        )
                        updated += 1
            return {
                "updated": updated,
                "skipped": len(records) - len(targets),
                "total": len(records),
                "model": emb_model,
            }

    def review_holistic(self, workspace_id: str, *, force: bool = True, config_override=None) -> dict:
        """手动或定时触发一次整体认识复盘整理。"""
        with self.locks[workspace_id]:
            workspace = self.store.workspace(workspace_id)
            if workspace["strategy"] != "holistic":
                raise ValueError("仅整体认识协同空间（holistic）支持四块复盘整理。")
            config = self.workspace_config(workspace, config_override)
            write_mode = self.effective_holistic_mode(workspace, config)
            mode = self._schedule_holistic_review(
                workspace_id, f"review:{uid()}", config, "manual" if force else "auto", sync=True,
            )
            return {
                **self.holistic.get_state(workspace_id, memory_engine=self.memory, write_mode=write_mode),
                "review_mode": mode,
                "warnings": self.holistic_review_status(workspace_id)["last_warnings"],
            }

    def exclude_holistic_evidence(self, workspace_id: str, message_id: str) -> dict:
        with self.locks[workspace_id]:
            workspace = self.store.workspace(workspace_id)
            if workspace["strategy"] != "holistic":
                raise ValueError("仅整体认识协同空间（holistic）支持移除整体认识依据。")
            write_mode = self.effective_holistic_mode(workspace)
            return self.holistic.exclude_evidence(
                workspace_id, message_id, memory_engine=self.memory, write_mode=write_mode,
            )

    def detail(self, workspace_id, memory_id):
        memory = self.memory.get(workspace_id, memory_id)
        sources = self.store.rows("SELECT s.*,m.role AS source_role,m.content AS original_content,m.session_id,m.created_at FROM memory_sources s JOIN messages m ON m.id=s.message_id WHERE s.memory_id=? AND m.workspace_id=? ORDER BY m.rowid", (memory_id, workspace_id))
        changes = self.store.rows("SELECT * FROM memory_changes WHERE memory_id=? AND workspace_id=? ORDER BY rowid DESC", (memory_id, workspace_id))
        return {"memory": memory, "sources": sources, "changes": changes}

    def export(self, workspace_id):
        workspace = self.store.workspace(workspace_id)
        parts = ["# " + workspace["name"], "", "此文件是数据库的只读导出；修改文件不会写回应用。", ""]
        if workspace["strategy"] == "holistic":
            write_mode = self.effective_holistic_mode(workspace)
            h = self.holistic.get_state(workspace_id, memory_engine=self.memory, write_mode=write_mode)
            fourth_title = "### ④ 近况与进展" if write_mode == "candidate_b" else "### ④ 近期发生了什么"
            parts += [
                "## 四块整体认识", "",
                "### ① 我眼中的你", h["user_model"] or "（尚未复盘）", "",
                "### ② 我们之间的关系", h["relationship_model"] or "（尚未复盘）", "",
                "### ③ 我对自己的认识", h["self_model"] or "（尚未复盘）", "",
                fourth_title, h["recent_digest"] or "（尚未复盘）", "",
            ]
        parts += ["## 当前可用记忆", ""]
        for memory in self.memory.list(workspace_id):
            if memory["status"] == "active":
                extra = f"（适用：{memory['scope']}）" if memory.get("scope") else ""
                parts.append(f"- [{memory['kind']}]{extra} {memory['content']}（来源：{memory['id']}）")
        parts += ["", "## 历史状态", ""]
        for memory in self.memory.list(workspace_id):
            if memory["status"] != "active":
                parts.append(f"- [{memory['status']}] {memory['content']}")
        return "\n".join(parts) + "\n"
