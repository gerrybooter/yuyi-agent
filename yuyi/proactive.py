"""思维缓冲区与主动发言门控（Mind Buffer / NO_REPLY）。

方法依据：
- AnthroDial (V2#086): Mind Buffer 解耦内部待表达念头与实际发出时机；
- Relic & Gumi (V2#080): NO_REPLY 是一等合法决策，宁可保持克制沉默也不打破相处分寸；
- MemoProAgent (V2#081) + EverMemOS (V2#008) + ComPeer (V2#060): 仅追踪未闭环事项、限定有效时间窗与防反复打扰冷却。
"""
from __future__ import annotations

from datetime import datetime, timedelta
from .memory import normalized, topic_tags
from .models import OpenLoopCandidate
from .store import uid

PROACTIVE_COOLDOWN_HOURS = 12.0
BOUNDARY_COOLDOWN_HOURS = 48.0
MIN_RECHECK_HOURS = 6.0
MIN_SALIENT_PROACTIVE = 0.45

CLOSURE_CUES = (
    "交完了", "写完了", "弄完了", "搞定了", "考完了", "面完了", "结束了",
    "通过了", "拿到了", "没过", "黄了", "取消了", "不去了", "退烧了",
    "病好了", "解决了", "搞妥了", "答辩完了",
)
BOUNDARY_CUES = (
    "别烦我", "别问了", "先别问了", "不用再问", "别再提", "不想提", "不用问", "打住", "离我远点", "不想聊这个",
)
_DEICTIC_TOPIC_CUES = ("这事", "这件事", "那个事", "那件事", "此事", "先别问", "别问了")


def _text_overlap(text_a: str, text_b: str) -> float:
    norm_a, norm_b = normalized(text_a), normalized(text_b)
    if len(norm_a) < 2 or len(norm_b) < 2:
        return 0.0
    grams_a = {norm_a[i : i + 2] for i in range(len(norm_a) - 1)}
    grams_b = {norm_b[i : i + 2] for i in range(len(norm_b) - 1)}
    if not grams_a or not grams_b:
        return 0.0
    return len(grams_a & grams_b) / max(1, min(len(grams_a), len(grams_b)))


def _shares_specific_topic(text_a: str, text_b: str) -> bool:
    topics_a = set(topic_tags(text_a)) - {"情绪", "交流"}
    topics_b = set(topic_tags(text_b)) - {"情绪", "交流"}
    return bool(topics_a & topics_b)


class MindBuffer:
    def __init__(self, store):
        self.store = store

    @staticmethod
    def _hours_between(later_iso: str, earlier_iso: str) -> float:
        later = datetime.fromisoformat(later_iso)
        earlier = datetime.fromisoformat(earlier_iso)
        if (later.tzinfo is None) != (earlier.tzinfo is None):
            later = later.replace(tzinfo=None)
            earlier = earlier.replace(tzinfo=None)
        return (later - earlier).total_seconds() / 3600.0

    def _annotate(self, row: dict, now_iso: str) -> dict:
        item = dict(row)
        if item["status"] != "pending":
            item["window_state"] = item["status"]
        elif now_iso < item["earliest_at"]:
            item["window_state"] = "waiting"
        elif now_iso > item["expires_at"]:
            item["window_state"] = "expired"
        else:
            item["window_state"] = "due"
        return item

    def sync_lifecycle(self, workspace_id: str, cutoff_created_at: str | None = None) -> None:
        at = self.store.now(workspace_id)
        cutoff = cutoff_created_at if cutoff_created_at is not None else self.store.context_cutoff(workspace_id)
        pending = self.store.rows(
            "SELECT * FROM mind_buffer WHERE workspace_id=? AND status='pending'",
            (workspace_id,),
        )
        for row in pending:
            if cutoff and row["created_at"] <= cutoff:
                reason = "受更正/撤回/删卡截断影响，已抑制主动提及"
                with self.store.connect() as db:
                    db.execute(
                        "UPDATE mind_buffer SET status='suppressed',updated_at=?,decision_reason=? WHERE id=? AND status='pending'",
                        (at, reason, row["id"]),
                    )
                    self.store.log(db, workspace_id, None, "loop_suppressed", reason, {"id": row["id"]}, {"loop_key": row["loop_key"]}, at)
            elif at > row["expires_at"]:
                reason = "超过有效追问时间窗，自然过期"
                with self.store.connect() as db:
                    db.execute(
                        "UPDATE mind_buffer SET status='expired',updated_at=?,decision_reason=? WHERE id=? AND status='pending'",
                        (at, reason, row["id"]),
                    )
                    self.store.log(db, workspace_id, None, "loop_expired", reason, {"id": row["id"]}, {"loop_key": row["loop_key"]}, at)

    def list_items(self, workspace_id: str) -> list[dict]:
        self.store.workspace(workspace_id)
        self.sync_lifecycle(workspace_id)
        now_iso = self.store.now(workspace_id)
        rows = self.store.rows(
            """SELECT * FROM mind_buffer WHERE workspace_id=?
               ORDER BY CASE WHEN status='pending' THEN 0 ELSE 1 END, created_at DESC, rowid DESC""",
            (workspace_id,),
        )
        return [self._annotate(row, now_iso) for row in rows]

    def list_pending(self, workspace_id: str) -> list[dict]:
        self.store.workspace(workspace_id)
        self.sync_lifecycle(workspace_id)
        now_iso = self.store.now(workspace_id)
        rows = self.store.rows(
            "SELECT * FROM mind_buffer WHERE workspace_id=? AND status='pending' ORDER BY salience DESC, earliest_at ASC",
            (workspace_id,),
        )
        return [self._annotate(row, now_iso) for row in rows]

    def ingest_open_loops(
        self,
        workspace_id: str,
        session_id: str,
        message_id: str,
        candidates: list[OpenLoopCandidate],
        at: str | None = None,
    ) -> tuple[list[str], list[str], list[str]]:
        if not candidates:
            return [], [], []
        message = self.store.one(
            "SELECT * FROM messages WHERE id=? AND workspace_id=? AND role='user'",
            (message_id, workspace_id),
        )
        if not message:
            raise ValueError("未闭环事项只能关联当前空间的用户原文。")
        now_iso = at or self.store.now(workspace_id)
        opened, resolved, warnings = [], [], []
        for cand in candidates:
            if cand.evidence_quote.strip() not in message["content"]:
                warnings.append("未闭环抽取引文不在用户原文中，已跳过。")
                continue
            if cand.operation == "resolve":
                pending = self.store.rows(
                    "SELECT * FROM mind_buffer WHERE workspace_id=? AND status='pending'",
                    (workspace_id,),
                )
                matched = [
                    row for row in pending
                    if row["loop_key"] == cand.key or _text_overlap(cand.summary, row["summary"]) >= 0.25
                ]
                for row in matched:
                    reason = "用户已反馈进展或结果，自动闭环"
                    with self.store.connect() as db:
                        db.execute(
                            "UPDATE mind_buffer SET status='resolved',updated_at=?,decision_reason=? WHERE id=?",
                            (now_iso, reason, row["id"]),
                        )
                        self.store.log(db, workspace_id, None, "loop_resolved", reason, {"id": row["id"]}, {"loop_key": row["loop_key"]}, now_iso)
                    resolved.append(row["id"])
                continue

            base_dt = datetime.fromisoformat(now_iso)
            earliest_at = (base_dt + timedelta(hours=cand.follow_up_after_hours)).isoformat()
            expires_hours = max(cand.expires_after_hours, cand.follow_up_after_hours + 6.0)
            expires_at = (base_dt + timedelta(hours=expires_hours)).isoformat()

            existing = self.store.one(
                "SELECT * FROM mind_buffer WHERE workspace_id=? AND loop_key=? AND status='pending' ORDER BY rowid DESC LIMIT 1",
                (workspace_id, cand.key),
            )
            if existing:
                new_salience = max(existing["salience"], cand.salience)
                with self.store.connect() as db:
                    db.execute(
                        """UPDATE mind_buffer
                           SET session_id=?,source_message_id=?,topic=?,summary=?,evidence_quote=?,
                               salience=?,earliest_at=?,expires_at=?,updated_at=?,decision_reason=?
                           WHERE id=?""",
                        (
                            session_id, message_id, cand.topic, cand.summary, cand.evidence_quote,
                            new_salience, earliest_at, expires_at, now_iso, "合并更新同类未闭环事项", existing["id"],
                        ),
                    )
                    self.store.log(
                        db, workspace_id, None, "loop_buffered", "合并更新同类未闭环事项",
                        {"id": existing["id"], "summary": existing["summary"]},
                        {"id": existing["id"], "loop_key": cand.key, "summary": cand.summary, "earliest_at": earliest_at},
                        now_iso,
                    )
                opened.append(existing["id"])
                continue

            recent_delivered = self.store.one(
                "SELECT delivered_at FROM mind_buffer WHERE workspace_id=? AND loop_key=? AND status='delivered' ORDER BY rowid DESC LIMIT 1",
                (workspace_id, cand.key),
            )
            if recent_delivered and recent_delivered.get("delivered_at"):
                if 0 <= self._hours_between(now_iso, recent_delivered["delivered_at"]) < 72.0:
                    continue

            item_id = uid()
            with self.store.connect() as db:
                db.execute(
                    """INSERT INTO mind_buffer(
                        id,workspace_id,session_id,source_message_id,loop_key,topic,summary,
                        evidence_quote,kind,salience,status,earliest_at,expires_at,created_at,
                        updated_at,last_checked_at,delivered_at,delivered_session_id,delivered_message_id,decision_reason,thread_key
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL,?,?)""",
                    (
                        item_id, workspace_id, session_id, message_id, cand.key, cand.topic,
                        cand.summary, cand.evidence_quote, "open_loop", cand.salience, "pending",
                        earliest_at, expires_at, now_iso, now_iso, "等待进入成熟时间窗", "",
                    ),
                )
                self.store.log(
                    db, workspace_id, None, "loop_buffered", "记录未闭环事项至思维缓冲区",
                    None, {"id": item_id, "loop_key": cand.key, "summary": cand.summary, "earliest_at": earliest_at}, now_iso,
                )
            opened.append(item_id)
        return opened, resolved, warnings

    def ingest_review_reminders(
        self,
        workspace_id: str,
        verified_reminders: list[tuple],
        *,
        ended_thread_keys: set[str] | None = None,
        at: str | None = None,
        connection=None,
    ) -> tuple[list[str], list[str]]:
        """v0.8.0 后台复盘提议的提醒入队：
        - 时间窗严格按原话消息 created_at 计算；已过期（at > expires_at）直接跳过，绝不补发；
        - 关联事项已完结/取消、或该事项/键曾被用户明确抑制（suppressed）时跳过；
        - 支持在同一 SQLite 事务内连同复盘游标原子提交。
        """
        if not verified_reminders:
            return [], []
        now_iso = at or self.store.now(workspace_id)
        ended_keys = set(ended_thread_keys or ())
        opened: list[str] = []
        resolved: list[str] = []

        def _run(db):
            for rp, src_msg in verified_reminders:
                tkey = (getattr(rp, "thread_key", "") or "").strip()[:100]
                if rp.operation == "resolve":
                    pending_rows = [
                        dict(r)
                        for r in db.execute(
                            "SELECT * FROM mind_buffer WHERE workspace_id=? AND status='pending'",
                            (workspace_id,),
                        ).fetchall()
                    ]
                    for row in pending_rows:
                        if (
                            row["loop_key"] == rp.key
                            or (tkey and row.get("thread_key") == tkey)
                            or _text_overlap(rp.summary, row["summary"]) >= 0.25
                        ):
                            reason = "后台复盘确认该事项已有结果或不再需要提醒，已闭环"
                            db.execute(
                                "UPDATE mind_buffer SET status='resolved', updated_at=?, decision_reason=? WHERE id=?",
                                (now_iso, reason, row["id"]),
                            )
                            self.store.log(
                                db, workspace_id, None, "loop_resolved", reason,
                                {"id": row["id"]}, {"loop_key": row["loop_key"], "thread_key": tkey}, now_iso,
                            )
                            resolved.append(row["id"])
                    continue

                if tkey and tkey in ended_keys:
                    continue
                src_created = src_msg["created_at"]
                base_dt = datetime.fromisoformat(src_created)
                earliest_at = (base_dt + timedelta(hours=rp.follow_up_after_hours)).isoformat()
                expires_hours = max(rp.expires_after_hours, rp.follow_up_after_hours + 6.0)
                expires_at = (base_dt + timedelta(hours=expires_hours)).isoformat()
                # 按原话时刻计算时间窗：后台补建时若已过期，绝不补发！
                if now_iso > expires_at:
                    continue

                # 已被用户明确抑制（如“这事先别问了”）或该源消息已入队/送达则不重复建
                prior_suppressed = db.execute(
                    """SELECT id FROM mind_buffer
                       WHERE workspace_id=? AND status='suppressed'
                         AND (loop_key=? OR source_message_id=? OR (?<>'' AND thread_key=?))
                       LIMIT 1""",
                    (workspace_id, rp.key, src_msg["id"], tkey, tkey),
                ).fetchone()
                if prior_suppressed:
                    continue

                # 若在该原话之后用户已对该事项说“别问了”，后台补建也绝不复活提醒
                later_user_msgs = db.execute(
                    """SELECT content FROM messages
                       WHERE workspace_id=? AND role='user' AND created_at > ?
                       ORDER BY rowid ASC""",
                    (workspace_id, src_created),
                ).fetchall()
                suppressed_by_later_boundary = False
                combined_rp = f"{rp.summary} {rp.evidence_quote} {rp.topic}"
                for lm in later_user_msgs:
                    ltxt = lm["content"] or ""
                    if any(cue in ltxt for cue in BOUNDARY_CUES):
                        if (
                            _text_overlap(ltxt, combined_rp) >= 0.16
                            or _shares_specific_topic(ltxt, combined_rp)
                            or any(dc in ltxt for dc in _DEICTIC_TOPIC_CUES)
                        ):
                            suppressed_by_later_boundary = True
                            break
                if suppressed_by_later_boundary:
                    continue

                existing = db.execute(
                    """SELECT * FROM mind_buffer
                       WHERE workspace_id=? AND status='pending'
                         AND (loop_key=? OR (?<>'' AND thread_key=?))
                       ORDER BY rowid DESC LIMIT 1""",
                    (workspace_id, rp.key, tkey, tkey),
                ).fetchone()
                if existing:
                    new_salience = max(existing["salience"], rp.salience)
                    db.execute(
                        """UPDATE mind_buffer
                           SET session_id=?, source_message_id=?, topic=?, summary=?, evidence_quote=?,
                               salience=?, earliest_at=?, expires_at=?, updated_at=?, decision_reason=?, thread_key=?
                           WHERE id=?""",
                        (
                            src_msg["session_id"], src_msg["id"], rp.topic, rp.summary, rp.evidence_quote,
                            new_salience, earliest_at, expires_at, now_iso, "后台复盘合并更新提醒",
                            tkey or existing["thread_key"], existing["id"],
                        ),
                    )
                    opened.append(existing["id"])
                    continue

                recent_delivered = db.execute(
                    """SELECT delivered_at FROM mind_buffer
                       WHERE workspace_id=? AND status='delivered'
                         AND (loop_key=? OR (?<>'' AND thread_key=?))
                       ORDER BY rowid DESC LIMIT 1""",
                    (workspace_id, rp.key, tkey, tkey),
                ).fetchone()
                if recent_delivered and recent_delivered["delivered_at"]:
                    if 0 <= self._hours_between(now_iso, recent_delivered["delivered_at"]) < 72.0:
                        continue

                item_id = uid()
                db.execute(
                    """INSERT INTO mind_buffer(
                        id,workspace_id,session_id,source_message_id,loop_key,topic,summary,
                        evidence_quote,kind,salience,status,earliest_at,expires_at,created_at,
                        updated_at,last_checked_at,delivered_at,delivered_session_id,delivered_message_id,decision_reason,thread_key
                    ) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL,NULL,NULL,NULL,?,?)""",
                    (
                        item_id, workspace_id, src_msg["session_id"], src_msg["id"], rp.key, rp.topic,
                        rp.summary, rp.evidence_quote, "open_loop", rp.salience, "pending",
                        earliest_at, expires_at, src_created, now_iso, "后台复盘按原话时刻建窗等待", tkey,
                    ),
                )
                self.store.log(
                    db, workspace_id, None, "loop_buffered", "后台复盘为待跟进事项登记提醒（按原话时刻计窗）",
                    None,
                    {"id": item_id, "loop_key": rp.key, "thread_key": tkey, "summary": rp.summary, "earliest_at": earliest_at, "expires_at": expires_at},
                    now_iso,
                )
                opened.append(item_id)

        if connection is not None:
            _run(connection)
        else:
            with self.store.connect() as db:
                _run(db)
        return opened, resolved

    def resolve_for_thread(self, workspace_id: str, thread_key: str, title: str, at: str, *, connection=None) -> list[str]:
        """当某个长期事项已完结或取消时，同步闭环关联的待提醒条目（不影响其他独立事项）。"""
        tkey = (thread_key or "").strip()
        if not tkey and not (title or "").strip():
            return []
        resolved: list[str] = []

        def _run(db):
            pending_rows = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM mind_buffer WHERE workspace_id=? AND status='pending'",
                    (workspace_id,),
                ).fetchall()
            ]
            for row in pending_rows:
                hit = (tkey and row.get("thread_key") == tkey) or (
                    title and _text_overlap(title, f"{row['summary']} {row['evidence_quote']}") >= 0.25
                )
                if hit:
                    reason = "关联长期事项已完结或取消，停止主动提醒"
                    db.execute(
                        "UPDATE mind_buffer SET status='resolved', updated_at=?, decision_reason=? WHERE id=? AND status='pending'",
                        (at, reason, row["id"]),
                    )
                    self.store.log(
                        db, workspace_id, None, "loop_resolved", reason,
                        {"id": row["id"]}, {"loop_key": row["loop_key"], "thread_key": tkey}, at,
                    )
                    resolved.append(row["id"])

        if connection is not None:
            _run(connection)
        else:
            with self.store.connect() as db:
                _run(db)
        return resolved

    def handle_user_message_side_effects(self, workspace_id: str, text: str, at: str, *, connection=None) -> list[str]:
        def _run(db):
            pending = [
                dict(r)
                for r in db.execute(
                    "SELECT * FROM mind_buffer WHERE workspace_id=? AND status='pending'",
                    (workspace_id,),
                ).fetchall()
            ]
            if not pending:
                return []
            resolved_ids: list[str] = []
            has_boundary = any(cue in text for cue in BOUNDARY_CUES)
            has_closure = any(cue in text for cue in CLOSURE_CUES)
            if not has_boundary and not has_closure:
                return []

            matched_any_boundary = False
            for row in pending:
                combined_row = f"{row['summary']} {row['evidence_quote']} {row['topic']}"
                matched = _text_overlap(text, combined_row) >= 0.16 or _shares_specific_topic(text, combined_row)
                if has_boundary and matched:
                    matched_any_boundary = True
                    reason = "用户明确表示暂不想提或设限，已抑制主动提及"
                    db.execute(
                        "UPDATE mind_buffer SET status='suppressed',updated_at=?,decision_reason=? WHERE id=? AND status='pending'",
                        (at, reason, row["id"]),
                    )
                    self.store.log(db, workspace_id, None, "loop_suppressed", reason, {"id": row["id"]}, {"loop_key": row["loop_key"]}, at)
                elif has_closure and matched:
                    reason = "用户已在后续聊天提到进展/结果，自动闭环"
                    db.execute(
                        "UPDATE mind_buffer SET status='resolved',updated_at=?,decision_reason=? WHERE id=? AND status='pending'",
                        (at, reason, row["id"]),
                    )
                    self.store.log(db, workspace_id, None, "loop_resolved", reason, {"id": row["id"]}, {"loop_key": row["loop_key"]}, at)
                    resolved_ids.append(row["id"])

            # “这事先别问了”等指代式边界表达：优先匹配最近一轮上下文指向的待提醒项；若仅剩 1 条待提醒则精准抑制该条（绝不改动事实与长期进展）
            if has_boundary and not matched_any_boundary and any(dc in text for dc in _DEICTIC_TOPIC_CUES):
                targets = []
                if len(pending) == 1:
                    targets = [pending[0]]
                else:
                    recent_rows = db.execute(
                        "SELECT content FROM messages WHERE workspace_id=? ORDER BY rowid DESC LIMIT 6",
                        (workspace_id,),
                    ).fetchall()
                    recent_blob = " ".join((r["content"] or "") for r in recent_rows[1:])
                    if recent_blob:
                        scored = [
                            (_text_overlap(recent_blob, f"{row['summary']} {row['evidence_quote']} {row['topic']}"), row)
                            for row in pending
                        ]
                        scored.sort(key=lambda pair: pair[0], reverse=True)
                        if scored and scored[0][0] >= 0.14:
                            targets = [scored[0][1]]
                for row in targets:
                    reason = "用户明确表示这事先别问了，已抑制主动提及（事实仍保留）"
                    db.execute(
                        "UPDATE mind_buffer SET status='suppressed',updated_at=?,decision_reason=? WHERE id=? AND status='pending'",
                        (at, reason, row["id"]),
                    )
                    self.store.log(db, workspace_id, None, "loop_suppressed", reason, {"id": row["id"]}, {"loop_key": row["loop_key"]}, at)
            return resolved_ids

        if connection is not None:
            return _run(connection)
        with self.store.connect() as db:
            return _run(db)

    def dismiss(self, workspace_id: str, item_id: str) -> dict:
        self.store.workspace(workspace_id)
        row = self.store.one(
            "SELECT * FROM mind_buffer WHERE id=? AND workspace_id=?",
            (item_id, workspace_id),
        )
        if not row:
            raise LookupError("思维缓冲区条目不存在或不属于当前空间。")
        at = self.store.now(workspace_id)
        reason = "用户或研究者手动抑制，不再主动提起"
        with self.store.connect() as db:
            db.execute(
                "UPDATE mind_buffer SET status='suppressed',updated_at=?,decision_reason=? WHERE id=?",
                (at, reason, item_id),
            )
            self.store.log(db, workspace_id, None, "loop_suppressed", reason, {"id": item_id}, {"loop_key": row["loop_key"]}, at)
        updated = self.store.one("SELECT * FROM mind_buffer WHERE id=?", (item_id,))
        return self._annotate(updated, at)

    def evaluate_and_act(
        self,
        workspace_id: str,
        session_id: str | None,
        provider,
        config: dict,
        *,
        manual: bool = False,
        allow_proactive: bool = True,
    ) -> dict:
        workspace = self.store.workspace(workspace_id)
        self.sync_lifecycle(workspace_id)
        at = self.store.now(workspace_id)

        def _no_reply(reason: str, item: dict | None = None, log_event: bool = False) -> dict:
            if log_event:
                with self.store.connect() as db:
                    self.store.log(
                        db, workspace_id, None, "proactive_no_reply", reason,
                        None, {"item_id": item["id"] if item else None, "reason": reason}, at,
                    )
            return {
                "action": "NO_REPLY",
                "reason": reason,
                "message": None,
                "item": self._annotate(item, at) if item else None,
                "buffer": self.list_items(workspace_id),
            }

        if workspace["strategy"] == "none" or not allow_proactive or not config.get("proactive_enabled", True):
            return _no_reply("当前空间关闭了跨会话记忆或已停用主动 Mind Buffer，保持沉默。", log_event=manual)

        last_delivered = self.store.one(
            "SELECT * FROM mind_buffer WHERE workspace_id=? AND status='delivered' ORDER BY delivered_at DESC, rowid DESC LIMIT 1",
            (workspace_id,),
        )
        if last_delivered and last_delivered.get("delivered_at"):
            user_replied = self.store.one(
                "SELECT id FROM messages WHERE workspace_id=? AND role='user' AND created_at > ? LIMIT 1",
                (workspace_id, last_delivered["delivered_at"]),
            )
            if not user_replied:
                return _no_reply("上一条主动消息尚未收到用户回应，保持沉默避免连环打扰。", item=last_delivered, log_event=manual)
            if self._hours_between(at, last_delivered["delivered_at"]) < PROACTIVE_COOLDOWN_HOURS:
                return _no_reply("距离上次主动发起不足 12 小时冷却期，保持沉默。", item=last_delivered, log_event=manual)

        last_user = self.store.one(
            "SELECT * FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid DESC LIMIT 1",
            (workspace_id,),
        )
        if last_user and 0 <= self._hours_between(at, last_user["created_at"]) <= BOUNDARY_COOLDOWN_HOURS:
            if any(cue in last_user["content"] for cue in BOUNDARY_CUES):
                return _no_reply("近期用户表达了暂不打扰或边界意愿，48 小时内保持沉默。", log_event=True)

        due_rows = self.store.rows(
            """SELECT * FROM mind_buffer
               WHERE workspace_id=? AND status='pending' AND earliest_at <= ? AND expires_at >= ? AND salience >= ?
               ORDER BY salience DESC, earliest_at ASC""",
            (workspace_id, at, at, MIN_SALIENT_PROACTIVE),
        )
        if not due_rows:
            return _no_reply("当前没有进入成熟时间窗的未闭环事项，保持沉默。", log_event=manual)

        item = due_rows[0]
        if not manual and item.get("last_checked_at"):
            since_check = self._hours_between(at, item["last_checked_at"])
            if 0 <= since_check < MIN_RECHECK_HOURS:
                return _no_reply("该事项近期刚评估为暂不打扰，避免重复评估。", item=item, log_event=False)

        if session_id:
            self.store.session(workspace_id, session_id)
            target_sid = session_id
        else:
            latest_sess = self.store.one(
                "SELECT id FROM sessions WHERE workspace_id=? ORDER BY rowid DESC LIMIT 1",
                (workspace_id,),
            )
            target_sid = latest_sess["id"] if latest_sess else self.store.create_session(workspace_id)["id"]

        recent_ws_msgs = list(reversed(self.store.rows(
            """SELECT role,content,created_at,session_id FROM messages
               WHERE workspace_id=? AND created_at>? ORDER BY rowid DESC LIMIT 6""",
            (workspace_id, self.store.context_cutoff(workspace_id) or ""),
        )))
        habits = self.store.rows(
            "SELECT content,scope FROM memories WHERE workspace_id=? AND kind='habit' AND status='active' ORDER BY rowid DESC LIMIT 8",
            (workspace_id,),
        )
        elapsed_hours = max(0.0, self._hours_between(at, item["created_at"]))
        decision = provider.decide_proactive(
            workspace_id, uid(), item, recent_ws_msgs, habits, elapsed_hours, config,
        )

        if decision.action != "SPEAK" or not decision.message.strip():
            reason = decision.reason or "门控判定此刻不适合打扰，选择保持 NO_REPLY 沉默。"
            with self.store.connect() as db:
                db.execute(
                    "UPDATE mind_buffer SET last_checked_at=?,decision_reason=?,updated_at=? WHERE id=?",
                    (at, reason, at, item["id"]),
                )
            refreshed = self.store.one("SELECT * FROM mind_buffer WHERE id=?", (item["id"],))
            return _no_reply(reason, item=refreshed, log_event=True)

        msg_id = uid()
        reply_text = decision.message.strip()
        req_key = f"proactive:{item['id']}"
        reason = decision.reason or "未闭环事项进入成熟时间窗，发起一次轻追问。"
        with self.store.connect() as db:
            db.execute(
                "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                (msg_id, workspace_id, target_sid, "assistant", reply_text, at, req_key),
            )
            db.execute(
                """UPDATE mind_buffer
                   SET status='delivered',delivered_at=?,delivered_session_id=?,delivered_message_id=?,
                       last_checked_at=?,decision_reason=?,updated_at=?
                   WHERE id=?""",
                (at, target_sid, msg_id, at, reason, at, item["id"]),
            )
            self.store.log(
                db, workspace_id, None, "proactive_delivered", reason,
                {"id": item["id"], "status": "pending"},
                {"item_id": item["id"], "session_id": target_sid, "message_id": msg_id, "summary": item["summary"]},
                at,
            )
        saved_msg = self.store.one("SELECT * FROM messages WHERE id=?", (msg_id,))
        updated_item = self.store.one("SELECT * FROM mind_buffer WHERE id=?", (item["id"],))
        return {
            "action": "SPEAK",
            "reason": reason,
            "message": saved_msg,
            "item": self._annotate(updated_item, at),
            "buffer": self.list_items(workspace_id),
        }
