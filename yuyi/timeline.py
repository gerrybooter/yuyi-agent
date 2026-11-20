"""近密远疏三层时间轴（Multi-Resolution Chronological Timeline）。

将同一记忆空间内的跨会话对话统一到一条连续时间线上，随时间距离自然降低分辨率：
- 近（0～24 小时）：高密度跨窗原话流水（含“无用闲聊”与相对时间间隔），让 AI 感受刚才经历的画风；
- 中（>24 小时～14 天）：按日缓存的极简画风脚印（每活跃日 1 句，标注话题线头与相处气氛），
  自然淡出逐字细节而保留前几天的画风连续感；
- 远（跨周/跨月）：交由现有记忆生命周期引擎（重要经历、习惯、巩固印象、AI 自身观点与归档回溯）。

所有层级均严格遵守空间隔离与更正/撤回/删卡截断（cutoff_created_at），不编造未发生过的交互。
"""
from __future__ import annotations

from collections import defaultdict
from datetime import datetime
from .store import uid

NEAR_TAIL_HOURS = 24.0
NEAR_TAIL_LIMIT = 20
NEAR_TAIL_EXCHANGE_SCAN = 60
NEAR_TIMELINE_BYTES = 3200

MID_TIMELINE_DAYS = 14
MID_TIMELINE_MAX_DAYS = 10
MID_TIMELINE_BYTES = 1800
MAX_FOOTPRINT_GENERATIONS_PER_TURN = 2

_QUESTION_VIBE_CUES = ("?", "？", "怎么", "为什么", "区别", "是什么", "讲个", "教我", "推荐", "能不能", "会不会")
_VENT_VIBE_CUES = ("累", "烦", "折磨", "焦虑", "压力", "难过", "崩溃", "没睡好", "吐槽", "好困", "头大", "心累")
_OPINION_VIBE_CUES = ("谁更强", "怎么看", "你站谁", "你觉得", "哪个更好", "算不算", "认同")


def _hours_between(later_iso: str, earlier_iso: str) -> float:
    later = datetime.fromisoformat(later_iso)
    earlier = datetime.fromisoformat(earlier_iso)
    if (later.tzinfo is None) != (earlier.tzinfo is None):
        later = later.replace(tzinfo=None)
        earlier = earlier.replace(tzinfo=None)
    return (later - earlier).total_seconds() / 3600.0


def relative_time_label(created_at_iso: str | None, now_iso: str | None) -> str:
    if not created_at_iso or not now_iso:
        return ""
    try:
        hours = max(0.0, _hours_between(now_iso, created_at_iso))
    except ValueError:
        return ""
    minutes = int(round(hours * 60))
    if minutes < 5:
        return "刚才"
    if minutes < 60:
        return f"{minutes}分钟前"
    if hours < 24.0:
        return f"{max(1, int(hours))}小时前"
    days = max(1, int(round(hours / 24.0)))
    return f"{days}天前"


def _clip_line(text: str, limit: int) -> str:
    compact = " ".join((text or "").split())
    if len(compact) <= limit:
        return compact
    return compact[: max(1, limit - 1)].rstrip() + "…"


def format_near_timeline(
    messages: list[dict],
    now_iso: str | None = None,
    budget: int = NEAR_TIMELINE_BYTES,
) -> str:
    """按时间顺序（旧 -> 新）格式化近 24 小时跨窗原话流水，优先保最新记录不超字节预算。"""
    if not messages:
        return ""
    rendered: list[str] = []
    for m in messages:
        role_label = "用户" if m.get("role") == "user" else "余忆"
        char_cap = 240 if m.get("role") == "user" else 160
        snippet = _clip_line(m.get("content", ""), char_cap)
        if not snippet:
            continue
        rel = relative_time_label(m.get("created_at"), now_iso)
        prefix = f"[{rel}] " if rel else ""
        rendered.append(f"{prefix}{role_label}：{snippet}")

    selected_rev: list[str] = []
    used = 0
    for line in reversed(rendered):
        size = len((line + "\n").encode("utf-8"))
        if selected_rev and used + size > budget:
            break
        if size > budget:
            continue
        selected_rev.append(line)
        used += size
    return "\n".join(reversed(selected_rev))


def format_mid_timeline(
    footprints: list[dict],
    now_iso: str | None = None,
    budget: int = MID_TIMELINE_BYTES,
) -> str:
    """按时间顺序（旧 -> 新）格式化 1–14 天前的每日画风脚印，优先保较近日期。"""
    if not footprints:
        return ""
    rendered: list[str] = []
    for fp in footprints:
        day_key = str(fp.get("day_key", ""))
        short_day = day_key[5:] if len(day_key) >= 10 else day_key
        rel = relative_time_label(fp.get("last_message_at"), now_iso)
        vibe = (fp.get("vibe") or "").strip()
        head_parts = [part for part in (rel, short_day, vibe) if part]
        head = " · ".join(head_parts)
        summary = _clip_line(fp.get("summary", ""), 180)
        if not summary:
            continue
        rendered.append(f"- [{head}] {summary}" if head else f"- {summary}")

    selected_rev: list[str] = []
    used = 0
    for line in reversed(rendered):
        size = len((line + "\n").encode("utf-8"))
        if selected_rev and used + size > budget:
            break
        if size > budget:
            continue
        selected_rev.append(line)
        used += size
    return "\n".join(reversed(selected_rev))


def rule_day_footprint(day_key: str, messages: list[dict]) -> tuple[str, str]:
    """零幻觉、确定性的每日画风脚印生成器（用于 demo 模式与 API 降级兜底）。"""
    user_msgs = [_clip_line(m.get("content", ""), 28) for m in messages if m.get("role") == "user"]
    user_msgs = [u for u in user_msgs if u]
    if not user_msgs:
        return "简短互动", f"共记录 {len(messages)} 条消息。"

    q_cnt = sum(any(cue in u for cue in _QUESTION_VIBE_CUES) for u in user_msgs)
    v_cnt = sum(any(cue in u for cue in _VENT_VIBE_CUES) for u in user_msgs)
    o_cnt = sum(any(cue in u for cue in _OPINION_VIBE_CUES) for u in user_msgs)

    labels: list[str] = []
    if q_cnt >= 2 or (q_cnt >= 1 and len(user_msgs) <= 2):
        labels.append("杂题问答")
    if v_cnt >= 1:
        labels.append("日常吐槽")
    if o_cnt >= 1:
        labels.append("观点闲聊")
    if not labels:
        labels.append("日常闲聊")
    vibe = "+".join(labels[:2])

    unique_samples: list[str] = []
    for snippet in user_msgs:
        if snippet not in unique_samples:
            unique_samples.append(snippet)
        if len(unique_samples) >= 3:
            break
    quoted = "、".join(f"「{s}」" for s in unique_samples)
    turns = len(user_msgs)
    extra = "等" if len(user_msgs) > len(unique_samples) else ""
    summary = f"聊了 {turns} 轮，提到 {quoted}{extra}。"
    return vibe[:32], summary[:200]


class TimelineEngine:
    """管理同一记忆空间内的近窗连续流水与中期每日画风脚印。"""

    def __init__(self, store):
        self.store = store

    def near_cross_session_messages(
        self,
        workspace_id: str,
        current_session_id: str,
        now_iso: str,
        *,
        cutoff_created_at: str | None = None,
        question_key: str = "",
        related_finder=None,
        limit: int = NEAR_TAIL_LIMIT,
        max_age_hours: float = NEAR_TAIL_HOURS,
    ) -> list[dict]:
        """拉取过去 24 小时内其他窗口的跨会话流水，保持严格时间顺序并兼容复问回溯。"""
        scan_cap = NEAR_TAIL_EXCHANGE_SCAN if question_key else max(limit, 24)
        history = self.store.recent_cross_session_messages(
            workspace_id,
            current_session_id,
            now_iso,
            cutoff_created_at=cutoff_created_at,
            max_age_hours=max_age_hours,
            limit=scan_cap,
            scan_limit=max(80, scan_cap),
        )
        if not history:
            return []
        usual_tail = history[-limit:] if limit > 0 else []
        exchange = related_finder(history, question_key) if (question_key and related_finder) else []
        excerpt_ids = {m["id"] for m in usual_tail + exchange}
        return [m for m in history if m["id"] in excerpt_ids]

    def _mid_window_messages_by_day(
        self,
        workspace_id: str,
        now_iso: str,
        cutoff_created_at: str | None = None,
    ) -> list[tuple[str, list[dict]]]:
        """按日期分组拉取 (24 小时, 14 天] 时间窗内且晚于截断时间的真实对话消息。"""
        rows = self.store.rows(
            "SELECT id, session_id, role, content, created_at FROM messages WHERE workspace_id=? ORDER BY rowid ASC",
            (workspace_id,),
        )
        grouped: dict[str, list[dict]] = defaultdict(list)
        max_hours = MID_TIMELINE_DAYS * 24.0
        for row in rows:
            if cutoff_created_at and row["created_at"] <= cutoff_created_at:
                continue
            try:
                age_hours = _hours_between(now_iso, row["created_at"])
            except ValueError:
                continue
            if NEAR_TAIL_HOURS < age_hours <= max_hours:
                day_key = row["created_at"][:10]
                grouped[day_key].append(row)
        sorted_days = sorted(grouped.items(), key=lambda item: item[0])
        return sorted_days[-MID_TIMELINE_MAX_DAYS:]

    def collect_mid_term_footprints(
        self,
        workspace_id: str,
        request_id: str,
        now_iso: str,
        provider,
        config: dict,
        *,
        cutoff_created_at: str | None = None,
    ) -> tuple[list[dict], list[str]]:
        """获取 1–14 天前的每日画风脚印；按需增量生成并缓存，单轮最多触发 2 次模型压缩。"""
        day_buckets = self._mid_window_messages_by_day(workspace_id, now_iso, cutoff_created_at=cutoff_created_at)
        if not day_buckets:
            return [], []

        cached_rows = {
            row["day_key"]: row
            for row in self.store.rows(
                "SELECT * FROM timeline_footprints WHERE workspace_id=?",
                (workspace_id,),
            )
        }
        footprints: list[dict] = []
        warnings: list[str] = []
        generated_via_api = 0
        is_api = config.get("provider") == "api"

        for day_key, day_msgs in day_buckets:
            last_msg = day_msgs[-1]
            cached = cached_rows.get(day_key)
            cache_fresh = (
                cached is not None
                and cached["last_message_id"] == last_msg["id"]
                and int(cached["message_count"]) == len(day_msgs)
                and (not cutoff_created_at or cached["updated_at"] > cutoff_created_at)
            )
            if cache_fresh and (not is_api or cached["source_kind"] == "api" or generated_via_api >= MAX_FOOTPRINT_GENERATIONS_PER_TURN):
                footprints.append(cached)
                continue

            vibe, summary, source_kind = "", "", "rule"
            if is_api and provider is not None and generated_via_api < MAX_FOOTPRINT_GENERATIONS_PER_TURN:
                try:
                    fp_item = provider.summarize_day_footprint(workspace_id, request_id, day_key, day_msgs, config)
                    vibe = (fp_item.vibe or "日常闲聊").strip()[:32]
                    summary = fp_item.summary.strip()[:220]
                    source_kind = "api"
                    generated_via_api += 1
                except Exception as exc:
                    warnings.append(f"中期时间轴脚印({day_key})生成降级为规则摘要：{exc}")
            if not summary:
                vibe, summary = rule_day_footprint(day_key, day_msgs)
                source_kind = "rule"

            fp_id = cached["id"] if cached else uid()
            with self.store.connect() as db:
                db.execute(
                    """INSERT INTO timeline_footprints(
                        id, workspace_id, day_key, summary, vibe, message_count,
                        last_message_id, last_message_at, source_kind, updated_at
                    ) VALUES(?,?,?,?,?,?,?,?,?,?)
                    ON CONFLICT(workspace_id, day_key) DO UPDATE SET
                        summary=excluded.summary,
                        vibe=excluded.vibe,
                        message_count=excluded.message_count,
                        last_message_id=excluded.last_message_id,
                        last_message_at=excluded.last_message_at,
                        source_kind=excluded.source_kind,
                        updated_at=excluded.updated_at""",
                    (
                        fp_id, workspace_id, day_key, summary, vibe, len(day_msgs),
                        last_msg["id"], last_msg["created_at"], source_kind, now_iso,
                    ),
                )
            saved = self.store.one(
                "SELECT * FROM timeline_footprints WHERE workspace_id=? AND day_key=?",
                (workspace_id, day_key),
            )
            if saved:
                footprints.append(saved)

        return footprints, warnings

    def list_footprints(self, workspace_id: str, cutoff_created_at: str | None = None) -> list[dict]:
        """只读列出当前空间有效时间窗（1–14 天）内已生成的每日脚印。"""
        self.store.workspace(workspace_id)
        now_iso = self.store.now(workspace_id)
        rows = self.store.rows(
            "SELECT * FROM timeline_footprints WHERE workspace_id=? ORDER BY day_key ASC",
            (workspace_id,),
        )
        max_hours = MID_TIMELINE_DAYS * 24.0
        result = []
        for row in rows:
            if cutoff_created_at and (row["last_message_at"] <= cutoff_created_at or row["updated_at"] <= cutoff_created_at):
                continue
            try:
                age_hours = _hours_between(now_iso, row["last_message_at"])
            except ValueError:
                continue
            if NEAR_TAIL_HOURS < age_hours <= max_hours:
                item = dict(row)
                item["relative_time"] = relative_time_label(row["last_message_at"], now_iso)
                result.append(item)
        return result[-MID_TIMELINE_MAX_DAYS:]
