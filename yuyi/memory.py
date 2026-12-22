"""候选生命周期策略 v0.2：来源去重、按实际间隔淡化、试探性习惯演化、独立事件强化、累积巩固与显式归档回溯。

这不是 MemoryBank/MemoryOS/RecMem 的完整复现。核心参数集中在本模块顶部，便于解释、调参与消融。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime
from collections import Counter, defaultdict
from .store import uid, dumps

ARCHIVE_THRESHOLD = 0.18
EPISODE_FULL_ADMISSION_STRENGTH = 0.45
CONTEXT_BYTES = 6000  # 各组相同的 UTF-8 上限；不是精确 token 数。
TENTATIVE_HABIT_STRENGTH = 0.38  # 软性互动纠偏的初始保持值（低于常规记忆，未再印证则较快淡出）
TENTATIVE_HABIT_HALF_LIFE_DAYS = 5.0  # 试探性习惯初始半衰期（约 6 天后跌破 0.18 归档）
CONFIRMED_HABIT_MIN_STRENGTH = 0.72  # 跨事件二次印证后升级的最小基准强度
CONFIRMED_HABIT_MIN_HALF_LIFE_DAYS = 30.0  # 跨事件二次印证后升级的最小半衰期（约两个月）
INDEPENDENT_GAP_HOURS = 12.0  # 自动判定独立新事件的最小时间间隔（同会话内）
CONSOLIDATION_THRESHOLD = 3  # 同一具体主题累积多少次独立经历后触发印象巩固
SESSION_RECALL_COOLDOWN_TURNS = 3  # 同会话内连续若干轮不重复推送同一条非习惯记忆（DuduLove Recall Ledger）
SESSION_RECALL_COOLDOWN_HOURS = 2.0  # 超过该间隔视为新聊天段，自动解冻会话冷却
MAX_ACTIVE_AGENT_STANCES = 12  # AI 自身连续记忆活跃上限（Ombre-Brain 稀缺即结构）
AGENT_STANCE_INITIAL_STRENGTH = 0.56
AGENT_STANCE_HALF_LIFE_DAYS = 21.0
BACKFLOW_OVERLAP_THRESHOLD = 0.65  # 二元组重合度阈值，拦截被撤回/删除/更正的旧内容回流
NEGATION_POLARITY_CUES = ("不喜欢", "不爱", "不再", "不喝", "戒掉", "戒了", "讨厌")
STANCE_FILLER_BIGRAMS = frozenset({
    "余忆", "我觉", "觉得", "认为", "什么", "怎么", "时候", "还是", "其实", "可以",
    "没有", "不是", "是的", "真的", "一个", "这个", "那个", "不过", "但是", "所以",
    "如果", "因为", "就是", "自己", "现在", "后来", "之前", "上次", "昨天", "今天",
})

TEMPORARY_HABIT_RE = re.compile(r"(?:今天|今晚|这次|这回|刚才|这一轮|这会儿|暂时|现在)\s*(?:先|就先|别|不要|不用)")
EXPLICIT_HABIT_CUES = ("以后", "下次", "通常", "每次", "一直", "平时", "希望你", "我喜欢你", "我不喜欢你", "别总是", "不要总是")
RETELLING_CUES = ("还是那次", "上次那次", "之前那次", "同一次", "复述")
RECENT_DIALOGUE_RECALL_CUES = (
    "问了什么", "问了你什么", "聊了什么", "聊到哪", "说了什么", "上一句是什么", "上一轮说了啥",
)
EXPLICIT_RECALL_CUES = (
    "还记得", "记不记得", "你记得", "记得吗", "之前说过", "以前说过", "上次说",
    "之前提过", "以前提过", "上次提过", "上次那家", "我之前跟你说",
    "问过",
    "remember", "do you recall", "did i mention", "did i tell you", "what did i say",
    "what did i ask", "earlier i said", "last time i",
    "覚えてる", "覚えている", "覚えてます", "前に話した", "前に言った", "さっき聞", "さっき話",
) + RECENT_DIALOGUE_RECALL_CUES

TOPICS = {
    "工作": ["上班", "下班", "打工", "面试", "工作", "主管", "公司", "同事", "入职", "offer", "应聘", "辞职", "实习", "团队", "报到", "加班", "职场", "interview", "work", "job", "intern", "company", "team", "面接", "仕事", "インターン"],
    "学习": ["考试", "成绩", "复习", "论文", "毕设", "开题", "答辩", "学校", "录取", "大学", "研究", "修士", "实验室", "导师", "exam", "thesis", "paper", "research", "lab", "university", "admission", "study", "試験", "論文", "研究", "研究室", "合格"],
    "饮食": ["午饭", "晚饭", "早餐", "吃饭", "做饭", "外卖", "堂食", "线下店", "餐厅", "食堂", "白切鸡", "咖啡", "喝茶", "饮料", "喜欢喝", "奶茶", "夜宵", "快餐", "lunch", "dinner", "breakfast", "food", "meal", "chicken", "coffee", "tea", "delivery", "restaurant", "昼ごはん", "夕飯", "食事", "コーヒー", "デリバリー"],
    "生活": ["午饭", "晚饭", "吃饭", "做饭", "咖啡", "喝茶", "饮料", "喜欢喝", "租房", "搬家", "熬夜", "失眠", "感冒", "运动", "通勤", "sleep", "commute", "exercise", "weekend", "home", "睡眠", "運動", "通勤"],
    "情绪": ["焦虑", "紧张", "难过", "烦", "压力", "吐槽", "倾诉", "安慰", "害怕", "开心", "心烦", "烦躁", "疲惫", "委屈", "迷茫", "stressed", "stress", "anxious", "nervous", "tired", "vent", "happy", "upset", "不安", "緊張", "疲れ", "うれしい", "しんどい"],
    "交流": ["建议", "分析", "听我", "倾听", "回复", "聊天", "说话", "陪我", "说教", "大道理", "清单", "简短", "啰嗦", "头大", "advice", "listen", "reply", "chat", "bullet", "list", "アドバイス", "聞いて", "返信"],
    "兴趣": ["游戏", "电影", "小说", "动漫", "动画", "音乐", "旅行", "演出", "摄影", "game", "movie", "anime", "music", "travel", "photo", "color", "orange", "red", "ゲーム", "映画", "アニメ", "音楽", "旅行"],
}


def topic_tags(text):
    lowered = text.lower()
    return [topic for topic, words in TOPICS.items() if any(word in lowered for word in words)]


def normalized(text):
    return re.sub(r"[\W_]+", "", text.lower())


def _bigram_overlap(text_a: str, text_b: str) -> float:
    """基于二元字符的对称重合度（Dice），用于防回流与观点改动判定。"""
    na, nb = normalized(text_a), normalized(text_b)
    if not na or not nb:
        return 0.0
    if len(na) < 2 or len(nb) < 2:
        return 1.0 if na == nb else 0.0
    ga = {na[i : i + 2] for i in range(len(na) - 1)}
    gb = {nb[i : i + 2] for i in range(len(nb) - 1)}
    return (2.0 * len(ga & gb)) / (len(ga) + len(gb))


def _negation_signature(text: str) -> tuple[str, ...]:
    norm = normalized(text)
    return tuple(cue for cue in NEGATION_POLARITY_CUES if cue in norm)


def is_explicit_recall_query(query: str) -> bool:
    lowered = (query or "").lower()
    return any(cue in lowered for cue in EXPLICIT_RECALL_CUES)


def is_temporary_habit_request(text: str) -> bool:
    """区分‘今天别急着给建议’（限定当次的请求）与‘今天好烦，你一上来列建议我头大’（针对沟通方式的普遍反馈）。"""
    return bool(TEMPORARY_HABIT_RE.search(text)) and not any(cue in text for cue in EXPLICIT_HABIT_CUES)


def cosine_similarity(vec_a, vec_b) -> float:
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm = math.sqrt(sum(a * a for a in vec_a) * sum(b * b for b in vec_b))
    return max(0.0, min(1.0, dot / norm)) if norm else 0.0


def strength(memory, at):
    elapsed = max(0, (datetime.fromisoformat(at) - datetime.fromisoformat(memory["strength_at"])).total_seconds() / 86400)
    return memory["base_strength"] * 2 ** (-elapsed / memory["half_life_days"])


def episode_admission_probability(retention: float) -> float:
    """归档线处为 0，达到完整准入强度时为 1，中间线性插值。"""
    fade_range = EPISODE_FULL_ADMISSION_STRENGTH - ARCHIVE_THRESHOLD
    return min(1.0, max(0.0, (retention - ARCHIVE_THRESHOLD) / fade_range))


def episode_admission_draw(seed: str, memory: dict) -> float:
    """由回复与记忆内容决定抽样值，可重试，也可在重建的实验库里复现。"""
    identity = dumps([seed, memory["memory_key"], memory["content"]])
    digest = hashlib.sha256(identity.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") / (1 << 32)


VECTOR_COSINE_FLOOR = 0.46  # 稠密向量余弦死区下限（依据 bge-m3 实测：中文无关句多落在 0.38–0.46，真实相关句多 >= 0.52）


def relevance(query, memory, query_embedding=None):
    q = normalized(query)
    qgrams = Counter(q[i:i+2] for i in range(len(q)-1))

    def _bigram_cos(text_val: str) -> float:
        norm_val = normalized(text_val)
        mgrams = Counter(norm_val[i:i+2] for i in range(len(norm_val)-1))
        denom = math.sqrt(sum(v*v for v in qgrams.values()) * sum(v*v for v in mgrams.values()))
        return sum(value*mgrams.get(key, 0) for key, value in qgrams.items()) / denom if denom else 0.0

    merged_text = memory["content"] + (" " + memory.get("interaction_note", "") if memory.get("interaction_note") else "")
    lexical = max(_bigram_cos(memory["content"]), _bigram_cos(merged_text))
    merged_grams = {normalized(merged_text)[i:i+2] for i in range(max(0, len(normalized(merged_text))-1))}
    meaningful_shared = len((set(qgrams) & merged_grams) - STANCE_FILLER_BIGRAMS)
    meaningful_ratio = meaningful_shared / max(1, min(len(qgrams), len(merged_grams))) if qgrams and merged_grams else 0.0
    qtags = set(topic_tags(query))
    mtags = set(memory.get("topics", [])) | set(topic_tags(memory.get("scope", "")))
    has_vector = bool(query_embedding and memory.get("embedding"))
    if has_vector:
        # 接入向量模型时由语义向量主导（辅以专有名词字面加分），不再使用宽泛大类词表硬加分。
        semantic = cosine_similarity(query_embedding, memory["embedding"])
        semantic_adj = max(0.0, (semantic - VECTOR_COSINE_FLOOR) / (1.0 - VECTOR_COSINE_FLOOR))
        combined = min(1.0, max(semantic_adj, 0.85 * semantic_adj + 0.30 * lexical))
    else:
        # 无向量时的离线/本地词表兜底路径；共享“难过/紧张”不足以证明是同一话题。
        specific_q = qtags - {"情绪", "交流"}
        specific_m = mtags - {"情绪", "交流"}
        topical = len(specific_q & specific_m) / max(1, len(specific_q)) if specific_q else 0.0
        combined = min(1.0, 0.65 * lexical + 0.35 * topical)
    # 交流方式只有在适用场景才生效，避免每轮都注入同一条习惯。
    if memory["kind"] == "habit":
        if memory.get("scope") in {"general", "全局", "所有交流"}:
            return max(0.5, combined)
        if "情绪" in qtags and ("情绪" in mtags or "交流" in mtags):
            return max(0.7, combined)
    if not has_vector:
        specific_q = qtags - {"情绪", "交流"}
        specific_m = mtags - {"情绪", "交流"}
        # 无向量时，巩固出的印象在命中同一具体生活主题时优先参与隐式背景。
        if memory["kind"] == "impression" and specific_q and (specific_q & specific_m):
            return max(0.48, combined)
        # 无向量时，AI 自身连续记忆在命中实词实体或具体生活主题时保留足够召回分。
        if memory["kind"] == "agent_stance" and (
            lexical >= 0.08
            or (meaningful_shared >= 2 and meaningful_ratio >= 0.07)
            or (specific_q and (specific_q & specific_m))
        ):
            return max(0.28, combined)
    elif memory["kind"] == "agent_stance" and (lexical >= 0.12 or (meaningful_shared >= 2 and meaningful_ratio >= 0.10)):
        return max(0.28, combined)
    return combined


def pack(records, budget=CONTEXT_BYTES):
    """只装完整记录，不截断某条事实。预算含包装符号。"""
    selected, lines = [], []
    for record in records:
        line = dumps({"id": record["id"], "kind": record["kind"], "content": record["content"],
                      "emotion": record["emotion"], "scope": record["scope"],
                      "interaction_note": record.get("interaction_note", ""),
                      "event_time": record["event_time"],
                      "recalled_from_archive": bool(record.get("recalled_from_archive"))})
        if len(("\n".join(lines + [line])).encode("utf-8")) <= budget:
            lines.append(line)
            selected.append(record)
    return "\n".join(lines), selected


def format_memory_for_reply(records, budget=CONTEXT_BYTES) -> str:
    """将选定记忆拆分为隐式相处分寸、过往经历事实与余忆自身看法轨迹，严格受同一字节预算约束。"""
    if not records:
        return ""
    implicit_Header = "[隐式相处分寸与牵挂｜仅用于调整回应语气与态度，严禁向用户逐字背诵]"
    explicit_Header = "[可参考的过往经历与事实｜仅在话题自然契合或用户主动追问时轻巧呼应，切勿强行翻旧账]"
    stance_Header = "[余忆自己过往表达过的看法与变化｜仅作自身连贯性参考，有新理由可以继续调整]"
    implicit_lines, explicit_lines, stance_lines = [], [], []
    for rec in records:
        if rec["kind"] in {"habit", "impression"}:
            tag = "相处默契" if rec["kind"] == "habit" else "日常牵挂"
            scope = f"（适用：{rec['scope']}）" if rec.get("scope") else ""
            implicit_lines.append(f"- [{tag}]{scope} {rec['content']}")
        elif rec["kind"] == "agent_stance":
            note = f"｜变化轨迹：{rec['interaction_note']}" if rec.get("interaction_note") else ""
            stance_lines.append(f"- {rec['content']}{note}")
        else:
            meta = []
            if rec.get("recalled_from_archive"):
                meta.append("归档回溯")
            if rec.get("event_time"):
                meta.append(f"时间：{rec['event_time']}")
            if rec.get("emotion"):
                meta.append(f"当时情绪：{rec['emotion']}")
            prefix = f"（{'；'.join(meta)}）" if meta else ""
            note = f"｜当时互动：{rec['interaction_note']}" if rec.get("interaction_note") else ""
            explicit_lines.append(f"- {prefix}{rec['content']}{note}")
    sections = []
    if implicit_lines:
        sections.append((implicit_Header, implicit_lines))
    if explicit_lines:
        sections.append((explicit_Header, explicit_lines))
    if stance_lines:
        sections.append((stance_Header, stance_lines))
    built_blocks = []
    for header, items in sections:
        kept = []
        for item in items:
            candidate_blocks = [*built_blocks, "\n".join([header, *kept, item])]
            if len("\n\n".join(candidate_blocks).encode("utf-8")) <= budget:
                kept.append(item)
        if kept:
            built_blocks.append("\n".join([header, *kept]))
    return "\n\n".join(built_blocks)


class MemoryEngine:
    def __init__(self, store):
        self.store = store

    def _hydrate(self, row, now_iso):
        row["topics"] = json.loads(row["topics"])
        row["embedding"] = json.loads(row["embedding_json"]) if row.get("embedding_json") else None
        row.pop("embedding_json", None)
        row["strength"] = round(strength(row, now_iso), 4)
        return row

    def get(self, workspace_id, memory_id):
        row = self.store.one("SELECT * FROM memories WHERE workspace_id=? AND id=?", (workspace_id, memory_id))
        if not row:
            raise LookupError("这条记忆不属于当前空间，或已删除。")
        return self._hydrate(row, self.store.now(workspace_id))

    def list(self, workspace_id):
        self.store.workspace(workspace_id)
        now_iso = self.store.now(workspace_id)
        rows = self.store.rows("SELECT * FROM memories WHERE workspace_id=? ORDER BY created_at DESC,rowid DESC", (workspace_id,))
        return [self._hydrate(row, now_iso) for row in rows]

    def ingest(self, workspace_id, message_id, candidates, auto_confirm=False, embeddings=None):
        message = self.store.one("SELECT * FROM messages WHERE id=? AND workspace_id=? AND role='user'", (message_id, workspace_id))
        if not message:
            raise ValueError("记忆只能关联当前空间的用户原文。")
        changed, rejected = [], []
        at = self.store.now(workspace_id)
        for idx, candidate in enumerate(candidates):
            embedding_vec = embeddings[idx] if embeddings and idx < len(embeddings) else None
            # 精确引文是最低来源门槛，不等于内容已经完成语义事实校验。
            if candidate.evidence_quote.strip() not in message["content"]:
                rejected.append("抽取引文不在用户原文中，已拒绝写入。")
                continue
            habit_mode = ""
            if candidate.kind == "habit":
                if any(word in message["content"] for word in EXPLICIT_HABIT_CUES):
                    habit_mode = "explicit"
                elif is_temporary_habit_request(message["content"]):
                    rejected.append("当前表达限定为本次临时状态，本次不建立长期交流习惯。")
                    continue
                else:
                    habit_mode = "tentative"
            if candidate.event_time and candidate.event_time not in message["content"]:
                candidate = candidate.model_copy(update={"event_time": None})
            if candidate.operation == "add":
                blocked = self.is_rejected_backflow(workspace_id, candidate.kind, candidate.key, candidate.content)
                if blocked:
                    msg = f"命中拒绝防回流账本（与已否决记忆「{blocked['content_preview'][:30]}」高度重合），已拦截写入。"
                    rejected.append(msg)
                    with self.store.connect() as db:
                        self.store.log(
                            db, workspace_id, None, "backflow_blocked", msg,
                            {"candidate_kind": candidate.kind, "candidate_key": candidate.key, "candidate_content": candidate.content[:120]},
                            {"rejection_id": blocked["id"]}, at,
                        )
                    continue
            new_source_id = None
            is_existing = False
            with self.store.connect() as db:
                if candidate.operation in {"correct", "retract"}:
                    target = db.execute("SELECT * FROM memories WHERE id=? AND workspace_id=?", (candidate.target_id, workspace_id)).fetchone()
                    if not target:
                        rejected.append("更正目标不存在于当前空间，已拒绝操作。")
                        continue
                    # 重试不得再创建一份替代记录。
                    already = db.execute("SELECT m.id FROM memories m JOIN memory_sources s ON s.memory_id=m.id WHERE m.workspace_id=? AND m.supersedes=? AND s.message_id=?", (workspace_id, candidate.target_id, message_id)).fetchone()
                    if already:
                        changed.append(already["id"])
                        continue
                    status = "retracted" if candidate.operation == "retract" else "superseded"
                    db.execute("UPDATE memories SET status=?,updated_at=? WHERE id=?", (status, at, candidate.target_id))
                    self.store.log(db, workspace_id, candidate.target_id, status, "用户明确更正或撤回", dict(target), {"status": status, "source_message_id": message_id}, at)
                    self.record_rejection(db, workspace_id, dict(target), f"用户明确{status}旧记忆", at)
                    if status == "retracted":
                        db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                        changed.append(candidate.target_id)
                        continue
                existing = db.execute("SELECT * FROM memories WHERE workspace_id=? AND kind=? AND memory_key=? AND status IN ('active','archived') ORDER BY rowid DESC LIMIT 1", (workspace_id, candidate.kind, candidate.key)).fetchone() if candidate.operation == "add" else None
                if existing:
                    is_existing = True
                    memory_id = existing["id"]
                    new_source_id = uid()
                    # 同一消息、同一经历的复述只关联来源，不自动强化。
                    added = db.execute("INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,NULL,0)", (new_source_id, memory_id, message_id, candidate.evidence_quote)).rowcount
                    if added:
                        self.store.log(db, workspace_id, memory_id, "source_linked", "补充来源；待检查是否为独立新事件", None, {"message_id": message_id}, at)
                else:
                    memory_id = uid()
                    new_source_id = uid()
                    if candidate.kind == "habit" and habit_mode == "tentative":
                        initial = TENTATIVE_HABIT_STRENGTH
                        half_life = TENTATIVE_HABIT_HALF_LIFE_DAYS
                        reason = "从非一次性互动反馈建立试探性沟通习惯（短期未再印证将自动淡出）"
                    else:
                        initial = 0.35 + 0.65 * candidate.importance
                        half_life = 3 + 27 * candidate.importance
                        reason = "从有原文引文的用户陈述建立候选记忆"
                    emb_json = dumps(embedding_vec) if embedding_vec else None
                    db.execute("""INSERT INTO memories(
                        id,workspace_id,kind,memory_key,content,topics,emotion,scope,interaction_note,habit_mode,
                        consolidated,embedding_json,importance,confidence,event_time,base_strength,half_life_days,
                        strength_at,created_at,updated_at,supersedes)
                        VALUES(?,?,?,?,?,?,?,?,?,?,0,?,?,?,?,?,?,?,?,?,?)""",
                        (memory_id, workspace_id, candidate.kind, candidate.key, candidate.content,
                         dumps(candidate.topics[:8]), candidate.emotion, candidate.scope, candidate.interaction_note,
                         habit_mode, emb_json, candidate.importance, candidate.confidence, candidate.event_time,
                         initial, half_life, at, at, at, candidate.target_id if candidate.operation == "correct" else None))
                    db.execute("INSERT INTO memory_sources VALUES(?,?,?,?,NULL,0)", (new_source_id, memory_id, message_id, candidate.evidence_quote))
                    self.store.log(db, workspace_id, memory_id, "created", reason, None, {"content": candidate.content, "strength": initial, "half_life_days": half_life, "habit_mode": habit_mode}, at)
                db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                changed.append(memory_id)
            if auto_confirm and is_existing and not candidate.is_retelling and not any(cue in message["content"] for cue in RETELLING_CUES):
                self._auto_confirm_if_independent(workspace_id, memory_id, message)
        return changed, rejected

    def _auto_confirm_if_independent(self, workspace_id, memory_id, new_message):
        sources = self.store.rows("""
            SELECT s.id, s.independent, s.event_id, m.session_id, m.created_at
            FROM memory_sources s JOIN messages m ON m.id = s.message_id
            WHERE s.memory_id=? AND m.workspace_id=? ORDER BY m.rowid ASC
        """, (memory_id, workspace_id))
        if len(sources) < 2:
            return
        # 若首条来源尚未建立事件锚点，先为其建立初始锚点（首条确认不增加强度）。
        if not any(s["independent"] for s in sources):
            first = sources[0]
            self.confirm_evidence(workspace_id, memory_id, first["id"], f"auto:{first['session_id'][:8]}:{first['created_at'][:10]}")
            sources = self.store.rows("""
                SELECT s.id, s.independent, s.event_id, m.session_id, m.created_at
                FROM memory_sources s JOIN messages m ON m.id = s.message_id
                WHERE s.memory_id=? AND m.workspace_id=? ORDER BY m.rowid ASC
            """, (memory_id, workspace_id))
        confirmed = [s for s in sources if s["independent"]]
        target = next((s for s in reversed(sources) if not s["independent"]), None)
        if not confirmed or not target:
            return
        last_ind = confirmed[-1]
        elapsed_hours = (datetime.fromisoformat(new_message["created_at"]) - datetime.fromisoformat(last_ind["created_at"])).total_seconds() / 3600
        # 会话窗口只是 UI 分栏，不作为独立事件依据；仅按真实时间间隔（>=12h）判定独立再提及。
        if elapsed_hours >= INDEPENDENT_GAP_HOURS:
            self.confirm_evidence(workspace_id, memory_id, target["id"], f"auto:{new_message['created_at'][:13]}:{target['id'][:8]}")

    def find_consolidation_candidates(self, workspace_id, threshold=CONSOLIDATION_THRESHOLD):
        """检查是否有具体主题累积了足够多的独立未巩固情景。返回 [(topic, episodes), ...]。"""
        rows = self.store.rows("""
            SELECT m.*, msg.session_id AS source_session_id, msg.created_at AS source_created_at
            FROM memories m
            JOIN memory_sources s ON s.memory_id = m.id
            JOIN messages msg ON msg.id = s.message_id
            WHERE m.workspace_id=? AND m.kind='episode' AND m.consolidated=0
              AND m.status IN ('active','archived')
            ORDER BY m.created_at ASC, m.rowid ASC
        """, (workspace_id,))
        now_iso = self.store.now(workspace_id)
        by_topic = defaultdict(dict)
        for raw in rows:
            mem_id = raw["id"]
            session_id = raw.pop("source_session_id")
            src_time = raw.pop("source_created_at")
            episode = self._hydrate(raw, now_iso)
            episode["_bucket"] = (session_id, src_time[:10])
            for topic in set(episode["topics"]) - {"情绪", "交流"}:
                by_topic[topic].setdefault(mem_id, episode)
        ready = []
        for topic, ep_map in by_topic.items():
            episodes = list(ep_map.values())
            distinct_buckets = {ep["_bucket"] for ep in episodes}
            if len(distinct_buckets) >= threshold:
                ready.append((topic, episodes))
        return ready

    def save_consolidation(self, workspace_id, topic, episodes, item, embedding=None):
        """保存跨多次经历巩固出的印象/牵挂卡片，并绑定全部支撑原文引文。"""
        if not episodes:
            return None
        at = self.store.now(workspace_id)
        episode_ids = [ep["id"] for ep in episodes]
        placeholders = ",".join("?" for _ in episode_ids)
        blocked = self.is_rejected_backflow(workspace_id, "impression", item.key, item.content)
        if blocked:
            msg = f"「{topic}」巩固结果与已否决记忆高度重合，已阻止回流写入。"
            with self.store.connect() as db:
                db.execute(
                    f"UPDATE memories SET consolidated=1, updated_at=? WHERE workspace_id=? AND id IN ({placeholders})",
                    (at, workspace_id, *episode_ids),
                )
                self.store.log(
                    db, workspace_id, None, "backflow_blocked", msg,
                    {"topic": topic, "candidate_key": item.key, "candidate_content": item.content[:120]},
                    {"rejection_id": blocked["id"]}, at,
                )
            return None
        source_rows = self.store.rows(
            f"SELECT DISTINCT message_id, quote FROM memory_sources WHERE memory_id IN ({placeholders})",
            tuple(episode_ids),
        )
        emb_json = dumps(embedding) if embedding else None
        with self.store.connect() as db:
            existing = db.execute(
                "SELECT * FROM memories WHERE workspace_id=? AND kind='impression' AND memory_key=? AND status IN ('active','archived') ORDER BY rowid DESC LIMIT 1",
                (workspace_id, item.key),
            ).fetchone()
            if existing:
                memory_id = existing["id"]
                old_mem = self._hydrate(dict(existing), at)
                new_base = min(1.0, max(old_mem["strength"], 0.35 + 0.65 * item.importance) + 0.12)
                new_half_life = min(180.0, max(old_mem["half_life_days"], 3 + 27 * item.importance) * 1.2)
                db.execute("""
                    UPDATE memories SET content=?, scope=?, importance=?, base_strength=?, half_life_days=?,
                    strength_at=?, updated_at=?, status='active', embedding_json=COALESCE(?, embedding_json)
                    WHERE id=? AND workspace_id=?
                """, (item.content, item.scope or topic, item.importance, new_base, new_half_life, at, at, emb_json, memory_id, workspace_id))
                action = "consolidated_updated"
            else:
                memory_id = uid()
                initial = 0.35 + 0.65 * item.importance
                half_life = 3 + 27 * item.importance
                db.execute("""
                    INSERT INTO memories(
                      id,workspace_id,kind,memory_key,content,topics,emotion,scope,interaction_note,habit_mode,
                      consolidated,embedding_json,importance,confidence,event_time,base_strength,half_life_days,
                      strength_at,created_at,updated_at,supersedes)
                    VALUES(?,?,?,?,?,?, '', ?, '', '', 0, ?, ?, 0.9, NULL, ?, ?, ?, ?, ?, NULL)
                """, (memory_id, workspace_id, "impression", item.key, item.content, dumps([topic]),
                      item.scope or topic, emb_json, item.importance, initial, half_life, at, at, at))
                action = "consolidated"
            for src in source_rows:
                db.execute("INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,?,1)",
                           (uid(), memory_id, src["message_id"], src["quote"], f"consolidated:{topic}", ))
            db.execute(f"UPDATE memories SET consolidated=1, updated_at=? WHERE workspace_id=? AND id IN ({placeholders})",
                       (at, workspace_id, *episode_ids))
            self.store.log(db, workspace_id, memory_id, action,
                           f"「{topic}」累积 {len(episodes)} 条独立经历，巩固生成带原文证据的印象与牵挂",
                           None, {"content": item.content, "episode_ids": episode_ids, "source_count": len(source_rows)}, at)
            db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
        return self.get(workspace_id, memory_id)

    def maintain(self, workspace_id, advance_days=0):
        workspace = self.store.workspace(workspace_id)
        if advance_days:
            with self.store.connect() as db:
                db.execute("UPDATE workspaces SET clock_days=clock_days+? WHERE id=?", (advance_days, workspace_id))
                self.store.log(db, workspace_id, None, "clock_advanced", "研究者显式推进模拟时间", None, {"days": advance_days})
        if workspace["strategy"] != "lifecycle":
            return []
        at = self.store.now(workspace_id)
        archived = []
        for memory in self.list(workspace_id):
            if memory["status"] == "active" and strength(memory, at) < ARCHIVE_THRESHOLD:
                with self.store.connect() as db:
                    db.execute("UPDATE memories SET status='archived',updated_at=? WHERE id=? AND workspace_id=?", (at, memory["id"], workspace_id))
                    self.store.log(db, workspace_id, memory["id"], "archived", "保持值低于阈值；保留记忆与原始记录", None, {"strength": strength(memory, at)}, at)
                    db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                archived.append(memory["id"])
        return archived

    def interaction_profile(self, workspace_id: str) -> dict:
        """统计当前空间内真实交互深度（无好感分数、无剧本阶段切换）。"""
        self.store.workspace(workspace_id)
        completed_row = self.store.one(
            "SELECT COUNT(*) AS count FROM turns WHERE workspace_id=? AND status='completed'",
            (workspace_id,),
        )
        completed_turns = int(completed_row["count"]) if completed_row else 0
        days_row = self.store.one(
            "SELECT COUNT(DISTINCT substr(created_at, 1, 10)) AS days FROM messages WHERE workspace_id=? AND role='user'",
            (workspace_id,),
        )
        distinct_active_days = max(1, int(days_row["days"]) if days_row else 0)
        active = [m for m in self.list(workspace_id) if m["status"] == "active"]
        confirmed_habits = sum(1 for m in active if m["kind"] == "habit" and m.get("habit_mode") in {"explicit", "confirmed"})
        consolidated_impressions = sum(1 for m in active if m["kind"] == "impression")
        agent_stances = sum(1 for m in active if m["kind"] == "agent_stance")
        shared_memories = len(active)
        if distinct_active_days >= 3 and (
            completed_turns >= 15 or (confirmed_habits + consolidated_impressions + agent_stances) >= 2
        ):
            stage = "familiar"
        elif (
            completed_turns < 8
            and distinct_active_days <= 1
            and confirmed_habits == 0
            and consolidated_impressions == 0
            and agent_stances == 0
        ):
            stage = "stranger"
        else:
            stage = "warming"
        return {
            "stage": stage,
            "completed_turns": completed_turns,
            "distinct_active_days": distinct_active_days,
            "confirmed_habits": confirmed_habits,
            "consolidated_impressions": consolidated_impressions,
            "agent_stances": agent_stances,
            "shared_memories": shared_memories,
        }

    def record_rejection(self, db, workspace_id: str, memory_row: dict, reason: str, at: str) -> None:
        content = (memory_row.get("content") or "").strip()
        content_norm = normalized(content)
        if not content_norm:
            return
        exists = db.execute(
            "SELECT id FROM memory_rejections WHERE workspace_id=? AND kind=? AND content_norm=? LIMIT 1",
            (workspace_id, memory_row["kind"], content_norm),
        ).fetchone()
        if exists:
            return
        db.execute(
            """INSERT INTO memory_rejections(
                id, workspace_id, kind, memory_key, content_norm, content_preview, reason, source_memory_id, created_at
            ) VALUES(?,?,?,?,?,?,?,?,?)""",
            (
                uid(),
                workspace_id,
                memory_row["kind"],
                memory_row.get("memory_key", ""),
                content_norm,
                content[:120],
                reason[:200],
                memory_row.get("id"),
                at,
            ),
        )

    def clear_rejection(self, db, workspace_id: str, memory_row: dict) -> None:
        content_norm = normalized(memory_row.get("content", ""))
        db.execute(
            "DELETE FROM memory_rejections WHERE workspace_id=? AND (source_memory_id=? OR (kind=? AND content_norm=?))",
            (workspace_id, memory_row.get("id"), memory_row["kind"], content_norm),
        )

    def is_rejected_backflow(self, workspace_id: str, kind: str, memory_key: str, content: str) -> dict | None:
        cand_norm = normalized(content)
        if not cand_norm:
            return None
        cand_neg = _negation_signature(content)
        rows = self.store.rows(
            "SELECT * FROM memory_rejections WHERE workspace_id=? ORDER BY rowid DESC",
            (workspace_id,),
        )
        for row in rows:
            if row["content_norm"] == cand_norm:
                return row
            if row["kind"] == kind and row["memory_key"] == memory_key:
                if _negation_signature(row["content_preview"]) != cand_neg:
                    continue
                if _bigram_overlap(cand_norm, row["content_norm"]) >= BACKFLOW_OVERLAP_THRESHOLD:
                    return row
        return None

    def next_turn_index(self, workspace_id: str, session_id: str) -> int:
        completed = self.store.one(
            "SELECT COUNT(*) AS count FROM turns WHERE workspace_id=? AND session_id=? AND status='completed'",
            (workspace_id, session_id),
        )
        return (int(completed["count"]) if completed else 0) + 1

    def _active_cooldown_ids(
        self,
        workspace_id: str,
        session_id: str,
        current_turn_index: int,
        now_iso: str,
        cooldown_turns: int,
        cooldown_hours: float,
    ) -> set[str]:
        rows = self.store.rows(
            "SELECT memory_id, turn_index, delivered_at FROM recall_ledger WHERE workspace_id=? AND session_id=?",
            (workspace_id, session_id),
        )
        if not rows:
            return set()
        now_dt = datetime.fromisoformat(now_iso)
        cooled: set[str] = set()
        for row in rows:
            turn_gap = current_turn_index - int(row["turn_index"])
            hours_gap = (now_dt - datetime.fromisoformat(row["delivered_at"])).total_seconds() / 3600.0
            if 0 <= turn_gap <= cooldown_turns and -0.01 <= hours_gap <= cooldown_hours:
                cooled.add(row["memory_id"])
        return cooled

    def record_delivered_recalls(
        self,
        workspace_id: str,
        session_id: str,
        turn_index: int,
        memories: list[dict],
        *,
        explicit_recall: bool,
        at: str,
    ) -> None:
        """仅在实际回复成功交付后登记冷却账本（Serein 实际交付原则）；显式追问与相处习惯不进冷却。"""
        if explicit_recall or not memories:
            return
        eligible = [m for m in memories if m.get("kind") != "habit"]
        if not eligible:
            return
        with self.store.connect() as db:
            for mem in eligible:
                db.execute(
                    "INSERT INTO recall_ledger(id,workspace_id,session_id,memory_id,turn_index,delivered_at) VALUES(?,?,?,?,?,?)",
                    (uid(), workspace_id, session_id, mem["id"], turn_index, at),
                )

    def _enforce_agent_stance_cap(self, workspace_id: str, at: str) -> list[str]:
        active = self.store.rows(
            "SELECT * FROM memories WHERE workspace_id=? AND kind='agent_stance' AND status='active'",
            (workspace_id,),
        )
        if len(active) <= MAX_ACTIVE_AGENT_STANCES:
            return []
        active.sort(key=lambda row: (strength(row, at), row["updated_at"], row["created_at"]))
        overflow = active[: len(active) - MAX_ACTIVE_AGENT_STANCES]
        archived_ids: list[str] = []
        with self.store.connect() as db:
            for row in overflow:
                db.execute(
                    "UPDATE memories SET status='archived',updated_at=? WHERE id=? AND workspace_id=?",
                    (at, row["id"], workspace_id),
                )
                self.store.log(
                    db,
                    workspace_id,
                    row["id"],
                    "archived",
                    f"活跃 AI 观点达到上限（{MAX_ACTIVE_AGENT_STANCES} 条），已按稀缺原则软归档最弱条目",
                    {"status": "active", "strength": round(strength(row, at), 4)},
                    {"status": "archived"},
                    at,
                )
                archived_ids.append(row["id"])
            db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
        return archived_ids

    def ingest_agent_stances(
        self,
        workspace_id: str,
        user_message_id: str,
        assistant_message_id: str,
        candidates: list,
        embeddings=None,
    ) -> tuple[list[str], list[str]]:
        """写入或修订余忆自身表达过的观点与变化轨迹；引文必须逐字存在于本轮回复原文中。"""
        user_msg = self.store.one(
            "SELECT id FROM messages WHERE id=? AND workspace_id=? AND role='user'",
            (user_message_id, workspace_id),
        )
        assistant_msg = self.store.one(
            "SELECT * FROM messages WHERE id=? AND workspace_id=? AND role='assistant'",
            (assistant_message_id, workspace_id),
        )
        if not user_msg or not assistant_msg:
            raise ValueError("AI 观点记忆必须关联当前空间的有效对话消息。")
        changed, rejected = [], []
        at = self.store.now(workspace_id)
        for idx, candidate in enumerate(candidates):
            quote = candidate.evidence_quote.strip()
            if not quote or quote not in assistant_msg["content"]:
                rejected.append("AI 观点引文不在本轮余忆回复原文中，已拒绝写入。")
                continue
            blocked = self.is_rejected_backflow(workspace_id, "agent_stance", candidate.key, candidate.content)
            if blocked:
                msg = f"AI 观点与已否决记录「{blocked['content_preview'][:30]}」高度重合，已拦截回流。"
                rejected.append(msg)
                with self.store.connect() as db:
                    self.store.log(
                        db, workspace_id, None, "backflow_blocked", msg,
                        {"candidate_key": candidate.key, "candidate_content": candidate.content[:120]},
                        {"rejection_id": blocked["id"]}, at,
                    )
                continue
            embedding_vec = embeddings[idx] if embeddings and idx < len(embeddings) else None
            emb_json = dumps(embedding_vec) if embedding_vec else None
            existing = None
            confirm_existing_id = None
            with self.store.connect() as db:
                if candidate.target_id:
                    existing = db.execute(
                        "SELECT * FROM memories WHERE workspace_id=? AND id=? AND kind='agent_stance' AND status IN ('active','archived')",
                        (workspace_id, candidate.target_id),
                    ).fetchone()
                    if not existing:
                        rejected.append("待调整的原看法不存在于当前空间，已跳过操作。")
                        continue
                else:
                    existing = db.execute(
                        "SELECT * FROM memories WHERE workspace_id=? AND kind='agent_stance' AND memory_key=? AND status IN ('active','archived') ORDER BY rowid DESC LIMIT 1",
                        (workspace_id, candidate.key),
                    ).fetchone()

                if existing and (
                    candidate.operation == "revise"
                    or _bigram_overlap(existing["content"], candidate.content) < 0.72
                ):
                    already = db.execute(
                        "SELECT m.id FROM memories m JOIN memory_sources s ON s.memory_id=m.id WHERE m.workspace_id=? AND m.supersedes=? AND s.message_id=?",
                        (workspace_id, existing["id"], assistant_message_id),
                    ).fetchone()
                    if already:
                        changed.append(already["id"])
                        continue
                    note = candidate.change_note.strip() or f"原先看法：{existing['content'][:80]}"
                    db.execute(
                        "UPDATE memories SET status='superseded',updated_at=? WHERE id=? AND workspace_id=?",
                        (at, existing["id"], workspace_id),
                    )
                    new_id = uid()
                    initial, half_life = 0.68, 35.0
                    db.execute(
                        """INSERT INTO memories(
                            id,workspace_id,kind,memory_key,content,topics,emotion,scope,interaction_note,habit_mode,
                            consolidated,embedding_json,importance,confidence,event_time,base_strength,half_life_days,
                            strength_at,created_at,updated_at,supersedes)
                            VALUES(?,?,?,?,?,?,'','',?,'',0,?,?,?,?,?,?,?,?,?,?)""",
                        (
                            new_id, workspace_id, "agent_stance", candidate.key, candidate.content,
                            dumps(candidate.topics[:8]), note, emb_json, max(0.55, candidate.importance),
                            0.85, None, initial, half_life, at, at, at, existing["id"],
                        ),
                    )
                    db.execute(
                        "INSERT INTO memory_sources VALUES(?,?,?,?,NULL,0)",
                        (uid(), new_id, assistant_message_id, quote),
                    )
                    self.store.log(
                        db,
                        workspace_id,
                        new_id,
                        "stance_revised",
                        f"余忆结合新对话调整了原先看法：{note[:80]}",
                        {"old_id": existing["id"], "old_content": existing["content"]},
                        {"content": candidate.content, "change_note": note},
                        at,
                    )
                    db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                    changed.append(new_id)
                    continue

                if existing:
                    memory_id = existing["id"]
                    added = db.execute(
                        "INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,NULL,0)",
                        (uid(), memory_id, assistant_message_id, quote),
                    ).rowcount
                    if added:
                        self.store.log(
                            db, workspace_id, memory_id, "source_linked",
                            "余忆再次表达相近看法，已补充回复来源", None, {"message_id": assistant_message_id}, at,
                        )
                    db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                    changed.append(memory_id)
                    confirm_existing_id = memory_id
                else:
                    memory_id = uid()
                    note = candidate.change_note.strip()
                    db.execute(
                        """INSERT INTO memories(
                            id,workspace_id,kind,memory_key,content,topics,emotion,scope,interaction_note,habit_mode,
                            consolidated,embedding_json,importance,confidence,event_time,base_strength,half_life_days,
                            strength_at,created_at,updated_at,supersedes)
                            VALUES(?,?,?,?,?,?,'','',?,'',0,?,?,?,?,?,?,?,?,?,NULL)""",
                        (
                            memory_id, workspace_id, "agent_stance", candidate.key, candidate.content,
                            dumps(candidate.topics[:8]), note, emb_json, candidate.importance,
                            0.85, None, AGENT_STANCE_INITIAL_STRENGTH, AGENT_STANCE_HALF_LIFE_DAYS, at, at, at,
                        ),
                    )
                    db.execute(
                        "INSERT INTO memory_sources VALUES(?,?,?,?,NULL,0)",
                        (uid(), memory_id, assistant_message_id, quote),
                    )
                    self.store.log(
                        db, workspace_id, memory_id, "created",
                        "从余忆本轮真实回复记录自身表达过的看法", None,
                        {"content": candidate.content, "strength": AGENT_STANCE_INITIAL_STRENGTH, "half_life_days": AGENT_STANCE_HALF_LIFE_DAYS},
                        at,
                    )
                    db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                    changed.append(memory_id)
            if confirm_existing_id:
                self._auto_confirm_if_independent(workspace_id, confirm_existing_id, assistant_msg)
        if changed:
            self._enforce_agent_stance_cap(workspace_id, at)
        return changed, rejected

    def retrieve(
        self, workspace_id, query, include_habits=True, budget=CONTEXT_BYTES,
        exclude_message_id=None, query_embedding=None, allow_archived_recall=True,
        *,
        episode_admission_seed: str | None = None,
        session_id: str | None = None,
        cooldown_turns: int = SESSION_RECALL_COOLDOWN_TURNS,
        cooldown_hours: float = SESSION_RECALL_COOLDOWN_HOURS,
        report: dict | None = None,
    ):
        """带种子时对日常单次经历启用概率准入，带 session_id 时启用会话冷却，省略参数可重放原策略。"""
        self.maintain(workspace_id)
        at = self.store.now(workspace_id)
        all_memories = self.list(workspace_id)
        explicit_recall = is_explicit_recall_query(query)
        fade_episodes = episode_admission_seed is not None and not explicit_recall
        cooled_ids: set[str] = set()
        if session_id and not explicit_recall and cooldown_turns > 0:
            turn_index = self.next_turn_index(workspace_id, session_id)
            cooled_ids = self._active_cooldown_ids(
                workspace_id, session_id, turn_index, at, cooldown_turns, cooldown_hours,
            )
        suppressed_counts = {
            "inactive": 0,
            "same_turn_or_echo": 0,
            "low_relevance": 0,
            "episode_fade": 0,
            "session_cooldown": 0,
            "budget_trimmed": 0,
        }
        suppressed_samples: list[dict] = []
        candidates = []
        for memory in all_memories:
            if memory["status"] != "active" or (not include_habits and memory["kind"] == "habit"):
                suppressed_counts["inactive"] += 1
                continue
            if normalized(query) == normalized(memory["content"]):
                suppressed_counts["same_turn_or_echo"] += 1
                continue
            if exclude_message_id:
                older = self.store.one("SELECT id FROM memory_sources WHERE memory_id=? AND message_id!=? LIMIT 1", (memory["id"], exclude_message_id))
                if not older:
                    suppressed_counts["same_turn_or_echo"] += 1
                    continue
            related = relevance(query, memory, query_embedding=query_embedding)
            if related < 0.13:
                suppressed_counts["low_relevance"] += 1
                continue
            if memory["kind"] != "habit" and not explicit_recall and memory["id"] in cooled_ids:
                suppressed_counts["session_cooldown"] += 1
                suppressed_samples.append({
                    "id": memory["id"],
                    "kind": memory["kind"],
                    "content": memory["content"][:60],
                    "gate": "session_cooldown",
                    "detail": f"同会话近 {cooldown_turns} 轮（{cooldown_hours:g}h 内）已交付过，避免重复提及",
                })
                continue
            retention = strength(memory, at)
            if fade_episodes and memory["kind"] == "episode":
                probability = episode_admission_probability(retention)
                if episode_admission_draw(episode_admission_seed, memory) >= probability:
                    suppressed_counts["episode_fade"] += 1
                    suppressed_samples.append({
                        "id": memory["id"],
                        "kind": memory["kind"],
                        "content": memory["content"][:60],
                        "gate": "episode_fade",
                        "detail": f"保持强度 {retention:.3f}，准入概率 {probability:.2f} 本轮随机淡出",
                    })
                    continue
                memory["admission_probability"] = probability
            memory["relevance"] = round(related, 4)
            memory["score"] = round(0.7 * related + 0.15 * memory["importance"] + 0.15 * retention, 4)
            memory["recalled_from_archive"] = False
            candidates.append(memory)
        candidates.sort(key=lambda item: item["score"], reverse=True)
        # 仅当用户显式发起历史追问时，允许穿透回溯高相关的已归档记录（最多 2 条）。
        if allow_archived_recall and explicit_recall:
            archived_hits = []
            for memory in all_memories:
                if memory["status"] != "archived" or (not include_habits and memory["kind"] == "habit"):
                    continue
                if normalized(query) == normalized(memory["content"]):
                    continue
                related = relevance(query, memory, query_embedding=query_embedding)
                if related < 0.18:
                    continue
                memory["relevance"] = round(related, 4)
                memory["score"] = round(0.75 * related + 0.25 * memory["importance"], 4)
                memory["recalled_from_archive"] = True
                archived_hits.append(memory)
            archived_hits.sort(key=lambda item: item["score"], reverse=True)
            candidates.extend(archived_hits[:2])
        text, chosen = pack(candidates, budget)
        chosen_ids = {m["id"] for m in chosen}
        for candidate in candidates:
            if candidate["id"] not in chosen_ids:
                suppressed_counts["budget_trimmed"] += 1
                suppressed_samples.append({
                    "id": candidate["id"],
                    "kind": candidate["kind"],
                    "content": candidate["content"][:60],
                    "gate": "budget_trimmed",
                    "detail": f"超出 {budget} 字节预算上限被裁剪",
                })
        if report is not None:
            report.clear()
            report.update({
                "explicit_recall": explicit_recall,
                "cooled_ids_count": len(cooled_ids),
                "suppressed_counts": suppressed_counts,
                "suppressed_samples": suppressed_samples[:8],
            })
        with self.store.connect() as db:
            for memory in chosen:
                db.execute("UPDATE memories SET retrieval_count=retrieval_count+1,last_retrieved=? WHERE id=? AND workspace_id=?", (at, memory["id"], workspace_id))
        return text, chosen

    def prepare_llm_selector_candidates(
        self,
        workspace_id: str,
        query: str,
        *,
        exclude_message_id: str | None = None,
        query_embedding=None,
        episode_admission_seed: str | None = None,
        session_id: str | None = None,
        cooldown_turns: int = SESSION_RECALL_COOLDOWN_TURNS,
        cooldown_hours: float = SESSION_RECALL_COOLDOWN_HOURS,
        max_active: int = 40,
        max_archived: int = 20,
    ) -> dict:
        """路线 B：先严格执行生命周期闸门（活跃/冷却/概率淡出/防回声），再把合规候选目录交给 LLM 精选。"""
        self.maintain(workspace_id)
        at = self.store.now(workspace_id)
        all_memories = self.list(workspace_id)
        explicit_recall = is_explicit_recall_query(query)
        fade_episodes = episode_admission_seed is not None and not explicit_recall
        cooled_ids: set[str] = set()
        if session_id and not explicit_recall and cooldown_turns > 0:
            turn_index = self.next_turn_index(workspace_id, session_id)
            cooled_ids = self._active_cooldown_ids(
                workspace_id, session_id, turn_index, at, cooldown_turns, cooldown_hours,
            )
        suppressed_counts = {
            "inactive": 0,
            "same_turn_or_echo": 0,
            "low_relevance": 0,
            "episode_fade": 0,
            "session_cooldown": 0,
            "budget_trimmed": 0,
        }
        suppressed_samples: list[dict] = []
        active_pool: list[dict] = []
        archived_pool: list[dict] = []
        for memory in all_memories:
            if memory["status"] == "archived":
                if normalized(query) != normalized(memory["content"]):
                    memory["relevance"] = round(relevance(query, memory, query_embedding=query_embedding), 4)
                    archived_pool.append(memory)
                continue
            if memory["status"] != "active":
                suppressed_counts["inactive"] += 1
                continue
            if normalized(query) == normalized(memory["content"]):
                suppressed_counts["same_turn_or_echo"] += 1
                continue
            if exclude_message_id:
                older = self.store.one(
                    "SELECT id FROM memory_sources WHERE memory_id=? AND message_id!=? LIMIT 1",
                    (memory["id"], exclude_message_id),
                )
                if not older:
                    suppressed_counts["same_turn_or_echo"] += 1
                    continue
            if memory["kind"] != "habit" and not explicit_recall and memory["id"] in cooled_ids:
                suppressed_counts["session_cooldown"] += 1
                suppressed_samples.append({
                    "id": memory["id"],
                    "kind": memory["kind"],
                    "content": memory["content"][:60],
                    "gate": "session_cooldown",
                    "detail": f"同会话近 {cooldown_turns} 轮（{cooldown_hours:g}h 内）已交付过，避免重复提及",
                })
                continue
            retention = strength(memory, at)
            if fade_episodes and memory["kind"] == "episode":
                probability = episode_admission_probability(retention)
                if episode_admission_draw(episode_admission_seed, memory) >= probability:
                    suppressed_counts["episode_fade"] += 1
                    suppressed_samples.append({
                        "id": memory["id"],
                        "kind": memory["kind"],
                        "content": memory["content"][:60],
                        "gate": "episode_fade",
                        "detail": f"保持强度 {retention:.3f}，准入概率 {probability:.2f} 本轮随机淡出",
                    })
                    continue
                memory["admission_probability"] = probability
            memory["relevance"] = round(relevance(query, memory, query_embedding=query_embedding), 4)
            memory["recalled_from_archive"] = False
            active_pool.append(memory)

        if len(active_pool) > max_active:
            active_pool.sort(
                key=lambda m: (m["kind"] == "habit", m["relevance"], m["importance"], m["strength"]),
                reverse=True,
            )
            active_pool = active_pool[:max_active]
        if len(archived_pool) > max_archived:
            archived_pool.sort(key=lambda m: (m["relevance"], m["importance"], m["updated_at"]), reverse=True)
            archived_pool = archived_pool[:max_archived]

        return {
            "at": at,
            "explicit_recall": explicit_recall,
            "cooled_ids_count": len(cooled_ids),
            "active_pool": active_pool,
            "archived_pool": archived_pool,
            "suppressed_counts": suppressed_counts,
            "suppressed_samples": suppressed_samples,
        }

    def finalize_llm_selection(
        self,
        workspace_id: str,
        prepared: dict,
        selection,
        *,
        budget: int = CONTEXT_BYTES,
        report: dict | None = None,
    ) -> tuple[str, list[dict]]:
        """校验 LLM 选出的 ID 白名单、按预算装包并更新检索计数（绝不自强化）。"""
        at = prepared["at"]
        active_by_id = {m["id"]: m for m in prepared["active_pool"]}
        archived_by_id = {m["id"]: m for m in prepared["archived_pool"]}
        suppressed_counts = dict(prepared["suppressed_counts"])
        suppressed_samples = list(prepared["suppressed_samples"])

        picked: list[dict] = []
        seen: set[str] = set()
        for mid in (selection.selected_ids or []):
            if mid in active_by_id and mid not in seen:
                mem = dict(active_by_id[mid])
                mem["recalled_from_archive"] = False
                mem["score"] = round(max(0.5, mem.get("relevance", 0.0)), 4)
                picked.append(mem)
                seen.add(mid)
        for mid in (selection.explicit_archive_ids or []):
            if mid in archived_by_id and mid not in seen:
                mem = dict(archived_by_id[mid])
                mem["recalled_from_archive"] = True
                mem["score"] = round(max(0.5, mem.get("relevance", 0.0)), 4)
                picked.append(mem)
                seen.add(mid)

        for mem in prepared["active_pool"]:
            if mem["id"] not in seen:
                suppressed_counts["low_relevance"] += 1

        text, chosen = pack(picked, budget)
        chosen_ids = {m["id"] for m in chosen}
        for candidate in picked:
            if candidate["id"] not in chosen_ids:
                suppressed_counts["budget_trimmed"] += 1
                suppressed_samples.append({
                    "id": candidate["id"],
                    "kind": candidate["kind"],
                    "content": candidate["content"][:60],
                    "gate": "budget_trimmed",
                    "detail": f"超出 {budget} 字节预算上限被裁剪",
                })

        if report is not None:
            report.clear()
            report.update({
                "selector_mode": "llm_selector",
                "selector_reason": (selection.reason or "").strip(),
                "explicit_recall": bool(prepared["explicit_recall"] or any(m.get("recalled_from_archive") for m in chosen)),
                "cooled_ids_count": prepared["cooled_ids_count"],
                "suppressed_counts": suppressed_counts,
                "suppressed_samples": suppressed_samples[:8],
            })
        with self.store.connect() as db:
            for memory in chosen:
                db.execute(
                    "UPDATE memories SET retrieval_count=retrieval_count+1,last_retrieved=? WHERE id=? AND workspace_id=?",
                    (at, memory["id"], workspace_id),
                )
        return text, chosen

    def edit(self, workspace_id, memory_id, edit, embedding=None):
        old = self.get(workspace_id, memory_id)
        if old["status"] == "superseded":
            raise ValueError("已被更正的历史版本不能重新激活，请修改当前版本。")
        values = {k: v for k, v in edit.model_dump(exclude_none=True).items() if v != old[k]}
        if not values:
            return old
        at = self.store.now(workspace_id)
        with self.store.connect() as db:
            for key, value in values.items():
                db.execute(f"UPDATE memories SET {key}=?,updated_at=? WHERE id=? AND workspace_id=?", (value, at, memory_id, workspace_id))
            if "content" in values and embedding is not None:
                db.execute("UPDATE memories SET embedding_json=? WHERE id=? AND workspace_id=?", (dumps(embedding), memory_id, workspace_id))
            if values.get("status") == "active":
                db.execute("UPDATE memories SET base_strength=?,strength_at=? WHERE id=?", (max(0.5, old["strength"]), at, memory_id))
                self.clear_rejection(db, workspace_id, old)
            elif values.get("status") == "retracted":
                self.record_rejection(db, workspace_id, old, "用户在记忆页面撤回", at)
            if "importance" in values:
                db.execute("UPDATE memories SET half_life_days=?,base_strength=?,strength_at=? WHERE id=?", (3 + 27 * values["importance"], old["strength"], at, memory_id))
            self.store.log(db, workspace_id, memory_id, "user_edited", "用户在记忆页面修订", {"content": old["content"], "status": old["status"]}, values, at)
            db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
        return self.get(workspace_id, memory_id)

    def delete(self, workspace_id: str, memory_id: str) -> dict:
        """删除记忆卡片前登记拒绝防回流指纹，保留原始聊天消息与变更记录。"""
        old = self.get(workspace_id, memory_id)
        at = self.store.now(workspace_id)
        with self.store.connect() as db:
            self.record_rejection(db, workspace_id, old, "用户主动删除记忆卡片", at)
            db.execute("DELETE FROM memories WHERE id=? AND workspace_id=?", (memory_id, workspace_id))
            db.execute("UPDATE workspaces SET summary='',summary_dirty=1 WHERE id=?", (workspace_id,))
            self.store.log(
                db, workspace_id, None, "deleted", "删除卡片并重建后续生成窗口；原始聊天仍保留",
                {"id": memory_id, "kind": old["kind"], "content": old["content"]}, {"memory_id": memory_id}, at,
            )
        return old

    def confirm_evidence(self, workspace_id, memory_id, source_id, event_id):
        old = self.get(workspace_id, memory_id)
        if old["status"] in {"superseded", "retracted"}:
            raise ValueError("已更正或撤回的记忆不能强化。")
        at = self.store.now(workspace_id)
        with self.store.connect() as db:
            source = db.execute("SELECT * FROM memory_sources WHERE id=? AND memory_id=?", (source_id, memory_id)).fetchone()
            if not source:
                raise LookupError("来源不存在。")
            repeated = db.execute("SELECT id FROM memory_sources WHERE memory_id=? AND event_id=? AND independent=1", (memory_id, event_id)).fetchone()
            if source["independent"] or repeated:
                return old
            count = db.execute("SELECT COUNT(*) FROM memory_sources WHERE memory_id=? AND independent=1", (memory_id,)).fetchone()[0]
            db.execute("UPDATE memory_sources SET independent=1,event_id=? WHERE id=?", (event_id, source_id))
            # 第一条确认建立事件锚点；第二个不同事件起才强化。
            if count:
                gain = 0.22 / (1 + count)
                value = min(1.0, old["strength"] + gain)
                if old.get("habit_mode") == "tentative":
                    value = max(CONFIRMED_HABIT_MIN_STRENGTH, value)
                    new_half_life = min(180.0, max(CONFIRMED_HABIT_MIN_HALF_LIFE_DAYS, old["half_life_days"] * 2.5))
                    new_mode = "confirmed"
                else:
                    new_half_life = min(180.0, old["half_life_days"] * 1.2)
                    new_mode = old.get("habit_mode", "")
                db.execute("UPDATE memories SET base_strength=?,half_life_days=?,habit_mode=?,strength_at=?,updated_at=?,status='active' WHERE id=?",
                           (value, new_half_life, new_mode, at, at, memory_id))
                action = "reinforced"
            else:
                value = old["strength"]
                action = "evidence_confirmed"
            self.store.log(db, workspace_id, memory_id, action, "确认不同独立经历；相同事件标识只计一次", {"strength": old["strength"], "habit_mode": old.get("habit_mode", "")}, {"strength": value, "event_id": event_id}, at)
        return self.get(workspace_id, memory_id)
