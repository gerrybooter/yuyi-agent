"""候选生命周期策略 v0.2：来源去重、按实际间隔淡化、试探性习惯演化、独立事件强化、累积巩固与显式归档回溯。

这不是 MemoryBank/MemoryOS/RecMem 的完整复现。核心参数集中在本模块顶部，便于解释、调参与消融。
"""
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
) + RECENT_DIALOGUE_RECALL_CUES

TOPICS = {
    "工作": ["面试", "工作", "主管", "公司", "同事", "入职", "offer", "应聘", "辞职", "实习", "团队", "报到", "加班", "职场"],
    "学习": ["考试", "成绩", "复习", "论文", "毕设", "开题", "答辩", "学校", "录取", "大学", "研究", "修士", "实验室", "导师"],
    "饮食": ["午饭", "晚饭", "早餐", "吃饭", "做饭", "外卖", "堂食", "线下店", "餐厅", "食堂", "白切鸡", "咖啡", "喝茶", "饮料", "喜欢喝", "奶茶", "夜宵", "快餐"],
    "生活": ["午饭", "晚饭", "吃饭", "做饭", "咖啡", "喝茶", "饮料", "喜欢喝", "租房", "搬家", "熬夜", "失眠", "感冒", "运动", "通勤"],
    "情绪": ["焦虑", "紧张", "难过", "烦", "压力", "吐槽", "倾诉", "安慰", "害怕", "开心", "心烦", "烦躁", "疲惫", "委屈", "迷茫"],
    "交流": ["建议", "分析", "听我", "倾听", "回复", "聊天", "说话", "陪我", "说教", "大道理", "清单", "简短", "啰嗦", "头大"],
    "兴趣": ["游戏", "电影", "小说", "动漫", "动画", "音乐", "旅行", "演出", "摄影"],
}


def topic_tags(text):
    lowered = text.lower()
    return [topic for topic, words in TOPICS.items() if any(word in lowered for word in words)]


def normalized(text):
    return re.sub(r"[\W_]+", "", text.lower())


def is_explicit_recall_query(query: str) -> bool:
    return any(cue in query for cue in EXPLICIT_RECALL_CUES)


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


def relevance(query, memory, query_embedding=None):
    merged_text = memory["content"] + (" " + memory.get("interaction_note", "") if memory.get("interaction_note") else "")
    q, content = normalized(query), normalized(merged_text)
    qgrams = Counter(q[i:i+2] for i in range(len(q)-1))
    mgrams = Counter(content[i:i+2] for i in range(len(content)-1))
    denom = math.sqrt(sum(v*v for v in qgrams.values()) * sum(v*v for v in mgrams.values()))
    lexical = sum(value*mgrams.get(key,0) for key,value in qgrams.items()) / denom if denom else 0
    qtags = set(topic_tags(query))
    mtags = set(memory.get("topics", [])) | set(topic_tags(memory.get("scope", "")))
    # 共享“难过/紧张”不足以证明是同一话题，避免把旧情绪经历硬带进来。
    specific_q = qtags - {"情绪", "交流"}
    specific_m = mtags - {"情绪", "交流"}
    topical = len(specific_q & specific_m) / max(1, len(specific_q)) if specific_q else 0.0
    base_rel = min(1.0, 0.65 * lexical + 0.35 * topical)
    if query_embedding and memory.get("embedding"):
        semantic = cosine_similarity(query_embedding, memory["embedding"])
        # 保留主题门槛约束，防止纯情绪句靠向量余弦误召回无关旧经历。
        if not specific_q and lexical < 0.08 and semantic < 0.62:
            combined = base_rel
        elif specific_q and specific_m and not (specific_q & specific_m) and lexical < 0.12 and semantic < 0.68:
            combined = base_rel
        else:
            combined = min(1.0, 0.55 * semantic + 0.45 * base_rel)
    else:
        combined = base_rel
    # 交流方式只有在适用场景才生效，避免每轮都注入同一条习惯。
    if memory["kind"] == "habit":
        if memory.get("scope") in {"general", "全局", "所有交流"}:
            return max(0.5, combined)
        if "情绪" in qtags and ("情绪" in mtags or "交流" in mtags):
            return max(0.7, combined)
    # 巩固出的印象与牵挂在命中同一具体生活主题时优先参与隐式背景。
    if memory["kind"] == "impression" and specific_q and (specific_q & specific_m):
        return max(0.48, combined)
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
    """将选定记忆拆分为【隐式相处分寸与牵挂】与【显式过往经历与事实】双栏文本，严格受同一字节预算约束。"""
    if not records:
        return ""
    implicit_Header = "[隐式相处分寸与牵挂｜仅用于调整回应语气与态度，严禁向用户逐字背诵]"
    explicit_Header = "[可参考的过往经历与事实｜仅在话题自然契合或用户主动追问时轻巧呼应，切勿强行翻旧账]"
    implicit_lines, explicit_lines = [], []
    for rec in records:
        if rec["kind"] in {"habit", "impression"}:
            tag = "相处默契" if rec["kind"] == "habit" else "日常牵挂"
            scope = f"（适用：{rec['scope']}）" if rec.get("scope") else ""
            implicit_lines.append(f"- [{tag}]{scope} {rec['content']}")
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
        different_session = new_message["session_id"] != last_ind["session_id"]
        elapsed_hours = (datetime.fromisoformat(new_message["created_at"]) - datetime.fromisoformat(last_ind["created_at"])).total_seconds() / 3600
        if different_session or elapsed_hours >= INDEPENDENT_GAP_HOURS:
            self.confirm_evidence(workspace_id, memory_id, target["id"], f"auto:{new_message['session_id'][:8]}:{target['id'][:8]}")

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

    def retrieve(
        self, workspace_id, query, include_habits=True, budget=CONTEXT_BYTES,
        exclude_message_id=None, query_embedding=None, allow_archived_recall=True,
        *, episode_admission_seed: str | None = None,
    ):
        """带种子时对日常单次经历启用概率准入，省略种子可重放原策略。"""
        self.maintain(workspace_id)
        at = self.store.now(workspace_id)
        all_memories = self.list(workspace_id)
        explicit_recall = is_explicit_recall_query(query)
        fade_episodes = episode_admission_seed is not None and not explicit_recall
        candidates = []
        for memory in all_memories:
            if memory["status"] != "active" or (not include_habits and memory["kind"] == "habit"):
                continue
            if normalized(query) == normalized(memory["content"]):
                continue
            if exclude_message_id:
                older = self.store.one("SELECT id FROM memory_sources WHERE memory_id=? AND message_id!=? LIMIT 1", (memory["id"], exclude_message_id))
                if not older:
                    continue
            related = relevance(query, memory, query_embedding=query_embedding)
            if related < 0.13:
                continue
            retention = strength(memory, at)
            if fade_episodes and memory["kind"] == "episode":
                probability = episode_admission_probability(retention)
                if episode_admission_draw(episode_admission_seed, memory) >= probability:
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
        with self.store.connect() as db:
            for memory in chosen:
                db.execute("UPDATE memories SET retrieval_count=retrieval_count+1,last_retrieved=? WHERE id=? AND workspace_id=?", (at, memory["id"], workspace_id))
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
            if "importance" in values:
                db.execute("UPDATE memories SET half_life_days=?,base_strength=?,strength_at=? WHERE id=?", (3 + 27 * values["importance"], old["strength"], at, memory_id))
            self.store.log(db, workspace_id, memory_id, "user_edited", "用户在记忆页面修订", {"content": old["content"], "status": old["status"]}, values, at)
            db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
        return self.get(workspace_id, memory_id)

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
