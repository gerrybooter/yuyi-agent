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
from contextlib import nullcontext
from .store import uid, dumps
from .cues import align_listening, impression_hint, recurring_situation

ARCHIVE_THRESHOLD = 0.18
EPISODE_FULL_ADMISSION_STRENGTH = 0.45
CONTEXT_BYTES = 6000  # 各组相同的 UTF-8 上限；不是精确 token 数。
TENTATIVE_HABIT_STRENGTH = 0.38  # 软性互动纠偏的初始保持值（低于常规记忆，未再印证则较快淡出）
TENTATIVE_HABIT_HALF_LIFE_DAYS = 5.0  # 试探性习惯初始半衰期（约 6 天后跌破 0.18 归档）
CONFIRMED_HABIT_MIN_STRENGTH = 0.72  # 跨事件二次印证后升级的最小基准强度
CONFIRMED_HABIT_MIN_HALF_LIFE_DAYS = 30.0  # 跨事件二次印证后升级的最小半衰期（约两个月）
INDEPENDENT_GAP_HOURS = 12.0  # 自动强化、巩固均以时间间隔为下限，开新窗口不算一次新经历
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

TEMPORARY_HABIT_RE = re.compile(r"(?:今天|今晚|这次|这回|刚才|这一轮|这会儿|暂时|现在)[，, ]*(?:我)?(?:希望你|请你|你)?(?:先|就先|别|不要|不用|只想|只是想|就想)"
                                r"|(?:just (?:today|this time)|for now)\b|今回だけ|今日だけ", re.I)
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
    "饮食": ["午饭", "晚饭", "早餐", "吃饭", "做饭", "外卖", "堂食", "线下店", "餐厅", "食堂", "鸡肉", "咖啡", "喝茶", "饮料", "喜欢喝", "奶茶", "夜宵", "快餐", "lunch", "dinner", "breakfast", "food", "meal", "chicken", "coffee", "tea", "delivery", "restaurant", "昼ごはん", "夕飯", "食事", "コーヒー", "デリバリー"],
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
    if re.search(r"(?:叫什么|叫啥|哪[家个次顿天])(?:名字)?来着|(?:上次|之前|以前|最早|那次).{0,36}(?:叫什么|叫啥|哪[家个次顿]|来着)", lowered):
        return True
    if re.match(r"^(please\s+)?remember to\b", lowered.strip()):
        return False
    return any(cue in lowered for cue in EXPLICIT_RECALL_CUES)


def is_temporary_habit_request(text: str) -> bool:
    """区分‘今天别急着给建议’（限定当次的请求）与‘今天好烦，你一上来列建议我头大’（针对沟通方式的普遍反馈）。"""
    return bool(TEMPORARY_HABIT_RE.search(text)) and not any(cue in text for cue in ("以后", "每次", "平时", "今后"))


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


def _shared_phrase(query, source):
    """连续三个中日文字符且两个二元组都不是常见虚词。避免靠给每个实体加词表来召回。"""
    return any(
        text[i:i + 2] not in STANCE_FILLER_BIGRAMS
        and text[i + 1:i + 3] not in STANCE_FILLER_BIGRAMS
        and text[i:i + 3] in source
        for text in re.findall(r"[\u3040-\u30ff\u3400-\u9fff]{3,}", query)
        for i in range(len(text) - 2)
    )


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
    normalized_memory = normalized(merged_text)
    merged_grams = {normalized_memory[i:i+2] for i in range(len(normalized_memory) - 1)}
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
        if memory["kind"] in {"episode", "fact"} and meaningful_shared >= 3 and _shared_phrase(q, normalized_memory):
            combined = max(combined, 0.15)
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


_IMPLICIT = "[隐式相处分寸与牵挂｜只影响语气，不点名或复述]"
_EXPLICIT = "[可参考的过往经历与事实｜过去的情况未必延续至今，原话优先]"
_STANCE = "[余忆自己过往表达过的看法与变化｜可根据新信息调整]"


def _reply_line(rec, query=""):
    if rec["kind"] == "impression":
        return _IMPLICIT, "- " + impression_hint(rec, query)
    if rec["kind"] == "habit":
        scope = f"（适用：{rec['scope']}）" if rec.get("scope") else ""
        return _IMPLICIT, f"- [相处默契]{scope} {rec['content']}"
    if rec["kind"] == "agent_stance":
        note = f"｜变化轨迹：{rec['interaction_note']}" if rec.get("interaction_note") else ""
        return _STANCE, f"- {rec['content']}{note}"
    meta = []
    if rec.get("recalled_from_archive"):
        meta.append("归档回溯")
    date = rec.get("source_date") or rec.get("created_at", "")[:10]
    if date:
        meta.append("记录于 " + date)
    if rec.get("source_quote"):
        meta.append("用户当时原话")
        content = dumps(rec["source_quote"])
    else:
        if rec.get("event_time"):
            meta.append(f"当时说的时间：{rec['event_time']}")
        if rec.get("emotion"):
            meta.append(f"当时情绪：{rec['emotion']}")
        content = rec["content"]
    prefix = f"（{'；'.join(meta)}）" if meta else ""
    return _EXPLICIT, f"- {prefix}{content}"


def pack_reply(records, budget=CONTEXT_BYTES, *, query="", duplicates=None):
    """用最终提示文本核算预算，按候选优先级保留完整记录。审计与冷却仅统计实际入选的卡。"""
    sections = {_IMPLICIT: [], _EXPLICIT: [], _STANCE: []}
    selected = []
    seen_quotes = set()
    used = 0
    for rec in records:
        # 一条用户原话可能同时支撑事实和经历，不能把它在提示里重复两遍。
        quote_id = (rec.get("source_message_id"), rec.get("source_quote"))
        if all(quote_id) and quote_id in seen_quotes:
            if duplicates is not None:
                duplicates.add(rec["id"])
            continue
        header, line = _reply_line(rec, query)
        extra = len(line.encode("utf-8")) + 1
        if not sections[header]:
            extra += len(header.encode("utf-8")) + (2 if used else 0)
        if used + extra > budget:
            continue
        used += extra
        if all(quote_id):
            seen_quotes.add(quote_id)
        sections[header].append(line)
        selected.append(rec)
    context = "\n\n".join("\n".join([header, *items]) for header, items in sections.items() if items)
    return context, selected


def format_memory_for_reply(records, budget=CONTEXT_BYTES) -> str:
    return pack_reply(records, budget)[0]


def _recall_anchor(query, memory):
    """主动问旧事时，用具体词或连续片段补救向量漏召回。宽泛话题和问句本身不作锚点。"""
    text = memory.get("source_quote") or memory["content"]
    q = normalized(query)
    source = normalized(text)
    if not q or not source:
        return False
    # 仅在明确询问名字时对齐说话视角和所有格。不能把“朋友家的”也当成“我家”。
    owner = r"(?:我(?:家的?|的)|用户(?:家的?|的))"
    subject = re.search(owner + r"([\u3400-\u9fff]{1,10}?)(?:的?名字|叫什|叫啥)", q)
    if subject:
        target = owner + re.escape(subject[1]) + r"(?:的?名字|叫|名叫|取名|名为)"
        if re.search(target, source) or re.search(target, normalized(memory["content"])):
            return True
        # 只出现“家的…叫”的局部重合，没有同一位所有人。
        return False
    # Latin trigram overlap alone would match unrelated words or shared articles like "the".
    def words(s):
        return set(re.findall(r"[a-z]{3,}", s.lower()))
    shared = words(query) & words(text)
    if any((word in shared if word.isascii() else word in q and word in source)
           for tag in topic_tags(query) if tag not in {"情绪", "交流"} for word in TOPICS[tag]):
        return True
    stripped = re.sub(r"你还记得|还记得|你记得|之前|最早|以前|我说过|我提过|上次|那次|记不记得|"
                      r"remember|diditell|lasttime|覚えている|覚えてる|前に話した", "", q)
    return _shared_phrase(stripped, source)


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

    def invalidate_impressions(self, db, workspace_id, message_ids, at):
        """来源改变时，先撤下整条派生印象。只解绑来源会让旧摘要继续透露消失的细节。

        与删改处于同一个事务。仍有效的经历在下一次正常写入时重新参与巩固，
        不在用户点删除时把原话发送到模型。旧数据库也已有消息到印象的关联。
        """
        if not message_ids:
            return
        derived = db.execute("""
            SELECT DISTINCT m.id FROM memories m
            JOIN memory_sources s ON m.id=s.memory_id
            WHERE m.workspace_id=? AND m.kind='impression'
              AND s.message_id IN (SELECT value FROM json_each(?))
        """, (workspace_id, dumps(list(message_ids)))).fetchall()
        for row in derived:
            db.execute("""
                UPDATE memories SET consolidated=0
                WHERE workspace_id=? AND kind='episode' AND id IN (
                  SELECT e.memory_id FROM memory_sources e JOIN memory_sources i
                    ON i.message_id=e.message_id WHERE i.memory_id=?
                )
            """, (workspace_id, row["id"]))
            db.execute("DELETE FROM memories WHERE workspace_id=? AND id=?", (workspace_id, row["id"]))
            self.store.log(db, workspace_id, None, "impression_invalidated",
                           "来源有变，停用旧印象，等待有效经历重新巩固", {"id": row["id"]}, None, at)

    def invalidate_stances(self, db, workspace_id, message_ids, card_ids, at):
        """旧观点来自助手回复。用同轮请求及已有的逐轮输入记录找出其依赖。"""
        if not message_ids and not card_ids:
            return
        rows = db.execute("""
            SELECT c.id, u.id AS user_id, t.debug_json
            FROM memories c JOIN memory_sources s ON s.memory_id=c.id
            JOIN messages a ON a.id=s.message_id AND a.workspace_id=c.workspace_id
            LEFT JOIN messages u ON u.session_id=a.session_id AND u.workspace_id=c.workspace_id
              AND u.request_id=a.request_id AND u.role='user'
            LEFT JOIN turns t ON t.assistant_message_id=a.id AND t.workspace_id=c.workspace_id
            WHERE c.workspace_id=? AND c.kind='agent_stance' AND c.status IN ('active','archived')
        """, (workspace_id,)).fetchall()
        stale = set()
        for row in rows:
            try:
                trace = json.loads(row["debug_json"] or "{}")
            except ValueError:
                # 缺失历史诊断不能阻塞用户删除。
                trace = {}
            seen = {row["user_id"], *(trace.get("recent_message_ids") or []), *(trace.get("cross_session_tail_ids") or [])}
            selected = {m["id"] for m in (trace.get("selected_memories") or [])}
            if seen.intersection(message_ids) or selected.intersection(card_ids):
                stale.add(row["id"])
        for mid in stale:
            self._retire(db, workspace_id, mid, "助手观点引用的对话或记忆已变更", at)

    def _retire(self, db, workspace_id, mid, reason, at):
        # 退出普通和归档检索，保留审计与原始对话。不能只归档，否则追问时仍会出现。
        db.execute("""UPDATE memories SET status='superseded',embedding_json=NULL,updated_at=?
                      WHERE workspace_id=? AND id=?""", (at, workspace_id, mid))
        self.store.log(db, workspace_id, mid, "dependent_invalidated", reason, None,
                       {"status": "superseded"}, at)

    def _source_changed(self, db, workspace_id, memory_id, at):
        sources = db.execute("""
            SELECT s.message_id, s.quote, msg.content AS original
            FROM memory_sources s JOIN memories m ON s.memory_id=m.id
            JOIN messages msg ON s.message_id=msg.id AND msg.workspace_id=m.workspace_id
            WHERE m.workspace_id=? AND m.id=? AND m.kind IN ('episode','fact','habit','agent_stance')
        """, (workspace_id, memory_id)).fetchall()
        ids = {s["message_id"] for s in sources}
        affected = {memory_id}
        disjoint = set()
        for source in sources:
            # 同一句话可以同时说猫名和电影。只关联同一条消息中共用引文的卡。
            siblings = db.execute("""
                SELECT m.*, s.quote FROM memory_sources s JOIN memories m ON s.memory_id=m.id
                WHERE m.workspace_id=? AND s.message_id=? AND m.id<>?
                  AND m.kind IN ('episode','fact','habit') AND m.status IN ('active','archived')
                  AND NOT EXISTS (SELECT 1 FROM memory_changes h WHERE h.memory_id=m.id
                      AND h.action='user_edited' AND json_type(h.after_json,'$.content') IS NOT NULL)
            """, (workspace_id, source["message_id"], memory_id)).fetchall()
            for row in siblings:
                # Do not return the full message after removing one fact. Only an
                # independently quoted, unambiguous span may still be used.
                original = source["original"]
                left, right = source["quote"], row["quote"]
                if left and right and original.count(left) == original.count(right) == 1:
                    i, j = original.index(left), original.index(right)
                    if i + len(left) <= j or j + len(right) <= i:
                        disjoint.add(row["id"])
                a, b = normalized(source["quote"]), normalized(row["quote"])
                if not a or not b or (a not in b and b not in a):
                    continue
                affected.add(row["id"])
                self._retire(db, workspace_id, row["id"], "同一段原话已被改动或撤回", at)
                self.record_rejection(db, workspace_id, dict(row), "同源旧卡不再沿用", at)
        # 兄弟卡也可能有多个出处，其派生印象和助手观点一并检查。
        ids.update(r["message_id"] for r in db.execute("""
            SELECT s.message_id FROM memory_sources s JOIN memories m ON m.id=s.memory_id
            WHERE m.workspace_id=? AND m.kind='episode' AND m.id IN (SELECT value FROM json_each(?))
        """, (workspace_id, dumps(list(affected)))))
        self.invalidate_stances(db, workspace_id, ids, affected, at)
        self.invalidate_impressions(db, workspace_id, ids, at)
        db.execute("DELETE FROM profile_signals WHERE message_id IN (SELECT value FROM json_each(?))",
                   (dumps(list(ids)),))
        # 若空间使用整体认识协同策略，仅阻断受影响的来源消息并清空旧摘要标脏重算（绝不抹除无关早期历史）。
        ws_row = db.execute("SELECT strategy FROM workspaces WHERE id=?", (workspace_id,)).fetchone()
        if ws_row and ws_row["strategy"] == "holistic" and ids:
            self.store.log(
                db, workspace_id, None, "holistic_source_blocked",
                "来源卡片已更正、撤回或删除，仅阻断对应旧原话进入整体认识与翻库",
                None, {"memory_id": memory_id, "message_ids": sorted(ids),
                       "disjoint_card_ids": sorted(disjoint - affected)}, at,
            )
        db.execute(
            """UPDATE holistic_state
               SET user_model='', relationship_model='', self_model='', recent_digest='',
                   evidence_json='[]', claims_json='[]', last_reviewed_msg_rowid=0, dirty=1, batch_pending=0, updated_at=?
               WHERE workspace_id=?""", (at, workspace_id),
        )
        # 独立于卡片的边界。以后删除旧卡不能令更早的聊天重新进入上下文。
        self.store.log(db, workspace_id, None, "context_reset", "来源变更，重新开始近期上下文", at=at)
        db.execute("UPDATE workspaces SET summary='',summary_dirty=1 WHERE id=?", (workspace_id,))
        # 更正、撤回或删卡后，时间轴只从新窗口边界开始，旧快照也不再复用。
        db.execute("DELETE FROM timeline_footprints WHERE workspace_id=?", (workspace_id,))

    def ingest(self, workspace_id, message_id, candidates, auto_confirm=False, embeddings=None, *, habit_report=None, allow_retract: bool = True):
        message = self.store.one("SELECT * FROM messages WHERE id=? AND workspace_id=? AND role='user'", (message_id, workspace_id))
        if not message:
            raise ValueError("记忆只能关联当前空间的用户原文。")
        changed, rejected = [], []
        at = self.store.now(workspace_id)
        original = message["content"]
        temporary = is_temporary_habit_request(original)
        candidates, alignment = align_listening(
            candidates, original, temporary, any(cue in original for cue in RETELLING_CUES)
        )
        if habit_report is not None:
            habit_report.update(alignment=alignment, decisions=[], temporary=temporary)
        for idx, candidate in enumerate(candidates):
            embedding_vec = embeddings[idx] if embeddings and idx < len(embeddings) else None
            decision = {}
            if habit_report is not None and candidate.kind == "habit":
                decision = {"key": candidate.key, "decision": "rejected"}
                habit_report["decisions"].append(decision)
            # 精确引文是最低来源门槛，不等于内容已经完成语义事实校验。
            if not candidate.evidence_quote.strip() or candidate.evidence_quote.strip() not in message["content"]:
                rejected.append("抽取引文不在用户原文中，已拒绝写入。")
                continue
            habit_mode = ""
            if candidate.kind == "habit":
                if candidate.operation == "add" and temporary:
                    decision["decision"] = "current_turn_only"
                    rejected.append("当前表达限定为本次临时状态，本次不建立长期交流习惯。")
                    continue
                if any(word in message["content"] for word in EXPLICIT_HABIT_CUES):
                    habit_mode = "explicit"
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
            if candidate.operation == "retract" and not allow_retract:
                rejected.append("本轮未获得本地确认的撤回授权，已拦截模型自动撤卡操作。")
                continue
            added = False
            retelling = candidate.is_retelling or any(cue in message["content"] for cue in RETELLING_CUES)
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
                    self._source_changed(db, workspace_id, candidate.target_id, at)
                    db.execute("UPDATE memories SET status=?,updated_at=? WHERE id=?", (status, at, candidate.target_id))
                    self.store.log(db, workspace_id, candidate.target_id, status, "用户明确更正或撤回", dict(target), {"status": status, "source_message_id": message_id}, at)
                    self.record_rejection(db, workspace_id, dict(target), f"用户明确{status}旧记忆", at)
                    if status == "retracted":
                        decision["decision"] = "retracted"
                        db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                        changed.append(candidate.target_id)
                        continue
                existing = db.execute("SELECT * FROM memories WHERE workspace_id=? AND kind=? AND memory_key=? AND status IN ('active','archived') ORDER BY rowid DESC LIMIT 1", (workspace_id, candidate.kind, candidate.key)).fetchone() if candidate.operation == "add" else None
                if existing:
                    memory_id = existing["id"]
                    new_source_id = uid()
                    # 同一消息、同一经历的复述只关联来源，不自动强化。
                    added = db.execute("INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,NULL,0)", (new_source_id, memory_id, message_id, candidate.evidence_quote)).rowcount
                    decision["decision"] = "duplicate" if not added else ("retelling" if retelling else "linked")
                    if added:
                        self.store.log(db, workspace_id, memory_id, "source_linked", "补充来源；待检查是否为独立新事件", None, {"message_id": message_id}, at)
                else:
                    decision["decision"] = "created"
                    if candidate.operation == "add" and candidate.kind == "episode" and retelling:
                        rejected.append("复述没有匹配到原经历，不另算一次新经历。")
                        continue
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
            if auto_confirm and added and not retelling:
                decision["decision"] = self._auto_confirm_if_independent(workspace_id, memory_id, message)
            if habit_report is not None and candidate.kind == "habit":
                decision["mode"] = self.get(workspace_id, memory_id)["habit_mode"]
        return changed, rejected

    def _auto_confirm_if_independent(self, workspace_id, memory_id, new_message):
        sources = self.store.rows("""
            SELECT s.id, s.message_id, s.independent, s.event_id, m.session_id, m.created_at
            FROM memory_sources s JOIN messages m ON m.id = s.message_id
            WHERE s.memory_id=? AND m.workspace_id=? ORDER BY m.rowid ASC
        """, (memory_id, workspace_id))
        if len(sources) < 2:
            return "first_source"
        # 若首条来源尚未建立事件锚点，先为其建立初始锚点（首条确认不增加强度）。
        if not any(s["independent"] for s in sources):
            first = sources[0]
            self.confirm_evidence(workspace_id, memory_id, first["id"], f"auto:{first['session_id'][:8]}:{first['created_at'][:10]}")
            sources = self.store.rows("""
                SELECT s.id, s.message_id, s.independent, s.event_id, m.session_id, m.created_at
                FROM memory_sources s JOIN messages m ON m.id = s.message_id
                WHERE s.memory_id=? AND m.workspace_id=? ORDER BY m.rowid ASC
            """, (memory_id, workspace_id))
        confirmed = [s for s in sources if s["independent"]]
        target = next((s for s in sources if s["message_id"] == new_message["id"] and not s["independent"]), None)
        if not confirmed or not target:
            return "duplicate"
        last_ind = confirmed[-1]
        elapsed_hours = (datetime.fromisoformat(new_message["created_at"]) - datetime.fromisoformat(last_ind["created_at"])).total_seconds() / 3600
        # 会话窗口只是 UI 分栏，不作为独立事件依据；仅按真实时间间隔（>=12h）判定独立再提及。
        if elapsed_hours >= INDEPENDENT_GAP_HOURS:
            self.confirm_evidence(workspace_id, memory_id, target["id"], f"auto:{new_message['created_at'][:13]}:{target['id'][:8]}")
            return "reinforced"
        return "too_soon"

    def find_consolidation_candidates(self, workspace_id, threshold=CONSOLIDATION_THRESHOLD):
        """按首条来源时间贪心选择间隔足够远的不同经历。避免多开窗口、同卡多引文凑次数。"""
        rows = self.store.rows("""
            SELECT m.*, MIN(msg.created_at) AS source_created_at
            FROM memories m JOIN memory_sources s ON s.memory_id=m.id
            JOIN messages msg ON msg.id=s.message_id AND msg.workspace_id=m.workspace_id
            WHERE m.workspace_id=? AND m.kind='episode' AND m.consolidated=0
              AND m.status IN ('active','archived') AND msg.role='user'
            GROUP BY m.id ORDER BY source_created_at, m.rowid
        """, (workspace_id,))
        now_iso = self.store.now(workspace_id)
        by_topic = defaultdict(list)
        for raw in rows:
            src_time = datetime.fromisoformat(raw.pop("source_created_at"))
            episode = self._hydrate(raw, now_iso)
            for topic in dict.fromkeys(episode["topics"]):
                if topic not in {"情绪", "交流"}:
                    by_topic[topic].append((src_time, episode))
        ready = []
        used = set()
        for topic, items in by_topic.items():
            episodes, last_time = [], None
            for src_time, episode in items:
                if episode["id"] in used:
                    continue
                if last_time and (src_time - last_time).total_seconds() < INDEPENDENT_GAP_HOURS * 3600:
                    continue
                episodes.append(episode)
                last_time = src_time
                if len(episodes) == 8:  # 与模型接收的经历数上限一致
                    break
            if len(episodes) >= threshold:
                ready.append((topic, episodes))
                used.update(ep["id"] for ep in episodes)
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
        source_rows = self.store.rows(f"""
            SELECT s.memory_id, s.message_id, s.quote FROM memory_sources s
            JOIN memories m ON m.id=s.memory_id WHERE m.workspace_id=? AND m.kind='episode'
              AND s.memory_id IN ({placeholders}) ORDER BY s.rowid
        """, (workspace_id, *episode_ids))
        # 一张经历只投一票。手工修改的卡仅使用修订内容，不再从旧引文推导线索。
        edited = {r["memory_id"] for r in self.store.rows(f"""
            SELECT memory_id FROM memory_changes WHERE workspace_id=? AND action='user_edited'
              AND memory_id IN ({placeholders}) AND json_type(after_json,'$.content') IS NOT NULL
        """, (workspace_id, *episode_ids))}
        evidence = {ep["id"]: ep["content"] for ep in episodes if ep["id"] in edited}
        for row in source_rows:
            evidence.setdefault(row["memory_id"], row["quote"])
        cue = recurring_situation(evidence.values())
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
                    strength_at=?, updated_at=?, status='active', embedding_json=?
                    WHERE id=? AND workspace_id=?
                """, (item.content, item.scope or topic, item.importance, new_base, new_half_life, at, at, emb_json, memory_id, workspace_id))
                action = "consolidated_updated"
                # 新一轮只总结本次送入的素材，不能沿用上个版本的引文。
                db.execute("DELETE FROM memory_sources WHERE memory_id=?", (memory_id,))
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
            db.execute("UPDATE memories SET interaction_note=? WHERE id=?", (cue, memory_id))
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

    @staticmethod
    def _hours_gap(later_iso: str, earlier_iso: str) -> float:
        later = datetime.fromisoformat(later_iso)
        earlier = datetime.fromisoformat(earlier_iso)
        if (later.tzinfo is None) != (earlier.tzinfo is None):
            later = later.replace(tzinfo=None)
            earlier = earlier.replace(tzinfo=None)
        return (later - earlier).total_seconds() / 3600.0

    @staticmethod
    def _apply_confirm_formula(old_mem: dict, existing_independent_count: int) -> tuple[float, float, str]:
        """复用既有强化公式（confirm_evidence 与后台复盘独立事件共用，不另造第二套公式）。"""
        gain = 0.22 / (1 + existing_independent_count)
        value = min(1.0, old_mem["strength"] + gain)
        if old_mem.get("habit_mode") == "tentative":
            value = max(CONFIRMED_HABIT_MIN_STRENGTH, value)
            new_half_life = min(180.0, max(CONFIRMED_HABIT_MIN_HALF_LIFE_DAYS, old_mem["half_life_days"] * 2.5))
            new_mode = "confirmed"
        else:
            new_half_life = min(180.0, old_mem["half_life_days"] * 1.2)
            new_mode = old_mem.get("habit_mode", "")
        return value, new_half_life, new_mode

    def upsert_holistic_episode(
        self,
        workspace_id: str,
        *,
        key: str,
        content: str,
        verified_quotes: list[dict],
        event_id: str = "",
        kind: str = "episode",
        evidence_mode: str = "same_event",
        scope: str = "",
        importance: float = 0.55,
        casual_decay: bool = False,
        topics: list[str] | None = None,
        at: str | None = None,
        connection=None,
    ) -> dict | None:
        """由定期复盘将原话归并写入/更新为底层卡片；显式标记 new_independent_event 且通过服务端防线时复用既有公式强化。

        - same_event（默认）：多条原话共享同一 event_id，不增加独立强化次数；不覆盖手改正文或突破拒绝黑名单。
        - new_independent_event：仅当匹配已有卡、非复述、无消息重叠、event_id 独立且距上次独立事件 >=12 小时时，
          复用 confirm_evidence 的保持强度与半衰期公式强化（多条原话同属该新事件只计 1 次独立证据）。
        """
        if not verified_quotes or not key.strip() or not content.strip():
            return None
        stamp = at or self.store.now(workspace_id)
        if kind not in {"episode", "fact", "habit"}:
            kind = "episode"
        ev_mode = "new_independent_event" if evidence_mode == "new_independent_event" else "same_event"
        transaction = self.store.connect() if connection is None else nullcontext(connection)
        blocked = self.is_rejected_backflow(workspace_id, kind, key, content)
        if blocked:
            msg = f"复盘归并经历「{key}」与已否决记忆高度重合，已阻止回流写入。"
            with transaction as db:
                self.store.log(
                    db, workspace_id, None, "backflow_blocked", msg,
                    {"candidate_kind": kind, "candidate_key": key, "candidate_content": content[:120]},
                    {"rejection_id": blocked["id"]}, stamp,
                )
            return None

        # Inspect the real rows even for internal callers. Never trust a generated
        # timestamp, a second quote for the same slot, or a foreign workspace id.
        evidence = {}
        for item in verified_quotes:
            mid = item.get("message_id")
            quote = (item.get("quote") or "").strip()
            if not mid or not quote or (mid in evidence and evidence[mid] != quote):
                return None
            evidence[mid] = quote
        rows = self.store.rows(
            """SELECT id, content, created_at, session_id FROM messages
               WHERE workspace_id=? AND role='user' AND id IN (SELECT value FROM json_each(?))
               ORDER BY created_at, rowid""", (workspace_id, dumps(list(evidence))),
        )
        if len(rows) != len(evidence) or any(evidence[row["id"]] not in row["content"] for row in rows):
            return None
        ordered_quotes = [{"message_id": row["id"], "quote": evidence[row["id"]]} for row in rows]
        earliest_at, latest_at = rows[0]["created_at"], rows[-1]["created_at"]
        key, content = key.strip()[:100], content.strip()[:600]
        ev_id = (event_id or "").strip()[:80] or f"holistic_ev:{normalized(key)[:24]}:{earliest_at[:10]}"
        clean_topics = [str(t).strip()[:32] for t in (topics or []) if str(t).strip()][:8] or topic_tags(content)
        imp = max(0.0, min(1.0, float(importance)))

        with transaction as db:
            existing = db.execute(
                """SELECT * FROM memories
                   WHERE workspace_id=? AND kind=? AND memory_key=? AND status IN ('active','archived')
                   ORDER BY rowid DESC LIMIT 1""", (workspace_id, kind, key),
            ).fetchone()

            # Sharing a message alone is insufficient. Only absorb an unambiguous
            # single-source episode with the same verbatim span. A fact or habit
            # can share the sentence and still have an independent lifetime.
            covered_fragments = []
            if kind == "episode" and len(evidence) > 1:
                candidates = db.execute(
                    """SELECT m.id, m.content, s.message_id, s.quote FROM memory_sources s
                       JOIN memories m ON m.id=s.memory_id
                       WHERE m.workspace_id=? AND m.kind='episode'
                         AND m.status IN ('active','archived') AND m.memory_key<>?
                         AND s.message_id IN (SELECT value FROM json_each(?))
                         AND NOT EXISTS (SELECT 1 FROM memory_sources x
                                         WHERE x.memory_id=m.id AND x.id<>s.id)
                         AND NOT EXISTS (SELECT 1 FROM memory_changes h WHERE h.memory_id=m.id
                                         AND h.action='user_edited')""",
                    (workspace_id, key, dumps(list(evidence))),
                ).fetchall()
                counts = Counter(row["message_id"] for row in candidates)
                covered_fragments = [row for row in candidates
                                     if counts[row["message_id"]] == 1
                                     and row["quote"].strip() == evidence[row["message_id"]]]

            # Renaming a single-source episode is safe only for an exact unique
            # match. Never change an unrelated object's key or its source quote.
            if not existing and kind == "episode" and len(evidence) == 1:
                mid, quote = next(iter(evidence.items()))
                matches = db.execute(
                    """SELECT m.* FROM memories m JOIN memory_sources s ON s.memory_id=m.id
                       WHERE m.workspace_id=? AND m.kind=? AND m.status IN ('active','archived')
                         AND s.message_id=? AND s.quote=?
                         AND NOT EXISTS (SELECT 1 FROM memory_sources x
                                         WHERE x.memory_id=m.id AND x.id<>s.id)""",
                    (workspace_id, kind, mid, quote),
                ).fetchall()
                if len(matches) == 1:
                    existing = matches[0]

            if existing:
                memory_id = existing["id"]
                is_user_edited = bool(db.execute(
                    """SELECT 1 FROM memory_changes WHERE memory_id=? AND action='user_edited'
                       AND json_type(after_json, '$.content')='text'""",
                    (memory_id,),
                ).fetchone())
                sources = db.execute(
                    """SELECT s.id, s.message_id, s.quote, s.event_id, s.independent, m.created_at, m.session_id
                       FROM memory_sources s JOIN messages m ON m.id=s.message_id
                       WHERE s.memory_id=? AND m.workspace_id=?
                       ORDER BY m.created_at ASC, m.rowid ASC""",
                    (memory_id, workspace_id),
                ).fetchall()
                overlap = [s for s in sources if s["message_id"] in evidence]
                if any(s["quote"].strip() != evidence[s["message_id"]] for s in overlap):
                    return None

                if ev_mode == "new_independent_event":
                    # 重试/重复复盘同一消息或同一 event_id 绝不强化
                    if overlap or any(s["event_id"] and s["event_id"] == ev_id for s in sources):
                        row = db.execute("SELECT * FROM memories WHERE id=? AND workspace_id=?", (memory_id, workspace_id)).fetchone()
                        return self._hydrate(dict(row), stamp)
                    is_retelling = any(any(cue in row["content"] for cue in RETELLING_CUES) for row in rows)
                    if is_retelling:
                        added_count = 0
                        for q in ordered_quotes:
                            added_count += db.execute(
                                "INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,?,0)",
                                (uid(), memory_id, q["message_id"], q["quote"], ev_id),
                            ).rowcount
                        if added_count:
                            self.store.log(
                                db, workspace_id, memory_id, "source_linked",
                                "复述旧事不计为新的独立事件，仅补充来源不强化",
                                None, {"event_id": ev_id, "added_sources": added_count}, stamp,
                            )
                        row = db.execute("SELECT * FROM memories WHERE id=? AND workspace_id=?", (memory_id, workspace_id)).fetchone()
                        return self._hydrate(dict(row), stamp)
                    confirmed = [s for s in sources if s["independent"]]
                    if not confirmed and sources:
                        first_src = sources[0]
                        anchor_ev = first_src["event_id"] or f"auto:{first_src['session_id'][:8]}:{first_src['created_at'][:10]}"
                        db.execute("UPDATE memory_sources SET independent=1, event_id=? WHERE id=?", (anchor_ev, first_src["id"]))
                        self.store.log(
                            db, workspace_id, memory_id, "evidence_confirmed",
                            "为首条来源建立初始事件锚点（不增加强度）",
                            {"strength": existing["base_strength"]},
                            {"event_id": anchor_ev},
                            stamp,
                        )
                        confirmed = [first_src]
                    last_ind_at = max(s["created_at"] for s in confirmed) if confirmed else earliest_at
                    elapsed_hours = self._hours_gap(earliest_at, last_ind_at)
                    if not confirmed or elapsed_hours < INDEPENDENT_GAP_HOURS:
                        added_count = 0
                        for q in ordered_quotes:
                            added_count += db.execute(
                                "INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,?,0)",
                                (uid(), memory_id, q["message_id"], q["quote"], ev_id),
                            ).rowcount
                        if added_count:
                            self.store.log(
                                db, workspace_id, memory_id, "source_linked",
                                "距上次独立事件不足 12 小时，仅补充来源不强化",
                                None, {"event_id": ev_id, "elapsed_hours": round(elapsed_hours, 2), "added_sources": added_count}, stamp,
                            )
                        row = db.execute("SELECT * FROM memories WHERE id=? AND workspace_id=?", (memory_id, workspace_id)).fetchone()
                        return self._hydrate(dict(row), stamp)
                    # 通过全部服务端防线：插入新独立事件来源（首条 independent=1，其余同事件 independent=0）并复用 confirm_evidence 公式
                    added_count = 0
                    first_inserted = False
                    for q in ordered_quotes:
                        ind_flag = 1 if not first_inserted else 0
                        rc = db.execute(
                            "INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,?,?)",
                            (uid(), memory_id, q["message_id"], q["quote"], ev_id, ind_flag),
                        ).rowcount
                        if rc:
                            added_count += rc
                            first_inserted = True
                    if added_count:
                        old_mem = self._hydrate(dict(existing), stamp)
                        value, new_half_life, new_mode = self._apply_confirm_formula(old_mem, len(confirmed))
                        if is_user_edited:
                            db.execute(
                                """UPDATE memories SET base_strength=?, half_life_days=?, habit_mode=?,
                                       strength_at=?, updated_at=?, status='active'
                                   WHERE id=? AND workspace_id=?""",
                                (value, new_half_life, new_mode, stamp, stamp, memory_id, workspace_id),
                            )
                        else:
                            db.execute(
                                """UPDATE memories SET content=?, scope=?, topics=?, embedding_json=NULL,
                                       base_strength=?, half_life_days=?, habit_mode=?,
                                       strength_at=?, updated_at=?, status='active'
                                   WHERE id=? AND workspace_id=?""",
                                (content, scope.strip()[:120] or existing["scope"], dumps(clean_topics),
                                 value, new_half_life, new_mode, stamp, stamp, memory_id, workspace_id),
                            )
                        self.store.log(
                            db, workspace_id, memory_id, "reinforced",
                            "后台复盘确认新的独立经历；相同事件标识只计一次",
                            {"strength": old_mem["strength"], "half_life_days": old_mem["half_life_days"], "habit_mode": old_mem.get("habit_mode", "")},
                            {"strength": value, "half_life_days": new_half_life, "event_id": ev_id, "elapsed_hours": round(elapsed_hours, 2), "added_sources": added_count},
                            stamp,
                        )
                        db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
                else:
                    if is_user_edited:
                        return None
                    if not overlap and not (event_id and any(s["event_id"] == ev_id for s in sources)):
                        return None
                    added_count = 0
                    for q in ordered_quotes:
                        added_count += db.execute(
                            "INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,?,0)",
                            (uid(), memory_id, q["message_id"], q["quote"], ev_id),
                        ).rowcount
                    if content != existing["content"] or key != existing["memory_key"] or added_count:
                        db.execute(
                            """UPDATE memories SET memory_key=?,content=?,scope=?,topics=?,updated_at=?,
                                   embedding_json=NULL,interaction_note='',emotion='',event_time=NULL
                               WHERE id=? AND workspace_id=?""",
                            (key, content, scope.strip()[:120] or existing["scope"], dumps(clean_topics),
                             stamp, memory_id, workspace_id),
                        )
                        self.store.log(
                            db, workspace_id, memory_id, "holistic_episode_merged",
                            "原话核对后更新同一事件，不额外强化",
                            {"content": existing["content"]},
                            {"content": content[:240], "event_id": ev_id, "added_sources": added_count},
                            stamp,
                        )
                        db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))
            else:
                memory_id = uid()
                if kind == "habit":
                    has_explicit = any(any(word in r["content"] for word in EXPLICIT_HABIT_CUES) for r in rows)
                    habit_mode = "explicit" if has_explicit else "tentative"
                else:
                    habit_mode = ""
                if kind == "habit" and habit_mode == "tentative":
                    initial = TENTATIVE_HABIT_STRENGTH
                    half_life = TENTATIVE_HABIT_HALF_LIFE_DAYS
                else:
                    initial = 0.35 + 0.65 * imp
                    half_life = 3 + 27 * imp
                # 仅新版、无持续事项的低价值新经历。保留原话，归档后可按需翻查。
                if casual_decay and kind == "episode" and imp <= 0.25:
                    half_life = (1 + 20 * imp) / 24
                initial_str = strength({"base_strength": initial, "half_life_days": half_life, "strength_at": latest_at}, stamp)
                initial_status = "archived" if initial_str < ARCHIVE_THRESHOLD else "active"
                db.execute(
                    """INSERT INTO memories(
                        id,workspace_id,kind,memory_key,content,topics,emotion,scope,interaction_note,habit_mode,
                        consolidated,embedding_json,importance,confidence,event_time,base_strength,half_life_days,
                        strength_at,status,created_at,updated_at,supersedes)
                        VALUES(?,?,?,?,?,?, '', ?, '', ?, 0, NULL, ?, 0.85, NULL, ?, ?, ?, ?, ?, ?, NULL)""",
                    (
                        memory_id, workspace_id, kind, key.strip()[:100], content.strip()[:600],
                        dumps(clean_topics), scope.strip()[:120], habit_mode, imp,
                        initial, half_life, latest_at, initial_status, earliest_at, stamp,
                    ),
                )
                for idx, q in enumerate(ordered_quotes):
                    db.execute(
                        "INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?,?,?)",
                        (uid(), memory_id, q["message_id"], q["quote"], ev_id, 1 if idx == 0 else 0),
                    )
                self.store.log(
                    db, workspace_id, memory_id, "holistic_episode_created",
                    f"复盘将 {len(ordered_quotes)} 条关联原话整理为同一经历卡（event_id={ev_id}）",
                    None,
                    {"content": content.strip()[:240], "event_id": ev_id, "source_count": len(ordered_quotes), "importance": imp, "status": initial_status},
                    stamp,
                )
                db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))

            # 把已被本次完整归并卡完全覆盖的逐轮零散旧卡标为 superseded（保留完整溯源且不封堵有效原话）
            for frag in covered_fragments:
                db.execute(
                    "UPDATE memories SET status='superseded', updated_at=? WHERE id=? AND workspace_id=?",
                    (stamp, frag["id"], workspace_id),
                )
                self.store.log(
                    db, workspace_id, frag["id"], "holistic_episode_consolidated",
                    f"该单轮零散卡已被复盘完整经历卡（{key}）吸收归并",
                    {"content": frag["content"][:200]},
                    {"merged_into": memory_id, "event_id": ev_id},
                    stamp,
                )
            row = db.execute("SELECT * FROM memories WHERE id=? AND workspace_id=?", (memory_id, workspace_id)).fetchone()
            return self._hydrate(dict(row), stamp)

    def maintain(self, workspace_id, advance_days=0):
        workspace = self.store.workspace(workspace_id)
        if advance_days:
            with self.store.connect() as db:
                db.execute("UPDATE workspaces SET clock_days=clock_days+? WHERE id=?", (advance_days, workspace_id))
                self.store.log(db, workspace_id, None, "clock_advanced", "研究者显式推进模拟时间", None, {"days": advance_days})
        if workspace["strategy"] not in {"lifecycle", "holistic"}:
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

    def attach_recall_quotes(self, workspace_id, records, *, allowed_message_ids=None):
        """只为追问附原话。用户已经手改的卡以修订文本为准，不能重新展示被纠正的引文。"""
        cards = {m["id"]: m for m in records if m["kind"] in {"episode", "fact"}
                 and m["status"] in {"active", "archived"}}
        if not cards:
            return
        rows = self.store.rows("""
            SELECT s.memory_id, s.message_id, s.quote, msg.content, msg.created_at
            FROM memory_sources s JOIN messages msg ON msg.id=s.message_id
            JOIN memories m ON m.id=s.memory_id AND m.workspace_id=msg.workspace_id
            WHERE msg.workspace_id=? AND msg.role='user' AND m.status IN ('active','archived')
              AND m.id IN (SELECT value FROM json_each(?))
              AND NOT EXISTS (SELECT 1 FROM memory_changes c WHERE c.memory_id=m.id
                    AND c.action='user_edited' AND json_type(c.after_json,'$.content') IS NOT NULL)
            ORDER BY msg.created_at, msg.rowid
        """, (workspace_id, dumps(list(cards))))
        for row in rows:
            if allowed_message_ids is not None and row["message_id"] not in allowed_message_ids:
                continue
            card = cards.get(row["memory_id"])
            quote = row["quote"].strip()
            if card and quote and quote in row["content"]:
                # 较长的来源保留在溯源页，不用截断的引文充当完整证据。
                if len(quote) <= 600:
                    card["source_quote"] = quote
                    card["source_message_id"] = row["message_id"]
                    card["source_date"] = row["created_at"][:10]
                del cards[row["memory_id"]]

    def retrieve(
        self, workspace_id, query, include_habits=True, budget=CONTEXT_BYTES,
        exclude_message_id=None, query_embedding=None, allow_archived_recall=True,
        *,
        episode_admission_seed: str | None = None,
        session_id: str | None = None,
        cooldown_turns: int = SESSION_RECALL_COOLDOWN_TURNS,
        cooldown_hours: float = SESSION_RECALL_COOLDOWN_HOURS,
        report: dict | None = None,
        for_reply: bool = False,
        record_usage: bool = True,
    ):
        """带种子时对日常单次经历启用概率准入，带 session_id 时启用会话冷却，省略参数可重放原策略。"""
        self.maintain(workspace_id)
        at = self.store.now(workspace_id)
        all_memories = self.list(workspace_id)
        explicit_recall = is_explicit_recall_query(query)
        if explicit_recall:
            self.attach_recall_quotes(workspace_id, all_memories)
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
        recall_checks = []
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
            if explicit_recall and memory["kind"] in {"episode", "fact"}:
                memory["recall_anchor"] = _recall_anchor(query, memory)
                if memory["recall_anchor"]:
                    related = max(related, 0.20)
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
                anchor = memory["kind"] in {"episode", "fact"} and _recall_anchor(query, memory)
                memory["recall_anchor"] = anchor
                recall_checks.append({"id": memory["id"], "raw_relevance": round(related, 4),
                                      "anchor": anchor, "eligible": bool(anchor or related >= 0.18)})
                if anchor:
                    related = max(related, 0.20)
                if related < 0.18:
                    continue
                memory["relevance"] = round(related, 4)
                memory["score"] = round(0.75 * related + 0.25 * memory["importance"], 4)
                memory["recalled_from_archive"] = True
                archived_hits.append(memory)
            earliest = re.search(r"最早|第一次|earliest|\bfirst\b|最初", query, re.I)
            latest = re.search(r"最近一次|上次|most recent|\blast\b|前回", query, re.I)

            def recall_priority(item):
                exact = item.get("recall_anchor", False)
                moment = datetime.fromisoformat(item["created_at"])
                when = (moment.toordinal(), moment.hour, moment.minute, moment.second, moment.microsecond)
                order = 0
                if exact and earliest:
                    order = tuple(-x for x in when)
                elif exact and latest:
                    order = when
                return exact, order, item["score"]

            # 有原话直接命中时，不为填满两个位置而再加一条仅凭大类相似的旧事。
            if any(item["recall_anchor"] for item in archived_hits):
                archived_hits = [item for item in archived_hits if item["recall_anchor"]]
            archived_hits.sort(key=recall_priority, reverse=True)
            candidates.extend(archived_hits[:2])
            candidates.sort(key=recall_priority, reverse=True)
        duplicate_ids = set()
        text, chosen = pack_reply(candidates, budget, query=query, duplicates=duplicate_ids) if for_reply else pack(candidates, budget)
        suppressed_counts["duplicate_quote"] = len(duplicate_ids)
        chosen_ids = {m["id"] for m in chosen}
        for candidate in candidates:
            if candidate["id"] not in chosen_ids and candidate["id"] not in duplicate_ids:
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
                "archive_checks": recall_checks,
                "cooled_ids_count": len(cooled_ids),
                "suppressed_counts": suppressed_counts,
                "suppressed_samples": suppressed_samples[:8],
            })
        if not record_usage:
            return text, chosen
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
                if explicit_recall and normalized(query) != normalized(memory["content"]):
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
            "query": query,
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
        for_reply: bool = False,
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

        if prepared["explicit_recall"] or any(m.get("recalled_from_archive") for m in picked):
            self.attach_recall_quotes(workspace_id, picked)
            picked.sort(key=lambda m: bool(m.get("source_quote")), reverse=True)
        duplicate_ids = set()
        text, chosen = pack_reply(picked, budget, query=prepared["query"], duplicates=duplicate_ids) if for_reply else pack(picked, budget)
        suppressed_counts["duplicate_quote"] = len(duplicate_ids)
        chosen_ids = {m["id"] for m in chosen}
        for candidate in picked:
            if candidate["id"] not in chosen_ids and candidate["id"] not in duplicate_ids:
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
            if "content" in values or values.get("status") == "retracted":
                self._source_changed(db, workspace_id, memory_id, at)
            for key, value in values.items():
                db.execute(f"UPDATE memories SET {key}=?,updated_at=? WHERE id=? AND workspace_id=?", (value, at, memory_id, workspace_id))
            if "content" in values:
                self.record_rejection(db, workspace_id, old, "用户已改写旧内容", at)
                db.execute("""UPDATE memories SET embedding_json=?,interaction_note='',emotion='',event_time=NULL,
                           topics=?,consolidated=0 WHERE id=? AND workspace_id=?""",
                           (dumps(embedding) if embedding else None, dumps(topic_tags(values["content"])), memory_id, workspace_id))
            if values.get("status") == "active":
                db.execute("UPDATE memories SET base_strength=?,strength_at=? WHERE id=?", (max(0.5, old["strength"]), at, memory_id))
                if "content" not in values:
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
            self._source_changed(db, workspace_id, memory_id, at)
            self.record_rejection(db, workspace_id, old, "用户主动删除记忆卡片", at)
            db.execute("DELETE FROM memories WHERE id=? AND workspace_id=?", (memory_id, workspace_id))
            db.execute("UPDATE workspaces SET summary='',summary_dirty=1 WHERE id=?", (workspace_id,))
            self.store.log(
                db, workspace_id, None, "deleted", "删除卡片并重建后续生成窗口；原始聊天仍保留",
                {"id": memory_id, "kind": old["kind"], "content": old["content"]}, {"memory_id": memory_id}, at,
            )
        return old

    def retract_single_source_cards_for_messages(
        self,
        workspace_id: str,
        message_ids: set[str] | list[str],
        reason: str = "用户自然语言要求撤回该来源经历",
        *,
        at: str | None = None,
        connection=None,
    ) -> list[str]:
        """仅撤回全部来源都落入指定被排除消息集合中的卡片，不误伤拥有其他独立来源的卡片。"""
        target_ids = {str(mid) for mid in (message_ids or []) if str(mid)}
        if not target_ids:
            return []
        stamp = at or self.store.now(workspace_id)
        retracted: list[str] = []

        def _run(db):
            rows = db.execute(
                """SELECT m.* FROM memories m
                   WHERE m.workspace_id=? AND m.status IN ('active', 'archived')
                     AND EXISTS (
                       SELECT 1 FROM memory_sources s
                       WHERE s.memory_id=m.id AND s.message_id IN (SELECT value FROM json_each(?))
                     )""",
                (workspace_id, dumps(sorted(target_ids))),
            ).fetchall()
            for r in rows:
                card = dict(r)
                src_mids = {
                    sr["message_id"]
                    for sr in db.execute("SELECT message_id FROM memory_sources WHERE memory_id=?", (card["id"],)).fetchall()
                }
                if src_mids and src_mids.issubset(target_ids):
                    db.execute(
                        "UPDATE memories SET status='retracted', updated_at=? WHERE id=? AND workspace_id=?",
                        (stamp, card["id"], workspace_id),
                    )
                    self.record_rejection(db, workspace_id, card, reason, stamp)
                    self.store.log(
                        db, workspace_id, card["id"], "retracted", reason,
                        {"status": card["status"], "content": card["content"][:200]},
                        {"status": "retracted", "message_ids": sorted(target_ids)},
                        stamp,
                    )
                    retracted.append(card["id"])
            if retracted:
                db.execute("UPDATE workspaces SET summary_dirty=1 WHERE id=?", (workspace_id,))

        if connection is not None:
            _run(connection)
        else:
            with self.store.connect() as db:
                _run(db)
        return retracted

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
                value, new_half_life, new_mode = self._apply_confirm_formula(old, count)
                db.execute("UPDATE memories SET base_strength=?,half_life_days=?,habit_mode=?,strength_at=?,updated_at=?,status='active' WHERE id=?",
                           (value, new_half_life, new_mode, at, at, memory_id))
                action = "reinforced"
            else:
                value = old["strength"]
                action = "evidence_confirmed"
            self.store.log(db, workspace_id, memory_id, action, "确认不同独立经历；相同事件标识只计一次", {"strength": old["strength"], "habit_mode": old.get("habit_mode", "")}, {"strength": value, "event_id": event_id}, at)
        return self.get(workspace_id, memory_id)
