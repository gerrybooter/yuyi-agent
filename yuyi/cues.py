"""把有原话支撑的相处线索与具体的聊天内容分开。这里不生成回复。"""
import re

from .models import Candidate

LISTEN_KEY = "communication:listen_first"
_LISTEN = re.compile(r"先听我|听我说完|先倾听|(?:别|不要|不想|不希望).{0,8}(?:给建议|分析|列清单|说教|讲道理)"
                     r"|一上来.{0,9}(?:建议|清单|分析).{0,7}(?:头大|反感|烦|累|不喜欢)")
_VENT = re.compile(r"吐(?:个)?槽|倾诉|烦恼|诉苦|心累|烦心事|好烦|心烦|头大")
_OTHER = re.compile(r"代入|比如|例如|假设|翻译|转述|复述|朋友说|他对我|她对我|[“”「」\"]"
                    r"|不(?:要|用|想).{0,3}(?:先听|倾听)|直接给我建议|不想吐槽")
_LISTEN_CONTENT = re.compile(r"倾听|听我|先听|吐槽|说教|先别分析|别急着给建议")


def listening_feedback(text):
    """仅在中文原话同时涉及倾诉和具体的回应要求时，补充缺失的偏好候选。"""
    return bool(_VENT.search(text) and _LISTEN.search(text) and not _OTHER.search(text))


def listening_candidate(text):
    return Candidate(
        kind="habit", key=LISTEN_KEY, evidence_quote=text,
        content="在倾诉烦恼时，用户希望先被倾听；主动要建议时再讨论办法。",
        topics=["情绪", "交流"], scope="倾诉烦恼", importance=0.65, confidence=0.8,
    )


def align_listening(candidates, text, temporary, retelling):
    """仅归一同方向的倾听偏好。保留原顺序，避免错配原有向量。"""
    rows = list(candidates)
    if temporary or any(c.operation != "add" for c in rows) or not listening_feedback(text):
        return rows, "unchanged"
    habits = [(i, c) for i, c in enumerate(rows) if c.kind == "habit"]
    for i, c in habits:
        if _LISTEN_CONTENT.search(c.content) and not _OTHER.search(c.content):
            rows[i] = c.model_copy(update={"key": LISTEN_KEY, "scope": "倾诉烦恼", "topics": ["情绪", "交流"]})
            return rows, "aligned" if c.key != LISTEN_KEY else "matched"
    if not habits and not retelling and len(text) <= 2000 and len(rows) < 6:
        rows.append(listening_candidate(text))
        return rows, "from_quote"
    return rows, "unchanged"


# 只保留多条独立经历反复支持的粗粒度情境，不直接把生成摘要中的专名送回对话。
_SITUATIONS = (
    ("时间紧", r"加班|忙得|忙到|赶工|赶进度|赶时间|来不及|残業|忙しく|overtime|in a rush|too busy"),
    ("期待", r"好期待|很期待|盼着|楽しみ|looking forward"),
    ("紧张", r"有点紧张|很紧张|好紧张|緊張して|nervous"),
    ("疲惫", r"好累|很累|累坏|累得|疲れた|exhausted|worn out"),
)


def recurring_situation(quotes):
    for tag, pattern in _SITUATIONS:
        matches = (re.search(pattern, q, re.I) and not re.search(
            r"没|不再|不用|并不|无需|never|not |ない", q, re.I
        ) for q in quotes)
        if sum(bool(match) for match in matches) >= 2:
            return tag
    return ""


_EN = {"工作":"work", "学习":"study", "饮食":"meals", "生活":"daily life", "兴趣":"interests",
       "时间紧":"time pressure", "期待":"anticipation", "紧张":"nervousness", "疲惫":"fatigue"}
_JA = {"工作":"仕事", "学习":"勉強", "饮食":"食事", "生活":"暮らし", "兴趣":"趣味",
       "时间紧":"時間の余裕がないこと", "期待":"楽しみにしていること", "紧张":"緊張", "疲惫":"疲れ"}


def impression_hint(record, query=""):
    topic = next((tag for tag in record.get("topics", []) if tag in _EN), "生活")
    cue = record.get("interaction_note")
    if cue not in {tag for tag, _ in _SITUATIONS}:
        cue = None
    if re.search(r"[\u3040-\u30ff]", query):
        return f"何度か出た話題は{_JA[topic]}" + (f"。{_JA[cue]}にも何度か触れた" if cue else "") + "。習慣と決めつけない。"
    if re.search("[a-zA-Z]", query) and not re.search(r"[\u3400-\u9fff]", query):
        return f"Recurring topic: {_EN[topic]}" + (f", sometimes involving {_EN[cue]}" if cue else "") + ". Do not assume a habit."
    return f"以前多次聊过{topic}" + (f"，有几次也提到{cue}" if cue else "") + "，不据此推断固定习惯。"
