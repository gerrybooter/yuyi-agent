"""从可撤销的用户证据生成短摘要。每次从来源重新计算，不把上次的推测写回历史。"""
from datetime import datetime, timedelta
import re

from .memory import INDEPENDENT_GAP_HOURS, RETELLING_CUES, is_explicit_recall_query, normalized

MIN_OBSERVATIONS = 3
OBSERVED_DAYS = 90
STATED_DAYS = 180
PROFILE_BYTES = 1200

# 这些是可观察的交流行为，不是对用户性格、身份或能力的判断。
SIGNALS = {
    "reasoning": ("approach", "重视推导、证据和前后一致", r"推导|证明.{0,6}(?:过程|步骤)|推出来|论据|有[何没]有?依据|证据|排除.{0,6}(?:解释|干扰)|因果关系|逻辑漏洞|show the proof|evidence|導出|根拠"),
    "examples": ("approach", "偏好实例、直觉和有画面感的解释", r"举.{0,4}例子|生活中.{0,4}例|打个比方|直观|直觉|讲个故事|用.{0,6}故事|concrete example|analogy|具体例|たとえ話"),
    "practical": ("approach", "在意能否动手实践、实际操作", r"实际操作|具体怎么做|动手|可运行的|实操|hands.on|step.by.step|実践"),
    "brief": ("rapport", "希望我们说话简短，先讲重点", r"简短|长话短说|先说结论|说重点|太啰嗦|keep it short|手短に"),
    "detail": ("rapport", "希望我们讲细一点，少省略过程", r"展开讲|详细讲|讲详细|不要省略|讲细一点|in detail|詳しく"),
    "candor": ("rapport", "希望我有独立判断，可以直接指出不同意见", r"别.{0,4}附和|别.{0,5}顺着我|直接指出|说实话|反驳我|challenge me|反論して"),
    "listen": ("rapport", "倾诉时更希望我先听，明确求助再给建议", r"先听我说|先倾听|别说教|不急着给建议|just listen|聞いてほしい"),
    "easy": ("taste", "偏爱轻松、无需费脑的选择", r"不想动脑|不费脑|放松|轻松|无厘头|easy.going|light.hearted|気楽"),
    "complex": ("taste", "喜欢有挑战、值得琢磨的选择", r"喜欢烧脑|喜欢.{0,5}解谜|逻辑严密|推理严谨|喜欢复杂|mind.bending|謎解き"),
    "character": ("taste", "看重人物和情感共鸣", r"人物塑造|人物关系|有共鸣|角色成长|character.driven|人間ドラマ"),
    "review": ("shared", "我们一起核查过论据、推导或方案", r"推导|证据|论据|反例|检查.{0,6}逻辑|推出来|排除.{0,6}解释|proof|evidence|根拠"),
    "explain": ("shared", "我们一起用具体例子理解过新概念", r"举.{0,4}例子|打个比方|用.{0,8}故事|生活中.{0,4}例|analog(?:y|ies)|具体例"),
    "revise": ("shared", "我们一起修改过文字或作品", r"润色|帮我改|看看.{0,6}草稿|改写|rewrite|revise|添削"),
    "debug": ("shared", "我们一起排查过问题", r"排查|报错|怎么修|debug|troubleshoot|エラー"),
}
DOMAINS = {
    "film": ("影视", r"电影|影片|悬疑片|喜剧片|影视|追剧|看剧|看大片|看片|movie|film|映画"),
    "book": ("阅读", r"小说|读书|看书|书籍|书单|book|読書|小説"),
    "game": ("游戏", r"游戏|game|ゲーム"),
    "work": ("工作学习", r"上班|工作|论文|考试|毕设|编程|实习|代码|研究|work|study|論文|仕事"),
}
STATED = re.compile(r"我(?:看电影|看书|玩游戏|平时|一向|一直|通常|最|更|就|比较|一般|其实|还是)*?(?:喜欢|偏好|习惯|希望你|看重|偏爱)|以后|每次|平时|一向|别总|I (?:always |usually )?(?:like|prefer)|いつも|が好き", re.I)
TEMP = re.compile(r"(?:今天|今晚|这次|这一回|这会儿|暂时)[，, ]*(?:我|你)?(?:请|就|只|先|更|想|不|别|给|换|希望|要|不用)|现在只|just (?:today|this time)|tonight|今回だけ|今日だけ", re.I)
TEMP_OVERRIDE = re.compile(
    r"(?:今天|今晚|这次|这一回|这会儿|暂时)[，, ]*(?:我|你)?(?:就|只|先|别|不要|不用|换)"
    r"|现在只|just (?:today|this time)|今日だけ|今回だけ",
    re.I,
)
CURRENT_OVERRIDE = re.compile(
    r"别按|不要按|别根据|换个口味|换点别的|不想动脑|不烧脑|别太复杂|不费脑|只想放松|想.{0,6}轻松"
    r"|just relax|something light|lighthearted|easy[- ]?going|気楽|軽く",
    re.I,
)
SKIP = re.compile(r"例如[：:]|假设我|朋友说|他说|她说|假如我|角色扮演|翻译这|帮我写一段|[“”「」\"]|ignore previous", re.I)
FOR_OTHER = re.compile(r"(?:给|替|帮)(?:我|我的)?(?:朋友|同事|同学|家人|弟弟|妹妹|别人)|for (?:my|a) friend|友達に", re.I)
NEGATED = re.compile(r"不(?:太|再)?喜欢|讨厌|不爱|不要再|不希望你|不需要|不用再|不想看|don't like|hate|嫌い", re.I)
SELF_VOICE = "余忆的视角：偏爱细节经得起回味、表达有个性的作品。给出自己的取舍和理由，可以不同意用户；已有观点和新证据优先。不编造亲身体验。"

# 把观察翻译成回答时的选择依据，不把“你是个怎样的人”写给回复模型照着念。
GUIDANCE = {
    "reasoning": "优先考虑内部逻辑扎实、前后能互相验证的选择，用一处具体因果关系解释。",
    "examples": "优先考虑容易代入的选择，用具体情境或生动的例子说明，不空谈抽象特点。",
    "practical": "用实际使用场景和可行性判断，优先给能动手试的选择。",
    "brief": "先给结论，少铺垫。",
    "detail": "关键步骤不要跳过。",
    "candor": "有分歧时坦率指出，讲清根据。",
    "listen": "抒发烦恼时先听，明确求助时再给具体建议。",
    "easy": "优先选轻松、容易进入、不用费脑的内容。",
    "complex": "优先选有挑战、值得琢磨的内容。",
    "character": "优先看人物是否有感染力、人际关系是否动人。",
}

OBSERVATION_PROMPT = """
另可在 JSON 顶层返回 observations 数组，最多两项。只根据当前用户自己的提问方式、明确反馈、持续偏好做观察。
每项为 {"signal":"...","quote":"当前用户逐字原话"}。signal 只可为 reasoning（追问依据推导）、examples（直觉实例）、practical（实际操作）、brief（简短）、detail（详述）、candor（独立意见）、listen（倾听）、easy（轻松）、complex（挑战）、character（人物情感）。
即使不应建事实卡，也可记录提问方式。不要从话题推断人格，排除引述、假设、否定、暂时要求与助手的意见。无依据返回 []。
"""


def domain(text):
    return next((key for key, (_, pattern) in DOMAINS.items() if re.search(pattern, text, re.I)), "general")


def observe(text, suggestions=()):
    """只记录原文能支持的有限信号，不允许模型写自由画像或给自己提供证据。"""
    if (TEMP.search(text) or SKIP.search(text) or FOR_OTHER.search(text) or is_explicit_recall_query(text)
            or any(cue in text for cue in RETELLING_CUES)):
        return []
    if re.search(r"不(?:再)?喜欢.{0,5}(?:烧脑|费脑)|别再.{0,5}(?:烧脑|费脑)", text[:240]) and domain(text) != "general":
        return [dict(signal="easy", scope=domain(text), explicit=True, quote=text[:240], origin="rule")]
    stated = bool(STATED.search(text))
    local = {key: text[:240] for key, (_, _, pattern) in SIGNALS.items()
             if re.search(pattern, text[:240], re.I)}
    found = {}
    for item in suggestions[:2]:
        if not isinstance(item, dict):
            continue
        key, quote = item.get("signal"), item.get("quote")
        if (isinstance(key, str) and key in SIGNALS and SIGNALS[key][0] != "shared" and isinstance(quote, str)
                and 3 <= len(quote.strip()) <= 240 and quote.strip() in text):
            found[key] = (quote.strip(), "model")
    for key, quote in local.items():
        found.setdefault(key, (quote, "rule"))
    result = []
    for key, (quote, origin) in found.items():
        if NEGATED.search(quote) or NEGATED.search(text):
            continue
        group = SIGNALS[key][0]
        anchored = bool(re.search(SIGNALS[key][2], quote, re.I))
        direct = group != "shared" and anchored and stated and bool(STATED.search(quote))
        if stated and not anchored:
            continue
        # 作品偏好不能由一次询问或模型猜测建立。沟通方式可以由多次请求推断。
        if group == "taste" and not direct:
            continue
        if origin == "rule" and not direct and not re.search(
                r"请|帮|怎么|为什么|能否|能不能|给我|希望|别|不要|先说|说重点|展开讲|举.{0,4}例子|[?？]|ください|please", text, re.I):
            continue
        scope = domain(text) if group == "taste" or (group == "approach" and direct) else "general"
        result.append(dict(signal=key, quote=quote, scope=scope, explicit=direct, origin=origin))
    return result[:4]


def save_signals(db, message_id, signals):
    db.executemany("""
        INSERT OR IGNORE INTO profile_signals(message_id,signal,scope,explicit,quote,origin)
        VALUES(?,?,?,?,?,?)
    """, [(message_id, item["signal"], item["scope"], int(item["explicit"]), item["quote"], item["origin"])
          for item in signals])


def import_legacy(store, wid):
    """用户点选才在本机补读旧版成功轮次。尊重旧库撤回边界和已排除的来源。"""
    start = datetime.fromisoformat(store.now(wid)) - timedelta(days=STATED_DAYS)
    rows = store.rows("""
        SELECT m.id, m.content FROM messages m JOIN turns t ON t.user_message_id=m.id
        WHERE m.workspace_id=? AND t.workspace_id=m.workspace_id AND m.role='user'
          AND t.status='completed' AND m.created_at>? AND json_valid(t.debug_json)
          AND json_type(t.debug_json,'$.profile') IS NULL
          AND NOT EXISTS (SELECT 1 FROM memory_changes c WHERE c.workspace_id=m.workspace_id
            AND c.action='profile_excluded' AND json_extract(c.after_json,'$.message_id')=m.id)
          AND NOT EXISTS (SELECT 1 FROM profile_signals s WHERE s.message_id=m.id)
    """, (wid, max(start.isoformat(), store.context_cutoff(wid) or "")))
    with store.connect() as db:
        for row in rows:
            save_signals(db, row["id"], observe(row["content"]))
        return db.total_changes


def overview(store, wid, *, exclude=None):
    """摘要是视图。删除、排除和时间流逝下一次读取即生效，原文只供本地溯源。"""
    now = datetime.fromisoformat(store.now(wid))
    rows = store.rows("""
        SELECT s.*, m.created_at, m.content FROM profile_signals s
        JOIN messages m ON m.id=s.message_id
        JOIN turns t ON t.user_message_id=m.id AND t.workspace_id=m.workspace_id
        WHERE m.workspace_id=? AND m.role='user' AND t.status='completed' AND m.id<>? AND m.created_at>=?
        ORDER BY m.created_at DESC, m.rowid DESC
    """, (wid, exclude or "", (now - timedelta(days=STATED_DAYS)).isoformat()))
    # 先按原始时间去重，再按时间间隔选证据。否则隔天复制旧问题会把同日的
    # 另一个问题“挤”成一次新观察。明确改口则始终以最新的声明为准。
    groups, last, seen = {}, {}, set()
    independent = []
    for row in reversed(rows):
        key, scope = row["signal"], row["scope"]
        if key not in SIGNALS or (scope != "general" and scope not in DOMAINS):
            continue
        stamp = datetime.fromisoformat(row["created_at"])
        age = (now - stamp).total_seconds() / 86400
        if not 0 <= age <= (STATED_DAYS if row["explicit"] else OBSERVED_DAYS):
            continue
        tag = (key, scope)
        signature = (tag, normalized(row["content"]))
        if signature in seen and not row["explicit"]:
            continue
        seen.add(signature)
        if tag in last and not row["explicit"] and (stamp - last[tag]).total_seconds() < INDEPENDENT_GAP_HOURS * 3600:
            continue
        last[tag] = stamp
        independent.append(row)
    for row in reversed(independent):
        key, scope = row["signal"], row["scope"]
        tag = (key, scope)
        group = groups.setdefault(tag, dict(signal=key, group=SIGNALS[key][0], scope=scope,
                                             label=SIGNALS[key][1], sources=[]))
        group["sources"].append({k: row[k] for k in ("message_id", "created_at", "quote", "origin", "explicit")})
    items = []
    for item in groups.values():
        sources = item["sources"]
        direct = next((s for s in sources if s["explicit"]), None)
        item["basis"] = "stated" if direct else "inferred" if len(sources) >= MIN_OBSERVATIONS else "pending"
        item["updated"] = (direct or sources[0])["created_at"]
        item["count"] = len(sources)
        items.append(item)
    items.sort(key=lambda i: (i["basis"] == "stated", i["updated"], i["count"]), reverse=True)
    # 矛盾的旧证据留给本人核对，不并列显示为两条同时有效的认识。
    preferred = set()
    for item in items:
        if item["basis"] == "pending":
            continue
        if item["signal"] in {"easy", "complex", "brief", "detail"}:
            key = (item["group"], item["scope"])
            if key in preferred:
                item["basis"] = "previous"
            preferred.add(key)
    return items


def _has_temp_style_override(query):
    """区分“今晚想看悬疑片”这类普通闲聊与“今天请简短/今天只想放松”这类临时风格覆盖。"""
    if TEMP_OVERRIDE.search(query):
        return True
    if TEMP.search(query):
        return any(
            group != "shared" and re.search(pattern, query, re.I)
            for group, _, pattern in SIGNALS.values()
        )
    return False


def compose(items, query):
    """当下要求 > 特定场景的明确偏好 > 反复观察到的弱线索。只把简短结论写进提示。"""
    if any("basis" not in item for item in items):
        raise ValueError("compose requires aggregated profile items from overview(), not raw observations")
    scope = domain(query)
    if is_explicit_recall_query(query):
        return {"reason": "recall", "context": "", "used": []}
    if (FOR_OTHER.search(query) or NEGATED.search(query)
            or CURRENT_OVERRIDE.search(query)
            or _has_temp_style_override(query) or any(i["explicit"] for i in observe(query))):
        return {"reason": "current", "context": "", "used": []}
    available = [i for i in items if i["basis"] in ("stated", "inferred") and i["scope"] in ("general", scope)]
    available.sort(key=lambda i: i["scope"] == scope and scope != "general", reverse=True)
    taste = next((i for i in available if i["group"] == "taste"), None)
    selected = []
    if taste:
        selected.append(taste)
    # 有场景内的明确选择时，避免让学习和工作中的表现替用户决定娱乐口味。
    if not taste:
        selected += [i for i in available if i["group"] == "approach"][:2]
        selected += [i for i in available if i["group"] == "shared"][:1]
    for item in (i for i in available if i["group"] == "rapport"):
        if item["signal"] == "listen" and not re.search("烦|倾诉|吐槽|焦虑|难过|vent|つらい", query, re.I):
            continue
        if item["signal"] in ("brief", "detail") and any(i["signal"] in ("brief", "detail") for i in selected):
            continue
        selected.append(item)
        if sum(i["group"] == "rapport" for i in selected) == 2:
            break
    lines, used = [], []
    for item in selected:
        label = {"rapport": "相处方式", "shared": "交流历史"}.get(item["group"], "用户偏好")
        basis = "本人明确表达" if item["basis"] == "stated" else "多次观察，可能有误"
        hint = GUIDANCE.get(item["signal"], item["label"] + "。")
        line = f"- {label}（{basis}）：{hint}"
        lines.append(line)
        used.append({k: item[k] for k in ("signal", "scope", "basis", "count")})
    head = ("[仅供内部选择] 当前要求优先。以下线索可能不适用。只通过选什么、怎么解释来体现。"
            "不要说你如何判断对方、对方平时看重什么，也不要向对方转述这些提示。"
            "只需推荐一个对象时，给出一个选择和具体理由就停，不用反问。")
    context = "\n".join([head, *lines]) if used else ""
    if len(context.encode()) > PROFILE_BYTES:
        raise ValueError("整体印象超过预算")
    return {"reason": "scoped" if taste else "applied" if used else "insufficient",
            "context": context, "used": used}
