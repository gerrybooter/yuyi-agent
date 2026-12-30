from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Candidate(BaseModel):
    """模型只能提议记忆；来源与操作权限由服务端另行检查。"""
    model_config = ConfigDict(extra="forbid")
    # 派生印象只能走多条有来源的经历巩固，单轮抽取无权直接创建。
    kind: Literal["episode", "fact", "habit"] = "episode"
    key: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=600)
    evidence_quote: str = Field(min_length=1, max_length=2000)
    topics: list[str] = Field(default_factory=list, max_length=8)
    emotion: str = Field(default="", max_length=100)
    scope: str = Field(default="", max_length=120)
    interaction_note: str = Field(default="", max_length=240)
    is_retelling: bool = False
    importance: float = Field(default=0.5, ge=0, le=1)
    confidence: float = Field(default=0.8, ge=0, le=1)
    event_time: str | None = Field(default=None, max_length=80)
    operation: Literal["add", "correct", "retract"] = "add"
    target_id: str | None = None


class AgentStanceCandidate(BaseModel):
    """AI 自身在对话中真实表达过的观点、共同默契或观念变化；来源必须绑定余忆回复原文。"""
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=400)
    evidence_quote: str = Field(min_length=1, max_length=1200)
    topics: list[str] = Field(default_factory=list, max_length=8)
    change_note: str = Field(default="", max_length=240)
    importance: float = Field(default=0.55, ge=0, le=1)
    operation: Literal["add", "revise"] = "add"
    target_id: str | None = None


class AgentStanceExtraction(BaseModel):
    """余忆自身立场抽取输出；忽略无关外层字段以兼容通用测试替身返回。"""
    model_config = ConfigDict(extra="ignore")
    stances: list[AgentStanceCandidate] = Field(default_factory=list, max_length=2)


class OpenLoopCandidate(BaseModel):
    """未闭环待跟进事项候选（仅进入思维缓冲区，不自动强制发言）。"""
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=100)
    summary: str = Field(min_length=1, max_length=300)
    evidence_quote: str = Field(min_length=1, max_length=2000)
    topic: str = Field(default="", max_length=60)
    salience: float = Field(default=0.65, ge=0, le=1)
    follow_up_after_hours: float = Field(default=18.0, ge=0.5, le=168.0)
    expires_after_hours: float = Field(default=96.0, ge=2.0, le=720.0)
    operation: Literal["open", "resolve"] = "open"


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memories: list[Candidate] = Field(default_factory=list, max_length=6)
    open_loops: list[OpenLoopCandidate] = Field(default_factory=list, max_length=3)
    # Optional observations are checked separately so a bad label cannot discard valid cards.
    observations: list = Field(default_factory=list)


class ProfileSetting(BaseModel):
    enabled: bool


class HolisticQuoteRef(BaseModel):
    model_config = ConfigDict(extra="ignore")
    message_id: str = Field(min_length=1, max_length=100)
    quote: str = Field(min_length=1, max_length=500)


class HolisticClaim(BaseModel):
    """v0.6.4 逐条绑定原话依据的整体认识条目：含独立稳定 claim_id、严格操作语义、残缺引文/异常操作标记与保守来源标注。"""
    model_config = ConfigDict(extra="ignore")
    claim_id: str = Field(default="", max_length=64)
    op: Literal["", "add", "update", "retract", "keep"] = ""
    malformed_op: str = Field(default="", max_length=32)
    section: Literal["user_model", "relationship_model", "self_model", "recent_digest"] = "user_model"
    text: str = Field(min_length=1, max_length=600)
    scope: str = Field(default="", max_length=80)
    basis: Literal["", "user_quote", "model_summary", "user_fact", "assistant_view", "inference", "user_confirmed"] = ""
    card_ids: list[str] = Field(default_factory=list, max_length=6)
    quotes: list[HolisticQuoteRef] = Field(default_factory=list, max_length=4)
    malformed_quotes: int = Field(default=0, ge=0)


class HolisticEvidenceItem(BaseModel):
    model_config = ConfigDict(extra="ignore")
    section: Literal["user_model", "relationship_model", "self_model", "recent_digest"] = "user_model"
    claim: str = Field(min_length=1, max_length=200)
    message_id: str = Field(min_length=1, max_length=100)
    quote: str = Field(min_length=1, max_length=500)


class HolisticEpisodeProposal(BaseModel):
    """v0.8.0 定期复盘整理出的底层经历卡片提案：支持同事件归并（same_event）、独立强化（new_independent_event）与事项关联（thread_key）。"""
    model_config = ConfigDict(extra="ignore")
    key: str = Field(min_length=1, max_length=100)
    event_id: str = Field(default="", max_length=100)
    thread_key: str = Field(default="", max_length=100)
    kind: Literal["episode", "fact", "habit"] = "episode"
    evidence_mode: Literal["same_event", "new_independent_event"] = "same_event"
    content: str = Field(min_length=1, max_length=600)
    scope: str = Field(default="", max_length=120)
    importance: float = Field(default=0.55, ge=0, le=1)
    topics: list[str] = Field(default_factory=list, max_length=8)
    message_ids: list[str] = Field(default_factory=list, max_length=40)
    malformed_message_ids: int = Field(default=0, ge=0)
    quotes: list[HolisticQuoteRef] = Field(default_factory=list, max_length=4)
    malformed_quotes: int = Field(default=0, ge=0)


class HolisticThreadProposal(BaseModel):
    """v0.8.0 长期持续事项（Ongoing Threads）的唯一当前进展提案；每段事实由用户原话与数据库时间核验。"""
    model_config = ConfigDict(extra="ignore")
    op: Literal["open", "update", "resolve", "cancel"]
    thread_key: str = Field(min_length=1, max_length=100)
    title: str = Field(min_length=1, max_length=120)
    last_confirmed_fact: str = Field(min_length=1, max_length=320)
    episode_keys: list[str] = Field(default_factory=list, max_length=6)
    quotes: list[HolisticQuoteRef] = Field(default_factory=list, max_length=4)
    malformed_quotes: int = Field(default=0, ge=0)


class HolisticReminderProposal(BaseModel):
    """v0.8.0 后台复盘为确实值得跟进的事项提出的提醒提案（按原话时刻计算时间窗，过期不补发）。"""
    model_config = ConfigDict(extra="ignore")
    key: str = Field(min_length=1, max_length=100)
    thread_key: str = Field(default="", max_length=100)
    summary: str = Field(min_length=1, max_length=300)
    topic: str = Field(default="", max_length=60)
    salience: float = Field(default=0.65, ge=0, le=1)
    follow_up_after_hours: float = Field(default=18.0, ge=0.5, le=168.0)
    expires_after_hours: float = Field(default=96.0, ge=2.0, le=720.0)
    operation: Literal["open", "resolve"] = "open"
    message_id: str = Field(min_length=1, max_length=100)
    evidence_quote: str = Field(min_length=1, max_length=1000)


class HolisticReviewOutput(BaseModel):
    """v0.8.0 整体认识定期复盘输出：统一完成经历归并、长期事项进展更新、按需提醒与有依据认识修订。"""
    model_config = ConfigDict(extra="ignore")
    unchanged: bool = False
    clear_sections: list[Literal["user_model", "relationship_model", "self_model", "recent_digest"]] = Field(default_factory=list)
    replace_sections: list[Literal["user_model", "relationship_model", "self_model", "recent_digest"]] = Field(default_factory=list)
    retract_claim_ids: list[str] = Field(default_factory=list, max_length=20)
    pending_tail_message_ids: list[str] = Field(default_factory=list, max_length=64)
    claims: list[HolisticClaim] = Field(default_factory=list, max_length=20)
    episodes: list[HolisticEpisodeProposal] = Field(default_factory=list, max_length=6)
    threads: list[HolisticThreadProposal] = Field(default_factory=list, max_length=6)
    reminders: list[HolisticReminderProposal] = Field(default_factory=list, max_length=3)
    user_model: str = Field(default="", max_length=2000)
    relationship_model: str = Field(default="", max_length=1400)
    self_model: str = Field(default="", max_length=1400)
    recent_digest: str = Field(default="", max_length=1400)
    evidence: list[HolisticEvidenceItem] = Field(default_factory=list, max_length=16)
    malformed_evidence: list[str] = Field(default_factory=list)
    malformed_fields: list[str] = Field(default_factory=list)


class HolisticLookupPlan(BaseModel):
    """v0.6.0 回答前自主翻库门控输出：限制最多 2 个查询词，防过度调用。"""
    model_config = ConfigDict(extra="ignore")
    need_lookup: bool = False
    queries: list[str] = Field(default_factory=list, max_length=2)
    include_assistant: bool = False
    reason: str = Field(default="", max_length=240)


class HolisticReviewInput(BaseModel):
    force: bool = True


class ProactiveDecision(BaseModel):
    """Mind Buffer 主动发言门控输出：SPEAK 或显式 NO_REPLY 沉默。"""
    model_config = ConfigDict(extra="forbid")
    action: Literal["SPEAK", "NO_REPLY"]
    message: str = Field(default="", max_length=400)
    reason: str = Field(default="", max_length=240)


class ProactiveCheckInput(BaseModel):
    session_id: str | None = None
    manual: bool = False
    allow_proactive: bool = True


class ConsolidationItem(BaseModel):
    """跨多次独立经历巩固出的伴侣印象或日常牵挂；来源由服务端直接绑定原消息。"""
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=600)
    scope: str = Field(default="", max_length=120)
    importance: float = Field(default=0.78, ge=0, le=1)


class DayFootprint(BaseModel):
    """中期时间轴的按日画风脚印（仅概括 1–14 天前的真实聊天画风与话题线头）。"""
    model_config = ConfigDict(extra="ignore")
    vibe: str = Field(default="日常闲聊", max_length=32)
    summary: str = Field(min_length=1, max_length=220)


class MemorySelection(BaseModel):
    """LLM 语义记忆挑选门控输出（仅允许从候选 ID 中挑选，服务端二次白名单核验）。"""
    model_config = ConfigDict(extra="ignore")
    selected_ids: list[str] = Field(default_factory=list, max_length=6)
    explicit_archive_ids: list[str] = Field(default_factory=list, max_length=2)
    reason: str = Field(default="", max_length=240)


class ReindexEmbeddingsInput(BaseModel):
    force: bool = False


class DigitalLifeReflection(BaseModel):
    """余忆读完公开资讯后写下的诚实电子见闻（不假装人类肉身出门经历）。"""
    model_config = ConfigDict(extra="ignore")
    summary: str = Field(min_length=1, max_length=240)
    thought: str = Field(min_length=1, max_length=240)


class DigitalLifeRefreshInput(BaseModel):
    force: bool = False


class WorkspaceCreate(BaseModel):
    name: str = Field(default="我的余忆", min_length=1, max_length=60)
    strategy: Literal["holistic", "lifecycle", "summary", "none"] = "holistic"


class SessionCreate(BaseModel):
    title: str = Field(default="新的聊天", min_length=1, max_length=60)


class ChatInput(BaseModel):
    content: str = Field(min_length=1, max_length=12000)
    request_id: str = Field(min_length=8, max_length=100)
    history_mode: Literal["auto", "no_past_mention", "current_only"] = "auto"


class MemoryEdit(BaseModel):
    content: str | None = Field(default=None, min_length=1, max_length=600)
    importance: float | None = Field(default=None, ge=0, le=1)
    status: Literal["active", "archived", "retracted"] | None = None


class SettingsInput(BaseModel):
    provider: Literal["demo", "api"]
    base_url: str = Field(default="https://api.openai.com/v1", max_length=500)
    model: str = Field(default="", max_length=200)
    api_key: str | None = Field(default=None, max_length=2000)
    embedding_base_url: str = Field(default="", max_length=500)
    embedding_model: str = Field(default="", max_length=200)
    embedding_api_key: str | None = Field(default=None, max_length=2000)
    persona_mode: Literal["v2_banter", "v2_direct", "v1_calm"] = "v2_banter"
    temperature: float | None = Field(default=0.7, ge=0.0, le=2.0)
    reasoning_effort: Literal["none", "low", "medium", "high", "max"] | None = None
    proactive_enabled: bool = True
    llm_memory_selector: bool = False
    digital_life_enabled: bool = False
    remember_key: bool = False
    json_mode: bool = True
