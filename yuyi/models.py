from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Candidate(BaseModel):
    """模型只能提议记忆；来源与操作权限由服务端另行检查。"""
    model_config = ConfigDict(extra="forbid")
    kind: Literal["episode", "fact", "habit", "impression"] = "episode"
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


class Extraction(BaseModel):
    model_config = ConfigDict(extra="forbid")
    memories: list[Candidate] = Field(default_factory=list, max_length=6)


class ConsolidationItem(BaseModel):
    """跨多次独立经历巩固出的伴侣印象或日常牵挂；来源由服务端直接绑定原消息。"""
    model_config = ConfigDict(extra="forbid")
    key: str = Field(min_length=1, max_length=100)
    content: str = Field(min_length=1, max_length=600)
    scope: str = Field(default="", max_length=120)
    importance: float = Field(default=0.78, ge=0, le=1)


class WorkspaceCreate(BaseModel):
    name: str = Field(default="我的余忆", min_length=1, max_length=60)
    strategy: Literal["lifecycle", "summary", "none"] = "lifecycle"


class SessionCreate(BaseModel):
    title: str = Field(default="新的聊天", min_length=1, max_length=60)


class ChatInput(BaseModel):
    content: str = Field(min_length=1, max_length=12000)
    request_id: str = Field(min_length=8, max_length=100)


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
    remember_key: bool = False
    json_mode: bool = True
