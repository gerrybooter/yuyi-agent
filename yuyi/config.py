import json
import math
import os
from pathlib import Path
from threading import RLock
from urllib.parse import urlsplit
from .persona import PERSONA_VERSIONS

ROOT = Path(__file__).resolve().parents[1]


def load_dotenv():
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8-sig").splitlines():
            if line.strip() and not line.lstrip().startswith("#") and "=" in line:
                key, value = line.split("=", 1)
                os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


def _validate_http_url(url: str, label: str = "接口地址") -> str:
    parsed = urlsplit(url)
    if parsed.scheme not in {"http", "https"} or not parsed.netloc or parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError(f"{label}需要是完整的 http(s) 地址，不能包含账号、查询参数或片段。")
    return url.rstrip("/")


REASONING_EFFORT_VALUES = ("none", "low", "medium", "high", "max")


def _parse_optional_reasoning_effort(raw: str | None, default: str | None = None) -> str | None:
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip().lower()
    if text in {"default", "null"}:
        return None
    if text in REASONING_EFFORT_VALUES:
        return text
    return default


def _parse_optional_temperature(raw: str | None, default: float | None = 0.7) -> float | None:
    if raw is None or not str(raw).strip():
        return default
    text = str(raw).strip().lower()
    if text in {"none", "default", "null"}:
        return None
    try:
        val = float(text)
    except ValueError:
        return default
    if not math.isfinite(val) or not (0.0 <= val <= 2.0):
        return default
    return round(val, 2)


class Settings:
    def __init__(self, data_dir=None):
        load_dotenv()
        self.data_dir = Path(data_dir or os.getenv("YUYI_DATA_DIR", ROOT / "data")).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.path = self.data_dir / "settings.json"
        self.lock = RLock()
        self.values = {
            "provider": os.getenv("YUYI_PROVIDER", "demo"),
            "base_url": os.getenv("YUYI_BASE_URL", "https://api.openai.com/v1"),
            "model": os.getenv("YUYI_MODEL", ""),
            "api_key": os.getenv("YUYI_API_KEY", ""),
            "embedding_base_url": os.getenv("YUYI_EMBEDDING_BASE_URL", ""),
            "embedding_model": os.getenv("YUYI_EMBEDDING_MODEL", ""),
            "embedding_api_key": os.getenv("YUYI_EMBEDDING_API_KEY", ""),
            "persona_mode": os.getenv("YUYI_PERSONA_MODE", "v2_banter"),
            "temperature": _parse_optional_temperature(os.getenv("YUYI_TEMPERATURE"), 0.7),
            "reasoning_effort": _parse_optional_reasoning_effort(os.getenv("YUYI_REASONING_EFFORT"), None),
            "proactive_enabled": True,
            "llm_memory_selector": False,
            "digital_life_enabled": False,
            "json_mode": True,
            "remember_key": False,
        }
        if self.path.exists():
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
            self.values.update(loaded)
            if "temperature" in loaded:
                temp = loaded["temperature"]
                if temp is None:
                    self.values["temperature"] = None
                elif isinstance(temp, (int, float)) and not isinstance(temp, bool) and math.isfinite(temp) and 0.0 <= float(temp) <= 2.0:
                    self.values["temperature"] = round(float(temp), 2)
                else:
                    self.values["temperature"] = 0.7
            if "reasoning_effort" in loaded:
                effort = loaded["reasoning_effort"]
                if effort is None:
                    self.values["reasoning_effort"] = None
                elif isinstance(effort, str):
                    self.values["reasoning_effort"] = _parse_optional_reasoning_effort(effort, None)
                else:
                    self.values["reasoning_effort"] = None
        if self.values.get("persona_mode") == "v2_direct":
            self.values["persona_mode"] = "v2_banter"
        if self.values.get("persona_mode") not in PERSONA_VERSIONS:
            self.values["persona_mode"] = "v2_banter"

    def snapshot(self):
        with self.lock:
            return dict(self.values)

    def public(self):
        values = self.snapshot()
        key = values.pop("api_key", "")
        emb_key = values.pop("embedding_api_key", "")
        return {**values, "has_key": bool(key), "has_embedding_key": bool(emb_key)}

    def update(self, payload):
        values = payload.model_dump()
        if values.get("persona_mode") == "v2_direct":
            values["persona_mode"] = "v2_banter"
        if values.get("temperature") is not None:
            values["temperature"] = round(float(values["temperature"]), 2)
        values["reasoning_effort"] = _parse_optional_reasoning_effort(values.get("reasoning_effort"), None)
        values["base_url"] = _validate_http_url(values["base_url"], "接口地址")
        values["embedding_base_url"] = values["embedding_base_url"].strip()
        if values["embedding_base_url"]:
            values["embedding_base_url"] = _validate_http_url(values["embedding_base_url"], "Embedding 接口地址")
        values["embedding_model"] = values["embedding_model"].strip()
        if values["provider"] == "api" and not values["model"].strip():
            raise ValueError("请填写服务商提供的模型名称。")
        with self.lock:
            if values["api_key"] is None:
                values["api_key"] = self.values["api_key"]
            if values["embedding_api_key"] is None:
                values["embedding_api_key"] = self.values.get("embedding_api_key", "")
            self.values.update(values)
            disk = dict(self.values)
            if not disk["remember_key"]:
                disk.pop("api_key", None)
                disk.pop("embedding_api_key", None)
            temporary = self.path.with_suffix(".tmp")
            temporary.write_text(json.dumps(disk, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(self.path)
        return self.public()
