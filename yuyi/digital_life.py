"""轻量「数字生活（Digital Life）」可选扩展模块。

不索取任何本机操作权限，也不伪装人类肉身生活；仅按日从公开只读 RSS/Atom 源抓取 1 条真实科技/文化资讯，
以诚实 AI 的视角记下简短「今日电子见闻」供 V2 日常聊天自然分享。受控实验对比时可在设置中一键关闭。
"""
from __future__ import annotations

import hashlib
import html
import ipaddress
import re
import xml.etree.ElementTree as ET
from datetime import datetime
from urllib.parse import urlsplit
import httpx
from .store import uid

DEFAULT_FEEDS: tuple[tuple[str, str], ...] = (
    ("机核网", "https://www.gcores.com/rss"),
    ("少数派", "https://sspai.com/feed"),
    ("奇客 Solidot", "https://www.solidot.org/index.rss"),
    ("IT之家", "https://www.ithome.com/rss/"),
)

DEMO_FEED_ITEMS: tuple[dict, ...] = (
    {
        "source_name": "电子书架示例",
        "title": "为什么很多独立游戏开始流行不到两小时的短流程叙事",
        "url": "https://example.org/digital-life-demo-1",
        "snippet": "不少独立团队放弃堆叠几十小时的支线填充，转而用一两小时的紧凑结构讲完一个情绪完整的小故事，反而让玩家更容易通关并记住细节。",
    },
    {
        "source_name": "电子书架示例",
        "title": "老式机械键盘和静音轴为什么同时在年轻人桌面上回潮",
        "url": "https://example.org/digital-life-demo-2",
        "snippet": "一边有人迷恋清脆的段落手感，另一边在开放式办公室里越来越多人改用静音轴，工具选择背后其实反映的是独处与共处空间的切换。",
    },
)

DIGITAL_LIFE_MAX_DAYS = 3
DIGITAL_LIFE_PROMPT_LIMIT = 2
_HTML_TAG_RE = re.compile(r"<[^>]+>")
_SPACE_RE = re.compile(r"\s+")


def _is_safe_public_url(url: str) -> bool:
    try:
        parsed = urlsplit((url or "").strip())
    except ValueError:
        return False
    if parsed.scheme not in {"http", "https"} or not parsed.hostname:
        return False
    host = parsed.hostname.lower()
    if host in {"localhost", "127.0.0.1", "::1"} or host.endswith(".local"):
        return False
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local or ip.is_reserved:
            return False
    except ValueError:
        pass
    return True


def _clean_text(raw: str, max_len: int) -> str:
    text = html.unescape(raw or "")
    text = _HTML_TAG_RE.sub(" ", text)
    text = _SPACE_RE.sub(" ", text).strip()
    return text[:max_len]


def _local_tag(tag: str) -> str:
    return tag.rsplit("}", 1)[-1].lower() if "}" in tag else tag.lower()


def parse_feed_xml(xml_text: str, source_name: str, limit: int = 8) -> list[dict]:
    """解析常见 RSS 2.0 / Atom XML，返回安全清洗后的条目列表。"""
    try:
        root = ET.fromstring((xml_text or "").strip())
    except ET.ParseError:
        return []
    items: list[dict] = []
    for elem in root.iter():
        tag = _local_tag(elem.tag)
        if tag not in {"item", "entry"}:
            continue
        title, link, snippet = "", "", ""
        for child in elem:
            ctag = _local_tag(child.tag)
            if ctag == "title" and not title:
                title = _clean_text(child.text or "", 140)
            elif ctag == "link" and not link:
                href = (child.attrib.get("href") or "").strip()
                link = href or (child.text or "").strip()
            elif ctag in {"description", "summary", "content", "encoded"} and not snippet:
                snippet = _clean_text("".join(child.itertext()), 360)
        if title and _is_safe_public_url(link):
            items.append({
                "source_name": source_name,
                "title": title,
                "url": link,
                "snippet": snippet or title,
            })
        if len(items) >= limit:
            break
    return items


def fetch_public_feed_items(day_key: str, *, salt: str = "", timeout: float = 7.0) -> list[dict]:
    """按日期确定性轮换公开 RSS 源，抓取可读条目（任何网络失败均安全回退）。"""
    digest = hashlib.sha256(f"{day_key}:{salt}".encode("utf-8")).digest()
    start_idx = digest[0] % len(DEFAULT_FEEDS)
    ordered = list(DEFAULT_FEEDS[start_idx:]) + list(DEFAULT_FEEDS[:start_idx])
    headers = {"User-Agent": "YuyiAgent/0.2 (+local-research-prototype)"}
    collected: list[dict] = []
    with httpx.Client(timeout=timeout, follow_redirects=True, headers=headers) as client:
        for name, url in ordered:
            try:
                resp = client.get(url)
                if resp.status_code >= 400:
                    continue
                parsed = parse_feed_xml(resp.text, name, limit=6)
                if parsed:
                    collected.extend(parsed)
                    if len(collected) >= 6:
                        break
            except httpx.HTTPError:
                continue
    return collected


def format_digital_life_context(notes: list[dict], now_iso: str | None = None) -> str:
    """将最近几天的电子见闻格式化为极简只读上下文。"""
    if not notes:
        return ""
    now_day = (now_iso or "")[:10]
    lines: list[str] = []
    for note in notes:
        day_label = note["day_key"]
        if now_day and len(now_day) == 10 and len(day_label) == 10:
            try:
                diff = (datetime.fromisoformat(now_day) - datetime.fromisoformat(day_label)).days
                if diff == 0:
                    day_label = "今天"
                elif diff == 1:
                    day_label = "昨天"
                elif diff > 1:
                    day_label = f"{diff}天前"
            except ValueError:
                pass
        thought = (note.get("thought") or note.get("summary") or "").strip()
        lines.append(f"- [{day_label} · {note['source_name']}] 《{note['source_title']}》：{thought}")
    return "\n".join(lines)


class DigitalLifeEngine:
    def __init__(self, store):
        self.store = store

    def list_notes(self, workspace_id: str, limit: int = 12) -> list[dict]:
        self.store.workspace(workspace_id)
        return self.store.rows(
            "SELECT * FROM digital_life_notes WHERE workspace_id=? ORDER BY day_key DESC, rowid DESC LIMIT ?",
            (workspace_id, limit),
        )

    def delete_note(self, workspace_id: str, note_id: str) -> dict:
        self.store.workspace(workspace_id)
        row = self.store.one(
            "SELECT * FROM digital_life_notes WHERE workspace_id=? AND id=?",
            (workspace_id, note_id),
        )
        if not row:
            raise LookupError("该条电子见闻不存在。")
        with self.store.connect() as db:
            db.execute("DELETE FROM digital_life_notes WHERE workspace_id=? AND id=?", (workspace_id, note_id))
        return {"deleted": True, "id": note_id}

    def recent_notes_for_prompt(
        self,
        workspace_id: str,
        now_iso: str,
        *,
        max_days: int = DIGITAL_LIFE_MAX_DAYS,
        limit: int = DIGITAL_LIFE_PROMPT_LIMIT,
    ) -> list[dict]:
        rows = self.list_notes(workspace_id, limit=limit * 3)
        if not rows:
            return []
        try:
            now_dt = datetime.fromisoformat(now_iso[:10])
        except ValueError:
            return rows[:limit]
        fresh: list[dict] = []
        for row in rows:
            try:
                note_dt = datetime.fromisoformat(row["day_key"][:10])
                diff = (now_dt - note_dt).days
            except ValueError:
                diff = 0
            if 0 <= diff <= max_days:
                fresh.append(row)
            if len(fresh) >= limit:
                break
        return fresh

    def refresh_daily(
        self,
        workspace_id: str,
        provider,
        config: dict,
        *,
        force: bool = False,
        feed_fetcher=None,
    ) -> dict:
        workspace = self.store.workspace(workspace_id)
        if workspace["strategy"] == "none":
            return {"action": "SKIPPED", "note": None, "reason": "当前空间已关闭跨会话记忆，未启用电子见闻。"}
        if not force and not config.get("digital_life_enabled", False):
            return {"action": "SKIPPED", "note": None, "reason": "数字生活扩展默认关闭，可在模型设置中开启。"}

        at = self.store.now(workspace_id)
        day_key = at[:10]
        if not force:
            existing_today = self.store.one(
                "SELECT * FROM digital_life_notes WHERE workspace_id=? AND day_key=? ORDER BY rowid DESC LIMIT 1",
                (workspace_id, day_key),
            )
            if existing_today:
                return {"action": "CACHED", "note": existing_today, "reason": "今天已经翻看过电子见闻。"}

        seen_urls = {
            r["source_url"]
            for r in self.store.rows(
                "SELECT source_url FROM digital_life_notes WHERE workspace_id=? ORDER BY rowid DESC LIMIT 40",
                (workspace_id,),
            )
        }
        salt = uid()[:6] if force else ""
        if feed_fetcher is not None:
            candidates = list(feed_fetcher(day_key, salt))
        elif config.get("provider") == "demo":
            candidates = list(DEMO_FEED_ITEMS)
        else:
            candidates = fetch_public_feed_items(day_key, salt=salt)

        chosen = next((item for item in candidates if item["url"] not in seen_urls), None)
        if not chosen and candidates:
            chosen = candidates[0]
        if not chosen:
            return {"action": "FAILED", "note": None, "reason": "未能从公开 RSS 源获取到新内容，稍后再试。"}

        reflected = provider.reflect_digital_life(workspace_id, f"dlife:{uid()}", chosen, config)
        note_id = uid()
        with self.store.connect() as db:
            db.execute(
                """INSERT INTO digital_life_notes(
                    id, workspace_id, day_key, source_name, source_title, source_url, summary, thought, created_at
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (
                    note_id,
                    workspace_id,
                    day_key,
                    chosen["source_name"][:40],
                    chosen["title"][:160],
                    chosen["url"][:500],
                    reflected.summary[:240],
                    reflected.thought[:240],
                    at,
                ),
            )
        saved = self.store.one("SELECT * FROM digital_life_notes WHERE id=?", (note_id,))
        return {"action": "CREATED", "note": saved, "reason": f"已从「{chosen['source_name']}」翻阅并记下一条电子见闻。"}
