import json
from . import __version__
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .config import Settings
from .models import (
    WorkspaceCreate, SessionCreate, ChatInput, MemoryEdit, SettingsInput,
    ProactiveCheckInput, ReindexEmbeddingsInput, DigitalLifeRefreshInput,
)
from .store import Store, uid
from .provider import Provider, ProviderError
from .service import ChatService
from .timeline import format_near_timeline, format_mid_timeline

STATIC = Path(__file__).resolve().parent / "static"


class MaintenanceInput(BaseModel):
    advance_days: float = Field(default=0, ge=0, le=365)


class EvidenceInput(BaseModel):
    source_id: str
    event_id: str = Field(min_length=1, max_length=100)


def create_app(data_dir=None, transport=None):
    settings = Settings(data_dir)
    store = Store(settings.data_dir / "yuyi.sqlite3")
    provider = Provider(settings, store, transport)
    service = ChatService(store, provider, settings)
    app = FastAPI(title="余忆本地原型", version=__version__, docs_url="/api/docs", redoc_url=None)
    app.state.store, app.state.service, app.state.settings = store, service, settings
    if not store.rows("SELECT id FROM workspaces LIMIT 1"):
        workspace = store.create_workspace("我的余忆", "lifecycle")
        store.create_session(workspace["id"])

    @app.middleware("http")
    async def local_access(request: Request, call_next):
        host = request.url.hostname
        if host not in {"127.0.0.1", "localhost", "::1", "testserver"}:
            return JSONResponse({"detail": "本地原型仅接受本机地址。"}, status_code=403)
        origin = request.headers.get("origin")
        if request.method not in {"GET", "HEAD", "OPTIONS"} and origin:
            parsed = urlsplit(origin)
            if parsed.netloc != request.headers.get("host") or parsed.scheme not in {"http", "https"}:
                return JSONResponse({"detail": "请求来源与本地页面不一致。"}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Cache-Control"] = "no-store"
        response.headers["Content-Security-Policy"] = "default-src 'self'; img-src 'self' data:; style-src 'self' 'unsafe-inline'; script-src 'self'; connect-src 'self'; frame-ancestors 'none'"
        return response

    @app.exception_handler(LookupError)
    async def missing(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=404)

    @app.exception_handler(ValueError)
    async def invalid(request, exc):
        return JSONResponse({"detail": str(exc)}, status_code=400)

    @app.exception_handler(ProviderError)
    async def unavailable(request, exc):
        return JSONResponse({"detail": str(exc), "retryable": True}, status_code=502)

    @app.get("/api/health")
    def health():
        return {"ok": True, "version": __version__, "provider": settings.public()["provider"]}

    @app.get("/api/settings")
    def read_settings():
        return settings.public()

    @app.put("/api/settings")
    def save_settings(payload: SettingsInput):
        return settings.update(payload)

    @app.post("/api/settings/test")
    def test_provider():
        config = settings.snapshot()
        if config["provider"] == "demo":
            return {"ok": True, "message": "当前是规则演示，不需要模型连接。"}
        provider.complete("connection-test", uid(), "connection_test", [{"role": "user", "content": "请只回复：连接成功"}], config)
        if config.get("embedding_model", "").strip():
            provider.embed("connection-test", uid(), ["连接测试"], config)
            return {"ok": True, "message": "对话模型与 Embedding 向量接口均已连接成功。"}
        return {"ok": True, "message": "模型接口已返回文字回复。"}

    @app.get("/api/workspaces")
    def list_workspaces():
        return store.rows("SELECT * FROM workspaces ORDER BY rowid")

    @app.post("/api/workspaces", status_code=201)
    def new_workspace(payload: WorkspaceCreate):
        workspace = store.create_workspace(payload.name, payload.strategy)
        store.create_session(workspace["id"])
        return workspace

    @app.delete("/api/workspaces/{wid}")
    def delete_workspace(wid: str):
        with service.locks[wid]:
            store.workspace(wid)
            total = store.one("SELECT COUNT(*) AS count FROM workspaces")["count"]
            if total <= 1:
                raise ValueError("至少需要保留一个记忆空间。")
            with store.connect() as db:
                db.execute("DELETE FROM digital_life_notes WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM timeline_footprints WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM recall_ledger WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM memory_rejections WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM turns WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM mind_buffer WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM memory_changes WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM memories WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM messages WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM sessions WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM llm_calls WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM workspaces WHERE id=?", (wid,))
        return {"deleted": True}

    @app.get("/api/workspaces/{wid}/sessions")
    def list_sessions(wid: str):
        store.workspace(wid)
        return store.rows("SELECT * FROM sessions WHERE workspace_id=? ORDER BY rowid DESC", (wid,))

    @app.post("/api/workspaces/{wid}/sessions", status_code=201)
    def new_session(wid: str, payload: SessionCreate):
        return store.create_session(wid, payload.title)

    @app.delete("/api/workspaces/{wid}/sessions/{sid}")
    def delete_session(wid: str, sid: str):
        return service.delete_session(wid, sid)

    @app.get("/api/workspaces/{wid}/sessions/{sid}/messages")
    def messages(wid: str, sid: str):
        items = store.messages(wid, sid)
        turns = store.rows(
            "SELECT id, request_id, user_message_id, assistant_message_id, status, debug_json FROM turns WHERE workspace_id=? AND session_id=? ORDER BY rowid ASC",
            (wid, sid),
        )
        by_assistant: dict[str, dict] = {}
        failed_by_user: dict[str, dict] = {}
        latest_turn_id = turns[-1]["id"] if turns else None
        for t in turns:
            if t["status"] == "completed" and t.get("assistant_message_id"):
                used = 0
                if t.get("debug_json"):
                    try:
                        used = len(json.loads(t["debug_json"]).get("selected_memories") or [])
                    except Exception:
                        used = 0
                by_assistant[t["assistant_message_id"]] = {
                    "turn_id": t["id"],
                    "used_memories_count": used,
                    "can_retry": t["id"] == latest_turn_id,
                }
            elif t["status"] == "failed" and t.get("user_message_id"):
                failed_by_user[t["user_message_id"]] = {
                    "turn_id": t["id"],
                    "failed_turn_request_id": t["request_id"],
                    "turn_status": "failed",
                }
        enriched = []
        for msg in items:
            row = dict(msg)
            if row["role"] == "assistant" and row["id"] in by_assistant:
                row.update(by_assistant[row["id"]])
            elif row["role"] == "user" and row["id"] in failed_by_user:
                row.update(failed_by_user[row["id"]])
            enriched.append(row)
        return enriched

    @app.post("/api/workspaces/{wid}/sessions/{sid}/chat")
    def chat(wid: str, sid: str, payload: ChatInput):
        return service.chat(wid, sid, payload)

    @app.post("/api/workspaces/{wid}/sessions/{sid}/turns/{turn_id}/retry")
    def retry_turn(wid: str, sid: str, turn_id: str):
        return service.retry_turn(wid, sid, turn_id)

    @app.get("/api/workspaces/{wid}/sessions/{sid}/debug")
    def debug(wid: str, sid: str, turn_id: str | None = None):
        store.session(wid, sid)
        if turn_id:
            last = store.one(
                "SELECT id, debug_json, created_at FROM turns WHERE workspace_id=? AND session_id=? AND id=? AND status='completed'",
                (wid, sid, turn_id),
            )
        else:
            last = store.one(
                "SELECT id, debug_json, created_at FROM turns WHERE workspace_id=? AND session_id=? AND status='completed' ORDER BY rowid DESC LIMIT 1",
                (wid, sid),
            )
        if not last:
            return None
        data = json.loads(last["debug_json"])
        data["turn_id"] = last["id"]
        tail_ids = data.get("cross_session_tail_ids") or []
        if tail_ids and (not data.get("cross_session_tail_preview") or not data.get("near_timeline_context")):
            placeholders = ",".join("?" for _ in tail_ids)
            rows = store.rows(
                f"SELECT id, role, content, created_at FROM messages WHERE workspace_id=? AND id IN ({placeholders})",
                (wid, *tail_ids),
            )
            by_id = {r["id"]: r for r in rows}
            ordered = [by_id[mid] for mid in tail_ids if mid in by_id]
            if ordered:
                data.setdefault(
                    "cross_session_tail_preview",
                    [{"role": m["role"], "content": m["content"][:120], "created_at": m["created_at"]} for m in ordered],
                )
                if not data.get("near_timeline_context"):
                    data["near_timeline_context"] = format_near_timeline(ordered, now_iso=last["created_at"])
        fps = data.get("timeline_footprints") or []
        if fps and not data.get("mid_timeline_context"):
            data["mid_timeline_context"] = format_mid_timeline(fps, now_iso=last["created_at"])
        return data

    @app.get("/api/workspaces/{wid}/memories")
    def list_memories(wid: str):
        return service.memory.list(wid)

    @app.post("/api/workspaces/{wid}/memories/reindex-embeddings")
    def reindex_embeddings(wid: str, payload: ReindexEmbeddingsInput | None = None):
        return service.reindex_embeddings(wid, force=bool(payload.force) if payload else False)

    @app.get("/api/workspaces/{wid}/timeline")
    def read_timeline(wid: str):
        return service.timeline_overview(wid)

    @app.get("/api/workspaces/{wid}/memories/{mid}")
    def memory_detail(wid: str, mid: str):
        return service.detail(wid, mid)

    @app.patch("/api/workspaces/{wid}/memories/{mid}")
    def edit_memory(wid: str, mid: str, payload: MemoryEdit):
        with service.locks[wid]:
            new_emb = None
            if payload.content is not None:
                service.memory.get(wid, mid)
                config = service.workspace_config(store.workspace(wid))
                if config.get("embedding_model", "").strip():
                    try:
                        vecs = provider.embed(wid, uid(), [payload.content], config)
                        new_emb = vecs[0] if vecs else None
                    except ProviderError:
                        new_emb = None
            return service.memory.edit(wid, mid, payload, embedding=new_emb)

    @app.post("/api/workspaces/{wid}/memories/{mid}/evidence")
    def confirm_evidence(wid: str, mid: str, payload: EvidenceInput):
        with service.locks[wid]:
            return service.memory.confirm_evidence(wid, mid, payload.source_id, payload.event_id)

    @app.delete("/api/workspaces/{wid}/memories/{mid}")
    def delete_memory(wid: str, mid: str):
        with service.locks[wid]:
            service.memory.delete(wid, mid)
        return {"deleted": True, "scope": "记忆卡片、其来源关联与变更记录；已登记防回流保护，原始聊天与调试快照仍保留。"}

    @app.post("/api/workspaces/{wid}/maintenance")
    def maintenance(wid: str, payload: MaintenanceInput):
        with service.locks[wid]:
            archived = service.memory.maintain(wid, payload.advance_days)
            service.proactive.sync_lifecycle(wid)
            return {"archived": archived, "now": store.now(wid), "clock_days": store.workspace(wid)["clock_days"]}

    @app.get("/api/workspaces/{wid}/mind-buffer")
    def list_mind_buffer(wid: str):
        return service.proactive.list_items(wid)

    @app.post("/api/workspaces/{wid}/proactive/check")
    def proactive_check(wid: str, payload: ProactiveCheckInput):
        return service.check_proactive(
            wid, payload.session_id, manual=payload.manual, allow_proactive=payload.allow_proactive,
        )

    @app.post("/api/workspaces/{wid}/mind-buffer/{item_id}/dismiss")
    def dismiss_mind_buffer_item(wid: str, item_id: str):
        with service.locks[wid]:
            return service.proactive.dismiss(wid, item_id)

    @app.get("/api/workspaces/{wid}/digital-life")
    def list_digital_life(wid: str):
        return service.digital_life.list_notes(wid)

    @app.post("/api/workspaces/{wid}/digital-life/refresh")
    def refresh_digital_life(wid: str, payload: DigitalLifeRefreshInput | None = None):
        return service.refresh_digital_life(wid, force=bool(payload.force) if payload else False)

    @app.delete("/api/workspaces/{wid}/digital-life/{note_id}")
    def delete_digital_life(wid: str, note_id: str):
        with service.locks[wid]:
            return service.digital_life.delete_note(wid, note_id)

    @app.get("/api/workspaces/{wid}/changes")
    def changes(wid: str):
        store.workspace(wid)
        return store.rows("SELECT * FROM memory_changes WHERE workspace_id=? ORDER BY rowid DESC LIMIT 100", (wid,))

    @app.get("/api/workspaces/{wid}/stats")
    def stats(wid: str):
        store.workspace(wid)
        memory_counts = store.rows("SELECT status,COUNT(*) AS count FROM memories WHERE workspace_id=? GROUP BY status", (wid,))
        calls = store.one("SELECT COUNT(*) AS calls,SUM(input_tokens) AS input_tokens,SUM(output_tokens) AS output_tokens,SUM(latency_ms) AS latency_ms FROM llm_calls WHERE workspace_id=?", (wid,))
        messages = store.one("SELECT COUNT(*) AS count,SUM(length(CAST(content AS BLOB))) AS bytes FROM messages WHERE workspace_id=?", (wid,))
        return {"memories": memory_counts, "llm": calls, "messages": messages, "clock_days": store.workspace(wid)["clock_days"], "database_total_bytes": Path(store.path).stat().st_size}

    @app.get("/api/workspaces/{wid}/export")
    def export(wid: str):
        return Response(service.export(wid), media_type="text/markdown", headers={"Content-Disposition": "attachment; filename=yuyi-memory.md"})

    @app.post("/api/demo", status_code=201)
    def create_demo():
        workspace = store.create_workspace("体验示例 · 规则演示", "lifecycle", demo_only=True)
        session = store.create_session(workspace["id"], "那次考试与倾听")
        for content in ["上次考试没考好，我很难过。这件事对我很重要。", "以后我倾诉烦恼时，希望你先听我说，别急着给建议。", "谢谢，这种先陪我聊的方式让我舒服多了。"]:
            service.chat(workspace["id"], session["id"], ChatInput(content=content, request_id=uid()))
        new = store.create_session(workspace["id"], "换个话题，继续相处")
        return {"workspace": workspace, "session": new, "suggested_message": "最近面试的事又让我心烦。", "notice": "已创建独立演示空间，接下来发消息也不会调用真实模型。"}

    @app.get("/")
    def index():
        return FileResponse(STATIC / "index.html")

    app.mount("/static", StaticFiles(directory=str(STATIC)), name="static")
    return app


app = create_app()
