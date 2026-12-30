import json
from . import __version__
from . import profile
from pathlib import Path
from urllib.parse import urlsplit
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from .config import Settings
from .models import (
    WorkspaceCreate, SessionCreate, ChatInput, MemoryEdit, SettingsInput,
    ProactiveCheckInput, ReindexEmbeddingsInput, DigitalLifeRefreshInput, ProfileSetting, HolisticReviewInput,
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
        workspace = store.create_workspace("我的余忆", "holistic")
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

    @app.get("/api/workspaces/{wid}/profile")
    def read_profile(wid: str):
        with service.locks[wid]:
            workspace = store.workspace(wid)
            enabled = bool(workspace["profile_enabled"] and workspace["strategy"] == "lifecycle")
            return {"enabled": enabled, "items": profile.overview(store, wid) if enabled else [],
                    "required": profile.MIN_OBSERVATIONS, "voice": profile.SELF_VOICE}

    @app.put("/api/workspaces/{wid}/profile")
    def switch_profile(wid: str, payload: ProfileSetting):
        with service.locks[wid]:
            if store.workspace(wid)["strategy"] != "lifecycle":
                raise ValueError("仅生命周期空间支持整体印象。")
            with store.connect() as db:
                db.execute("UPDATE workspaces SET profile_enabled=? WHERE id=?", (int(payload.enabled), wid))
        return read_profile(wid)

    @app.delete("/api/workspaces/{wid}/profile/{message_id}")
    def exclude_profile_source(wid: str, message_id: str):
        with service.locks[wid], store.connect() as db:
            deleted = db.execute("""
                DELETE FROM profile_signals WHERE message_id=? AND message_id IN
                  (SELECT id FROM messages WHERE workspace_id=? AND role='user')
            """, (message_id, wid))
            if not deleted.rowcount:
                raise LookupError("该空间没有这条印象依据。")
            store.log(db, wid, None, "profile_excluded", "从整体印象中移除该句的观察依据",
                      after={"message_id": message_id})
        return read_profile(wid)

    @app.post("/api/workspaces/{wid}/profile/import")
    def import_profile(wid: str):
        with service.locks[wid]:
            ws = store.workspace(wid)
            if ws["strategy"] != "lifecycle" or not ws["profile_enabled"]:
                raise ValueError("请先启用整体印象。")
            count = profile.import_legacy(store, wid)
        return {**read_profile(wid), "added": count}

    @app.get("/api/workspaces/{wid}/holistic")
    def read_holistic(wid: str):
        with service.locks[wid]:
            ws = store.workspace(wid)
            cfg = service.workspace_config(ws)
            write_mode = service.effective_holistic_mode(ws, cfg)
            status = service.holistic_review_status(wid)
            return {
                **service.holistic.get_state(wid, memory_engine=service.memory, write_mode=write_mode),
                "reviewing": status["reviewing"],
                "review_status": status,
            }

    @app.post("/api/workspaces/{wid}/holistic/review")
    def run_holistic_review(wid: str, payload: HolisticReviewInput = HolisticReviewInput()):
        return service.review_holistic(wid, force=payload.force)

    @app.delete("/api/workspaces/{wid}/holistic/evidence/{message_id}")
    def exclude_holistic_source(wid: str, message_id: str):
        return service.exclude_holistic_evidence(wid, message_id)

    @app.delete("/api/workspaces/{wid}")
    def delete_workspace(wid: str):
        with service.locks[wid]:
            store.workspace(wid)
            total = store.one("SELECT COUNT(*) AS count FROM workspaces")["count"]
            if total <= 1:
                raise ValueError("至少需要保留一个记忆空间。")
            with store.connect() as db:
                db.execute("DELETE FROM digital_life_notes WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM ongoing_threads WHERE workspace_id=?", (wid,))
                db.execute("DELETE FROM holistic_state WHERE workspace_id=?", (wid,))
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
            "SELECT id, request_id, user_message_id, assistant_message_id, status, debug_json, history_mode FROM turns WHERE workspace_id=? AND session_id=? ORDER BY rowid ASC",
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
                    "history_mode": t["history_mode"],
                    "turn_status": "failed",
                    "can_retry": t["id"] == latest_turn_id,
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

    @app.post("/api/demo/holistic", status_code=201)
    def holistic_demo():
        ws = store.create_workspace("体验示例 · 整体认识协同", "holistic", demo_only=True)
        wid = ws["id"]
        script = (
            (0, "第 0 天 · 放弃老方案", "我决定放弃原来那个纯全文总结方案，因为改写几轮后老把细节搞偏，还找不到原话出处。"),
            (20, "第 20 天 · 吐槽加班", "最近实习改需求好烦，每天加班到挺晚，真想放假。"),
            (2, "第 22 天 · 主动钻研", "昨晚自己又熬夜把项目的数据库索引排查了一遍，顺手把推导逻辑补齐了，搞清楚原理还挺有成就感的。"),
            (2, "第 24 天 · 追问依据", "这个结论有什么证据支持？我想核对一下因果逻辑。"),
        )
        for advance_days, title, line in script:
            if advance_days:
                service.memory.maintain(wid, advance_days)
            session = store.create_session(wid, title)
            service.chat(wid, session["id"], ChatInput(content=line, request_id=uid()))
        service.memory.maintain(wid, 0)
        service.review_holistic(wid, force=True)
        new = store.create_session(wid, "翻库回忆与跨话题推荐")
        return {
            "workspace": store.workspace(wid),
            "session": new,
            "suggested_message": "你还记得我当初为什么放弃那个老方案吗？",
            "notice": "已创建隔离的离线规则演示空间（未连接真实模型）。",
        }

    @app.post("/api/demo/profile", status_code=201)
    def profile_demo():
        ws = store.create_workspace("体验示例 · 跨话题理解", "lifecycle", demo_only=True)
        wid = ws["id"]
        for day, line in enumerate((
            "帮我检查这份方案，结论有什么证据？",
            "这个公式是怎么推导出来的？不要省略过程。",
            "这次实验怎么排除其他解释？我想核对证据。",
        )):
            if day:
                service.memory.maintain(wid, 2)
            session = store.create_session(wid, f"第 {day * 2} 天")
            service.chat(wid, session["id"], ChatInput(content=line, request_id=uid()))
        service.memory.maintain(wid, 16)
        new = store.create_session(wid, "第一次聊电影")
        return {"workspace": store.workspace(wid), "session": new, "suggested_message": "有什么悬疑片推荐？"}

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
