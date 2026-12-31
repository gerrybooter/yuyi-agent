"""v0.8.0 Batch 1 tests: unified candidate_b default, legacy DB isolation, and backend reinforcement.

All tests run 100% offline with temporary SQLite stores, simulated clocks, and MockTransport (0 paid API calls).
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from yuyi import __version__
from yuyi.app import create_app
from yuyi.memory import (
    CONFIRMED_HABIT_MIN_HALF_LIFE_DAYS,
    CONFIRMED_HABIT_MIN_STRENGTH,
    MemoryEngine,
    TENTATIVE_HABIT_HALF_LIFE_DAYS,
    TENTATIVE_HABIT_STRENGTH,
)
from yuyi.models import ChatInput, HolisticEpisodeProposal, HolisticQuoteRef, HolisticReviewOutput, MemoryEdit
from yuyi.store import Store, uid, utcnow


def _chat_resp(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def test_v080_b1_fresh_install_new_space_and_all_entrypoints_default_to_candidate_b(tmp_path: Path):
    """Fresh install, POST /api/workspaces, chat, retry, review, restart, /holistic, /export, demo, and fixed replay
    all use the unified candidate_b mainline with ZERO config_override and 1 foreground call on normal turns."""
    captured_stages: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/embeddings"):
            captured_stages.append("embed")
            return httpx.Response(200, json={"data": [{"embedding": [0.1, 0.2, 0.3, 0.4]}]})
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            captured_stages.append("holistic_review")
            payload = json.loads(body["messages"][-1]["content"])
            msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            last_u = msgs[-1]
            return httpx.Response(
                200,
                json=_chat_resp(
                    json.dumps(
                        {
                            "unchanged": False,
                            "claims": [
                                {
                                    "op": "add",
                                    "section": "user_model",
                                    "text": "近期关注系统化整理笔记。",
                                    "quotes": [{"message_id": last_u["id"], "quote": last_u["content"][:40]}],
                                }
                            ],
                            "episodes": [
                                {
                                    "key": "ep:single_turn_fact",
                                    "event_id": f"ev:{last_u['id'][:8]}",
                                    "kind": "episode",
                                    "evidence_mode": "same_event",
                                    "content": f"记录事件：{last_u['content'][:60]}",
                                    "importance": 0.72,
                                    "message_ids": [m["id"] for m in payload["recent_dialogue_messages"][-2:]],
                                    "quotes": [{"message_id": last_u["id"], "quote": last_u["content"][:40]}],
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                ),
            )
        if "记忆抽取" in sys_msg or "open_loops" in sys_msg:
            captured_stages.append("extract")
            return httpx.Response(200, json=_chat_resp(json.dumps({"memories": [], "open_loops": []})))
        if "自身立场" in sys_msg or "stances" in sys_msg:
            captured_stages.append("extract_stance")
            return httpx.Response(200, json=_chat_resp(json.dumps({"stances": []})))
        captured_stages.append("reply")
        return httpx.Response(200, json=_chat_resp("收到，先慢慢来，我记着这一段。"))

    assert __version__ == "0.9.1"

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        assert client.get("/api/health").json()["version"] == "0.9.1"
        workspaces = client.get("/api/workspaces").json()
        assert len(workspaces) == 1
        default_ws = workspaces[0]
        assert default_ws["strategy"] == "holistic"
        assert default_ws["holistic_mode"] == "candidate_b"

        # Configure real-API-compatible provider + embedding model (no holistic_write_mode override!)
        client.put(
            "/api/settings",
            json={
                "provider": "api",
                "base_url": "https://model.example/v1",
                "model": "mock-main-model",
                "api_key": "mock-key",
                "embedding_base_url": "https://model.example/v1",
                "embedding_model": "mock-embed",
                "embedding_api_key": "mock-key",
                "persona_mode": "v2_banter",
                "json_mode": True,
                "remember_key": False,
            },
        ).raise_for_status()

        # Also create a new ordinary holistic workspace via POST /api/workspaces
        created = client.post("/api/workspaces", json={"name": "新建日常空间", "strategy": "holistic"}).raise_for_status().json()
        assert created["holistic_mode"] == "candidate_b"
        wid = created["id"]
        sid = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]

        # Normal turn: strictly 1 foreground LLM call (reply only; 0 extract, 0 extract_stance, 0 embed)
        captured_stages.clear()
        res = client.post(
            f"/api/workspaces/{wid}/sessions/{sid}/chat",
            json={"content": "今天开始重新整理我的研究笔记，先搭一个简洁目录。", "request_id": uid()},
        ).raise_for_status().json()
        assert captured_stages == ["reply"]
        assert res["debug"]["holistic"]["write_mode"] == "candidate_b"
        assert res["debug"]["holistic"]["view_mode"] == "candidate_b_dynamic"
        assert res["debug"]["holistic"]["foreground_extract_ran"] is False
        assert res["debug"]["holistic"]["stance_extract_enabled"] is False
        assert res["debug"]["stage_outcomes"]["extract"]["status"] == "skipped_by_policy"
        assert res["debug"]["stage_outcomes"]["extract_stance"]["status"] == "skipped_by_policy"

        # Retry turn also keeps unified candidate_b mode and 1 foreground call
        captured_stages.clear()
        retry_res = client.post(
            f"/api/workspaces/{wid}/sessions/{sid}/turns/{res['turn_id']}/retry"
        ).raise_for_status().json()
        assert captured_stages == ["reply"]
        assert retry_res["debug"]["holistic"]["write_mode"] == "candidate_b"

        # Manual review writes episode + user_model; dynamic 4th section reflects the episode without stored recent_digest claims
        captured_stages.clear()
        rev = client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status().json()
        assert captured_stages == ["holistic_review"]
        assert rev["write_mode"] == "candidate_b"
        assert rev["view_mode"] == "candidate_b_dynamic"
        assert rev["recent_digest_mode"] == "dynamic_events"
        assert rev["storage_view"]["recent_digest"] == ""
        assert "研究笔记" in rev["recent_digest"]

        # GET /holistic and GET /export stay aligned
        h_get = client.get(f"/api/workspaces/{wid}/holistic").raise_for_status().json()
        assert h_get["write_mode"] == "candidate_b"
        assert h_get["view_mode"] == "candidate_b_dynamic"
        assert "研究笔记" in h_get["recent_digest"]
        exported = client.get(f"/api/workspaces/{wid}/export").raise_for_status().text
        assert "### ④ 近况与进展" in exported
        assert "研究笔记" in exported

        # POST /api/demo/holistic also defaults to candidate_b
        demo_out = client.post("/api/demo/holistic").raise_for_status().json()
        assert demo_out["workspace"]["holistic_mode"] == "candidate_b"
        demo_h = client.get(f"/api/workspaces/{demo_out['workspace']['id']}/holistic").raise_for_status().json()
        assert demo_h["write_mode"] == "candidate_b"
        assert demo_h["view_mode"] == "candidate_b_dynamic"

        # replay_fixed_turn with NO config_override reads the exact same candidate_b mode
        svc = client.app.state.service
        sid2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "回放验证"}).raise_for_status().json()["id"]
        captured_stages.clear()
        rep = svc.replay_fixed_turn(wid, sid2, "今天下午顺便又补充了参考文献清单。", "挺好的，条理更清楚了。", uid())
        assert rep["stage_outcomes"]["extract"]["status"] == "skipped_by_policy"
        assert rep["stage_outcomes"]["extract_stance"]["status"] == "skipped_by_policy"
        assert captured_stages == []

    # Simulate app restart against the same SQLite database
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as restarted:
        restarted_ws = [w for w in restarted.get("/api/workspaces").json() if w["id"] == wid][0]
        assert restarted_ws["holistic_mode"] == "candidate_b"
        h_after_restart = restarted.get(f"/api/workspaces/{wid}/holistic").raise_for_status().json()
        assert h_after_restart["write_mode"] == "candidate_b"
        assert h_after_restart["view_mode"] == "candidate_b_dynamic"
        assert "研究笔记" in h_after_restart["recent_digest"]


def test_v080_b1_legacy_db_spaces_remain_untouched_while_new_space_uses_v080(tmp_path: Path):
    """Opening an existing pre-0.8.0 SQLite DB (without holistic_mode column) must NOT rewrite legacy
    lifecycle or legacy holistic spaces or their stored 4th section, while new spaces get candidate_b."""
    db_path = tmp_path / "yuyi.sqlite3"
    legacy_hol_id = "legacy_hol_001"
    legacy_life_id = "legacy_life_001"
    legacy_sid = "legacy_sess_001"
    legacy_msg_id = "legacy_msg_001"
    now_iso = utcnow()

    # Construct a realistic pre-0.8.0 database WITHOUT the holistic_mode column
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE workspaces (
          id TEXT PRIMARY KEY, name TEXT NOT NULL, strategy TEXT NOT NULL,
          user_id TEXT NOT NULL, companion_id TEXT NOT NULL, created_at TEXT NOT NULL,
          clock_days REAL NOT NULL DEFAULT 0, summary TEXT NOT NULL DEFAULT '',
          summary_dirty INTEGER NOT NULL DEFAULT 1,
          profile_enabled INTEGER NOT NULL DEFAULT 1,
          demo_only INTEGER NOT NULL DEFAULT 0
        );
        CREATE TABLE sessions (
          id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, title TEXT NOT NULL, created_at TEXT NOT NULL
        );
        CREATE TABLE messages (
          id TEXT PRIMARY KEY, workspace_id TEXT NOT NULL, session_id TEXT NOT NULL,
          role TEXT NOT NULL, content TEXT NOT NULL, created_at TEXT NOT NULL, request_id TEXT
        );
        CREATE TABLE holistic_state (
          workspace_id TEXT PRIMARY KEY,
          user_model TEXT NOT NULL DEFAULT '', relationship_model TEXT NOT NULL DEFAULT '',
          self_model TEXT NOT NULL DEFAULT '', recent_digest TEXT NOT NULL DEFAULT '',
          evidence_json TEXT NOT NULL DEFAULT '[]', claims_json TEXT NOT NULL DEFAULT '[]',
          structured_sections_json TEXT NOT NULL DEFAULT '[]', pending_tail_json TEXT NOT NULL DEFAULT '[]',
          last_reviewed_msg_rowid INTEGER NOT NULL DEFAULT 0,
          rebuild_active INTEGER NOT NULL DEFAULT 0, rebuild_cursor_rowid INTEGER NOT NULL DEFAULT 0,
          review_retry_count INTEGER NOT NULL DEFAULT 0, review_retry_anchor TEXT NOT NULL DEFAULT '',
          turns_since_review INTEGER NOT NULL DEFAULT 0, dirty INTEGER NOT NULL DEFAULT 0,
          batch_pending INTEGER NOT NULL DEFAULT 0, version INTEGER NOT NULL DEFAULT 1, updated_at TEXT NOT NULL
        );
        """
    )
    conn.execute(
        "INSERT INTO workspaces VALUES(?,?,?,?,?,?,0,'',0,1,0)",
        (legacy_hol_id, "旧版整体认识空间", "holistic", "u1", "c1", now_iso),
    )
    conn.execute(
        "INSERT INTO workspaces VALUES(?,?,?,?,?,?,0,'',0,1,0)",
        (legacy_life_id, "旧版生命周期空间", "lifecycle", "u2", "c2", now_iso),
    )
    conn.execute("INSERT INTO sessions VALUES(?,?,?,?)", (legacy_sid, legacy_hol_id, "旧对话", now_iso))
    conn.execute(
        "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
        (legacy_msg_id, legacy_hol_id, legacy_sid, "user", "上周末去植物园拍了很多胶片照片。", now_iso, "req_old_1"),
    )
    stored_claims = [
        {
            "claim_id": "clm_old_rd1",
            "section": "recent_digest",
            "text": "上周末去植物园拍了胶片照片。",
            "scope": "",
            "basis": "user_quote",
            "card_ids": [],
            "quotes": [{"message_id": legacy_msg_id, "quote": "上周末去植物园拍了很多胶片照片。", "role": "user", "created_at": now_iso}],
            "source_date": now_iso[:10],
            "source_at": now_iso,
        }
    ]
    conn.execute(
        """INSERT INTO holistic_state VALUES(
             ?, '', '', '', '上周末去植物园拍了胶片照片。', ?, ?, '["recent_digest"]', '[]',
             1, 0, 0, 0, '', 0, 0, 0, 1, ?
           )""",
        (
            legacy_hol_id,
            json.dumps([{"section": "recent_digest", "message_id": legacy_msg_id, "quote": "上周末去植物园拍了很多胶片照片。", "claim": "去植物园拍胶片"}], ensure_ascii=False),
            json.dumps(stored_claims, ensure_ascii=False),
            now_iso,
        ),
    )
    conn.commit()
    conn.close()

    with TestClient(create_app(tmp_path)) as client:
        all_ws = {w["id"]: w for w in client.get("/api/workspaces").json()}
        assert all_ws[legacy_hol_id]["strategy"] == "holistic"
        assert all_ws[legacy_hol_id]["holistic_mode"] == "standard"
        assert all_ws[legacy_life_id]["strategy"] == "lifecycle"
        assert all_ws[legacy_life_id]["holistic_mode"] == "standard"

        # Legacy holistic space keeps its stored 4th section & storage view intact
        old_h = client.get(f"/api/workspaces/{legacy_hol_id}/holistic").raise_for_status().json()
        assert old_h["write_mode"] == "standard"
        assert old_h["view_mode"] == "storage"
        assert "植物园" in old_h["recent_digest"]

        # Creating a brand-new space in the same DB gets v0.8.0 candidate_b without touching old spaces
        new_ws = client.post("/api/workspaces", json={"name": "新版主线空间", "strategy": "holistic"}).raise_for_status().json()
        assert new_ws["holistic_mode"] == "candidate_b"
        new_h = client.get(f"/api/workspaces/{new_ws['id']}/holistic").raise_for_status().json()
        assert new_h["write_mode"] == "candidate_b"
        assert new_h["view_mode"] == "candidate_b_dynamic"

        # Legacy space STILL untouched
        old_h_again = client.get(f"/api/workspaces/{legacy_hol_id}/holistic").raise_for_status().json()
        assert old_h_again["write_mode"] == "standard"
        assert "植物园" in old_h_again["recent_digest"]


def test_v080_b1_backend_independent_reinforcement_guardrails_and_formula(tmp_path: Path):
    """Backend holistic review reinforcement:
    - Multi-turn same event = 1 card, 2 sources, 1 independent anchor, no reinforcement.
    - <12h gap, retelling cue, duplicate event_id, overlapping message_id, and repeated retrieval NEVER reinforce.
    - Genuinely new independent personal event >=12h later with distinct event_id reinforces via exact confirm_evidence
      formula (both episode/fact and tentative->confirmed habit), and preserves user_edited content."""
    store = Store(tmp_path / "reinforce.sqlite3")
    mem = MemoryEngine(store)
    ws = store.create_workspace("后台强化验证", "holistic")
    wid = ws["id"]
    sid = store.create_session(wid, "第 0 天")["id"]

    def add_user_msg(text: str, session_id: str | None = None) -> str:
        mid = uid()
        with store.connect() as db:
            db.execute(
                "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                (mid, wid, session_id or sid, "user", text, store.now(wid), uid()),
            )
        return mid

    # 1) Same event split into 2 messages -> 1 card, 2 user sources, 1 independent anchor
    m1 = add_user_msg("我今天开始自己练习三国杀身份局的出牌节奏。")
    m2 = add_user_msg("刚才那局内奸控场差点赢了，准备周末再练练。")
    card0 = mem.upsert_holistic_episode(
        wid,
        key="practice:sgs_rhythm",
        event_id="ev:sgs_day0",
        kind="episode",
        evidence_mode="same_event",
        content="自己开始练习三国杀身份局出牌节奏，内奸控场差点赢。",
        verified_quotes=[
            {"message_id": m1, "quote": "我今天开始自己练习三国杀身份局的出牌节奏。"},
            {"message_id": m2, "quote": "刚才那局内奸控场差点赢了，准备周末再练练。"},
        ],
        importance=0.6,
    )
    assert card0 is not None
    srcs0 = store.rows("SELECT * FROM memory_sources WHERE memory_id=? ORDER BY rowid", (card0["id"],))
    assert len(srcs0) == 2
    assert sum(int(s["independent"]) for s in srcs0) == 1
    base_str0 = card0["base_strength"]
    hl0 = card0["half_life_days"]

    # 2) Same-day (<12h) mention marked new_independent_event -> MUST NOT reinforce
    m_soon = add_user_msg("下午又复盘了一下刚才那局出牌。")
    card_soon = mem.upsert_holistic_episode(
        wid,
        key="practice:sgs_rhythm",
        event_id="ev:sgs_same_day",
        kind="episode",
        evidence_mode="new_independent_event",
        content="下午继续复盘三国杀出牌节奏。",
        verified_quotes=[{"message_id": m_soon, "quote": "下午又复盘了一下刚才那局出牌。"}],
        importance=0.6,
    )
    assert card_soon is not None
    assert card_soon["base_strength"] == base_str0
    assert card_soon["half_life_days"] == hl0

    # 3) Advance 14 days, retelling cue -> MUST NOT reinforce
    mem.maintain(wid, 14)
    sid2 = store.create_session(wid, "第 14 天")["id"]
    m_retell = add_user_msg("还是那次内奸控场差点赢的事，想起来还挺可惜。", sid2)
    card_retell = mem.upsert_holistic_episode(
        wid,
        key="practice:sgs_rhythm",
        event_id="ev:sgs_retell",
        kind="episode",
        evidence_mode="new_independent_event",
        content="复述之前那次内奸控场经历。",
        verified_quotes=[{"message_id": m_retell, "quote": "还是那次内奸控场差点赢的事，想起来还挺可惜。"}],
        importance=0.6,
    )
    assert card_retell["half_life_days"] == hl0

    # 4) Repeated retrieval NEVER reinforces
    for _ in range(3):
        mem.retrieve(wid, "三国杀出牌节奏", record_usage=True)
    after_ret = mem.get(wid, card0["id"])
    assert after_ret["half_life_days"] == hl0
    assert after_ret["base_strength"] == base_str0

    # 5) Genuine new independent personal practice 14 days later (with 2 sentences in this new event -> counts as 1!)
    m_new1 = add_user_msg("这周末自己又打了三局三国杀身份局，忠臣保主节奏稳多了。", sid2)
    m_new2 = add_user_msg("连赢两把，感觉比两周前顺手不少。", sid2)
    before_strength = mem.get(wid, card0["id"])["strength"]
    card_reinf = mem.upsert_holistic_episode(
        wid,
        key="practice:sgs_rhythm",
        event_id="ev:sgs_day14",
        kind="episode",
        evidence_mode="new_independent_event",
        content="隔了两周再次独立练习三国杀身份局并连赢两把，节奏比之前更稳。",
        verified_quotes=[
            {"message_id": m_new1, "quote": "这周末自己又打了三局三国杀身份局，忠臣保主节奏稳多了。"},
            {"message_id": m_new2, "quote": "连赢两把，感觉比两周前顺手不少。"},
        ],
        importance=0.6,
    )
    expected_str = min(1.0, before_strength + 0.22 / (1 + 1))
    assert abs(card_reinf["base_strength"] - expected_str) < 1e-6
    assert abs(card_reinf["half_life_days"] - min(180.0, hl0 * 1.2)) < 1e-6
    srcs_after = store.rows("SELECT * FROM memory_sources WHERE memory_id=?", (card0["id"],))
    assert sum(int(s["independent"]) for s in srcs_after) == 2

    # 6) Re-running the exact same review batch / duplicate event_id NEVER reinforces again
    card_dup = mem.upsert_holistic_episode(
        wid,
        key="practice:sgs_rhythm",
        event_id="ev:sgs_day14",
        kind="episode",
        evidence_mode="new_independent_event",
        content="重复提交同一次独立事件。",
        verified_quotes=[{"message_id": m_new1, "quote": "这周末自己又打了三局三国杀身份局，忠臣保主节奏稳多了。"}],
        importance=0.6,
    )
    assert abs(card_dup["base_strength"] - card_reinf["base_strength"]) < 1e-6
    assert abs(card_dup["half_life_days"] - card_reinf["half_life_days"]) < 1e-6

    # 7) User-edited content is preserved even when a later independent event reinforces strength
    mem.edit(wid, card0["id"], MemoryEdit(content="用户手动修订：持续练习身份局出牌节奏"))
    mem.maintain(wid, 14)
    m_new3 = add_user_msg("这周又自己练了几把身份局，读牌更准了。", sid2)
    hl_before_3 = mem.get(wid, card0["id"])["half_life_days"]
    card_after_edit = mem.upsert_holistic_episode(
        wid,
        key="practice:sgs_rhythm",
        event_id="ev:sgs_day28",
        kind="episode",
        evidence_mode="new_independent_event",
        content="模型企图覆盖用户手改正文",
        verified_quotes=[{"message_id": m_new3, "quote": "这周又自己练了几把身份局，读牌更准了。"}],
        importance=0.6,
    )
    assert card_after_edit["content"] == "用户手动修订：持续练习身份局出牌节奏"
    assert abs(card_after_edit["half_life_days"] - min(180.0, hl_before_3 * 1.2)) < 1e-6

    # 8) Tentative habit created in backend review upgrades to confirmed on independent >=12h confirmation
    m_hab1 = add_user_msg("你一上来列太长清单我看着有点头大。", sid2)
    hab0 = mem.upsert_holistic_episode(
        wid,
        key="habit:short_reply",
        event_id="ev:hab_1",
        kind="habit",
        evidence_mode="same_event",
        content="不太喜欢一上来给很长的条列清单。",
        verified_quotes=[{"message_id": m_hab1, "quote": "你一上来列太长清单我看着有点头大。"}],
        importance=0.7,
    )
    assert hab0["habit_mode"] == "tentative"
    assert abs(hab0["base_strength"] - TENTATIVE_HABIT_STRENGTH) < 1e-6
    assert abs(hab0["half_life_days"] - TENTATIVE_HABIT_HALF_LIFE_DAYS) < 1e-6

    mem.maintain(wid, 3)
    m_hab2 = add_user_msg("这次也先别列大长串，直接说重点就好。", sid2)
    hab1 = mem.upsert_holistic_episode(
        wid,
        key="habit:short_reply",
        event_id="ev:hab_2",
        kind="habit",
        evidence_mode="new_independent_event",
        content="偏好简洁抓重点，不要一上来列长清单。",
        verified_quotes=[{"message_id": m_hab2, "quote": "这次也先别列大长串，直接说重点就好。"}],
        importance=0.7,
    )
    assert hab1["habit_mode"] == "confirmed"
    assert hab1["base_strength"] >= CONFIRMED_HABIT_MIN_STRENGTH
    assert hab1["half_life_days"] >= CONFIRMED_HABIT_MIN_HALF_LIFE_DAYS


def test_v080_b1_provider_rejects_invalid_evidence_mode(tmp_path: Path):
    """Strict parser check: invalid evidence_mode on an episode proposal must flag malformed_fields (zero silent coercion)."""
    from yuyi.provider import Provider
    from yuyi.config import Settings

    store = Store(tmp_path / "parse_ev_mode.sqlite3")
    settings = Settings(tmp_path)
    ws = store.create_workspace("解析校验", "holistic")
    wid = ws["id"]
    sid = store.create_session(wid)["id"]
    mid = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid, wid, sid, "user", "我周末去爬了山。", utcnow(), uid()))

    def bad_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_resp(
                json.dumps(
                    {
                        "unchanged": False,
                        "episodes": [
                            {
                                "key": "hike",
                                "event_id": "ev:hike",
                                "kind": "episode",
                                "evidence_mode": "force_boost",
                                "content": "周末去爬山",
                                "quotes": [{"message_id": mid, "quote": "我周末去爬了山。"}],
                            }
                        ],
                    },
                    ensure_ascii=False,
                )
            ),
        )

    provider = Provider(settings, store, httpx.MockTransport(bad_handler))
    cfg = {**settings.snapshot(), "provider": "api", "base_url": "https://model.example/v1", "model": "m", "api_key": "k"}
    out = provider.review_holistic(wid, uid(), {}, store.rows("SELECT rowid, * FROM messages WHERE workspace_id=?", (wid,)), [], cfg)
    assert any("invalid_evidence_mode" in f for f in out.malformed_fields)
