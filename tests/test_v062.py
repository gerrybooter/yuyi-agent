"""v0.6.2 综合回归测试：覆盖空间选择与五类请求、阿里云百炼思考强度与工具回退、
卡片归档与近期笔记联动、同句双事实、无卡时效、长消息头尾保留以及 [N1] 按条原话核对与安全拦截。"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from yuyi.app import create_app
from yuyi.holistic import HOLISTIC_REVIEW_PROMPT, HolisticEngine
from yuyi.memory import MemoryEngine
from yuyi.models import Candidate, ChatInput, HolisticReviewOutput, MemoryEdit
from yuyi.provider import (
    Provider,
    ProviderError,
    ToolsUnsupportedError,
    _is_tools_unsupported_error,
    adapt_reasoning_params,
    reasoning_audit,
)
from yuyi.store import Store, uid, utcnow


def _send(client: TestClient, wid: str, sid: str, text: str, *, history_mode: str = "auto", req_id: str | None = None):
    return client.post(
        f"/api/workspaces/{wid}/sessions/{sid}/chat",
        json={"content": text, "request_id": req_id or uid(), "history_mode": history_mode},
    ).raise_for_status().json()


# =====================================================================
# 1. 空间选择、老库迁移、相同“你好”跨策略解释与五类请求 + 重试
# =====================================================================

def test_legacy_db_migration_adds_claims_json_and_marks_unstructured(tmp_path):
    db_path = tmp_path / "legacy_v061.sqlite3"
    # 先构造一份缺少 claims_json 列的旧库
    store0 = Store(db_path)
    ws = store0.create_workspace("老空间", "holistic")
    wid = ws["id"]
    sid = store0.create_session(wid)["id"]
    mid = uid()
    at = utcnow()
    with sqlite3.connect(db_path) as raw:
        raw.execute(
            "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
            (mid, wid, sid, "user", "我喜欢喝清茶。也喜欢早起散步。", at, uid()),
        )
        raw.execute(
            """CREATE TABLE holistic_state_old (
                workspace_id TEXT PRIMARY KEY,
                user_model TEXT NOT NULL DEFAULT '',
                relationship_model TEXT NOT NULL DEFAULT '',
                self_model TEXT NOT NULL DEFAULT '',
                recent_digest TEXT NOT NULL DEFAULT '',
                evidence_json TEXT NOT NULL DEFAULT '[]',
                last_reviewed_msg_rowid INTEGER NOT NULL DEFAULT 0,
                turns_since_review INTEGER NOT NULL DEFAULT 0,
                dirty INTEGER NOT NULL DEFAULT 0,
                batch_pending INTEGER NOT NULL DEFAULT 0,
                version INTEGER NOT NULL DEFAULT 0,
                updated_at TEXT NOT NULL
            )"""
        )
        raw.execute(
            """INSERT INTO holistic_state_old VALUES(?,?,?,?,?,?,1,0,0,0,1,?)""",
            (
                wid,
                "用户喜欢喝清茶。也喜欢早起散步。",
                "普通网友分寸。",
                "",
                "",
                json.dumps([{"section": "user_model", "message_id": mid, "quote": "我喜欢喝清茶。", "claim": "喜欢喝清茶", "created_at": at}], ensure_ascii=False),
                at,
            ),
        )
        raw.execute("DROP TABLE holistic_state")
        raw.execute("ALTER TABLE holistic_state_old RENAME TO holistic_state")
        raw.commit()

    # 重新打开 Store，应安全迁移并添加 claims_json 列，不按句号切分旧段落
    store1 = Store(db_path)
    cols = {r["name"] for r in store1.rows("PRAGMA table_info(holistic_state)")}
    assert "claims_json" in cols
    h = HolisticEngine(store1)
    st = h.get_state(wid)
    assert st["legacy_unstructured"] is True
    assert st["claims"] == []
    assert st["user_model"] == "用户喜欢喝清茶。也喜欢早起散步。"


def test_hello_greeting_difference_holistic_vs_lifecycle_and_five_modes(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        # 故意先建 lifecycle 再建 holistic（模拟老用户升级）
        ws_lc = client.post("/api/workspaces", json={"name": "旧版空间", "strategy": "lifecycle"}).raise_for_status().json()
        ws_h = client.post("/api/workspaces", json={"name": "新版整体认识", "strategy": "holistic"}).raise_for_status().json()
        s_lc = client.get(f"/api/workspaces/{ws_lc['id']}/sessions").json()[0]["id"]
        s_h = client.get(f"/api/workspaces/{ws_h['id']}/sessions").json()[0]["id"]

        # 给两个空间都写入有跨会话背景的历史，再各自新开会话发相同的 "你好"
        _send(client, ws_lc["id"], s_lc, "上次考试没考好，我很难过，以后先听我说。")
        _send(client, ws_h["id"], s_h, "我决定放弃原来的老方案，因为改写后老把细节弄偏。")
        _send(client, ws_h["id"], s_h, "这个结论有什么证据支持？我想核对逻辑。")
        client.post(f"/api/workspaces/{ws_h['id']}/holistic/review", json={"force": True}).raise_for_status()
        client.post(f"/api/workspaces/{ws_lc['id']}/maintenance", json={"advance_days": 1}).raise_for_status()
        client.post(f"/api/workspaces/{ws_h['id']}/maintenance", json={"advance_days": 1}).raise_for_status()

        s_lc2 = client.post(f"/api/workspaces/{ws_lc['id']}/sessions", json={"title": "问好对照"}).json()["id"]
        s_h2 = client.post(f"/api/workspaces/{ws_h['id']}/sessions", json={"title": "问好对照"}).json()["id"]

        hi_lc = _send(client, ws_lc["id"], s_lc2, "你好")
        hi_h = _send(client, ws_h["id"], s_h2, "你好")
        assert hi_lc["debug"]["strategy"] == "lifecycle"
        assert hi_lc["debug"]["context_breakdown"]["long_term"]["unit"] == "bytes"
        assert hi_h["debug"]["strategy"] == "holistic"
        assert hi_h["debug"]["holistic"]["scene_tier"] == "minimal"
        assert hi_h["debug"]["holistic"]["budget_used"]["user_model"] == 0
        assert hi_h["debug"]["holistic"]["budget_used"]["recent_digest"] == 0
        assert hi_h["debug"]["holistic"]["rendered_note_ids"] == []
        assert hi_h["debug"]["context_breakdown"]["long_term"]["unit"] == "chars"

        # 其余四类请求：正常交流 / 明确回忆 / 拒绝提及 / 仅当前
        normal = _send(client, ws_h["id"], s_h2, "今天下午在阳台晒了会儿太阳。")
        assert normal["debug"]["holistic"]["scene_tier"] == "holistic"
        assert normal["debug"]["holistic"]["rendered_note_ids"]

        recall = _send(client, ws_h["id"], s_h2, "你还记得我当初为什么放弃老方案吗？")
        assert recall["debug"]["holistic"]["lookup"]["need_lookup"] is True
        assert any("老方案" in h["content"] for h in recall["debug"]["holistic"]["lookup"]["hits"])

        no_past = _send(client, ws_h["id"], s_h2, "随便给点周末放松灵感", history_mode="no_past_mention")
        assert no_past["debug"]["past_policy"] == "implicit_only"
        assert no_past["debug"]["holistic"]["rendered_note_ids"] == []
        assert no_past["debug"]["holistic"]["lookup"]["need_lookup"] is False

        cur_only = _send(client, ws_h["id"], s_h2, "只按这句给我起个标题", history_mode="current_only")
        assert cur_only["debug"]["past_policy"] == "current_only"
        assert cur_only["debug"]["memory_context"] == ""
        assert cur_only["debug"]["holistic"]["rendered_note_ids"] == []

        # 重试最后一条应保持 history_mode 与 past_policy 不降级
        retried = client.post(
            f"/api/workspaces/{ws_h['id']}/sessions/{s_h2}/turns/{cur_only['turn_id']}/retry",
        ).raise_for_status().json()
        assert retried["debug"]["history_mode"] == "current_only"
        assert retried["debug"]["past_policy"] == "current_only"
        assert retried["debug"]["memory_context"] == ""


# =====================================================================
# 2. 阿里云百炼思考强度适配、其他兼容端保留、工具回退收敛、思考链协议字段
# =====================================================================

def test_dashscope_reasoning_adapter_across_all_tiers_and_stages(tmp_path):
    captured: list[tuple[str, dict]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        path = request.url.path
        captured.append((path, body))
        if path.endswith("/embeddings"):
            return httpx.Response(200, json={"data": [{"index": i, "embedding": [0.1, 0.2, 0.3]} for i in range(len(body["input"]))]})
        if "response_format" in body:
            sys_msg = body["messages"][0]["content"]
            if "定期复盘整理模块" in sys_msg:
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"unchanged": true, "claims": [], "episodes": []}'}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories": [], "open_loops": []}'}}]})
        if "tools" in body:
            return httpx.Response(200, json={
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "reasoning_content": "PRIVATE_CHAIN_OF_THOUGHT_DO_NOT_PERSIST",
                        "tool_calls": [{
                            "id": "call_ds_1",
                            "type": "function",
                            "function": {"name": "search_past_memory", "arguments": json.dumps({"queries": ["手账"], "reason": "核实"}, ensure_ascii=False)},
                        }],
                    }
                }]
            })
        return httpx.Response(200, json={"choices": [{"message": {"content": "收到，明白。"}}]})

    dashscope_base = "https://dashscope.aliyuncs.com/compatible-mode/v1"
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        # Explicitly use standard mode so foreground extract is also verified across DashScope tiers.
        ws = client.app.state.store.create_workspace("百炼适配测试", "holistic", holistic_mode="standard")
        wid = ws["id"]
        sid = client.app.state.store.create_session(wid)["id"]
        # 写入一条早期记录并触发一次复盘，使后续对话激活 tools 路径
        s_old = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "早期"}).json()["id"]
        with client.app.state.store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid, s_old, "user", "我以前用纸质手账记日常。", utcnow(), uid()))
        client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()

        cases = [
            (None, {}),
            ("none", {"enable_thinking": False}),
            ("low", {"enable_thinking": True, "reasoning_effort": "low"}),
            ("high", {"enable_thinking": True, "reasoning_effort": "high"}),
            ("max", {"enable_thinking": True, "reasoning_effort": "max"}),
            ("medium", {"enable_thinking": True, "reasoning_effort": "high"}),
        ]
        for level, expected_params in cases:
            captured.clear()
            saved = client.put("/api/settings", json={
                "provider": "api",
                "base_url": dashscope_base,
                "model": "deepseek-v4.1-flash-1214",
                "api_key": "placeholder-key",
                "embedding_model": "text-embedding-v4",
                "reasoning_effort": level,
                "json_mode": True,
            }).raise_for_status().json()
            assert saved["reasoning_effort"] == level

            res = _send(client, wid, sid, f"帮我看看手账的事（档位 {level}）")
            assert res["debug"]["reasoning"]["selected"] == level
            assert res["debug"]["reasoning"]["submitted"] == expected_params
            assert res["debug"]["reasoning"]["provider_confirmed"] is False
            assert res["debug"]["reasoning"]["adapter"] == "dashscope"

            # 覆盖 extract / tool / reply_after_lookup / embed
            chat_reqs = [b for p, b in captured if p.endswith("/chat/completions")]
            embed_reqs = [b for p, b in captured if p.endswith("/embeddings")]
            assert len(chat_reqs) >= 3  # extract + reply(tools) + reply_after_lookup
            for body in chat_reqs:
                if expected_params:
                    for k, v in expected_params.items():
                        assert body.get(k) == v
                    if level == "none":
                        assert "reasoning_effort" not in body
                else:
                    assert "enable_thinking" not in body
                    assert "reasoning_effort" not in body
            for eb in embed_reqs:
                assert "enable_thinking" not in eb
                assert "reasoning_effort" not in eb

            # 验证思考模式下同轮工具回传保留了 reasoning_content，且绝未落盘到 SQLite 或调试输出
            followup_req = next(b for b in chat_reqs if any(m.get("role") == "tool" for m in b["messages"]))
            asst_tool_msg = next(m for m in followup_req["messages"] if m.get("role") == "assistant" and m.get("tool_calls"))
            assert asst_tool_msg.get("reasoning_content") == "PRIVATE_CHAIN_OF_THOUGHT_DO_NOT_PERSIST"
            assert "PRIVATE_CHAIN_OF_THOUGHT_DO_NOT_PERSIST" not in json.dumps(res, ensure_ascii=False)

            # 复盘调用也走同一适配函数
            captured.clear()
            client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()
            rev_reqs = [b for p, b in captured if p.endswith("/chat/completions")]
            assert len(rev_reqs) == 1
            if expected_params:
                for k, v in expected_params.items():
                    assert rev_reqs[0].get(k) == v
            else:
                assert "enable_thinking" not in rev_reqs[0] and "reasoning_effort" not in rev_reqs[0]

        # 全库扫描确保私有推理内容从未落盘
        for table in ("messages", "turns", "memories", "memory_changes"):
            rows = client.app.state.store.rows(f"SELECT * FROM {table}")
            assert "PRIVATE_CHAIN_OF_THOUGHT_DO_NOT_PERSIST" not in json.dumps(rows, ensure_ascii=False)


def test_other_openai_compatible_endpoints_preserve_reasoning_effort():
    cfg = {
        "provider": "api",
        "base_url": "https://api.example.com/v1",
        "model": "other-model",
        "reasoning_effort": "max",
    }
    assert adapt_reasoning_params(cfg) == {"reasoning_effort": "max"}
    aud = reasoning_audit(cfg)
    assert aud["adapter"] == "openai_compatible"
    assert aud["submitted"] == {"reasoning_effort": "max"}
    assert aud["provider_confirmed"] is False

    # 阿里云百炼区域/兼容子域名（*.aliyuncs.com）同样匹配同一适配函数
    regional = {
        "provider": "api",
        "base_url": "https://cn-beijing.bailian.aliyuncs.com/compatible-mode/v1",
        "model": "deepseek-v4.1-flash-1214",
        "reasoning_effort": "none",
    }
    assert adapt_reasoning_params(regional) == {"enable_thinking": False}
    assert reasoning_audit(regional)["adapter"] == "dashscope"


def test_invalid_reasoning_effort_400_not_tools_unsupported_and_real_tool_error_falls_back(tmp_path):
    assert _is_tools_unsupported_error(400, '{"message":"Invalid value for reasoning_effort"}') is False
    assert _is_tools_unsupported_error(400, '{"error":{"message":"tools parameter is not supported"}}') is True
    assert _is_tools_unsupported_error(422, '{"error":{"message":"Unrecognized field: tool_choice"}}') is True
    assert _is_tools_unsupported_error(400, '{"error":{"message":"Function calling is not supported"}}') is True

    calls: list[str] = []
    mode = {"case": "bad_reasoning"}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if mode["case"] == "timeout":
            calls.append("timeout")
            raise httpx.ReadTimeout("timed out")
        if mode["case"] == "empty":
            calls.append("empty")
            return httpx.Response(200, json={"choices": [{"message": {"role": "assistant", "content": "   "}}]})
        if "response_format" in body:
            calls.append("json")
            sys_msg = body["messages"][0]["content"]
            if "定期复盘整理模块" in sys_msg:
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"unchanged": true, "claims": [], "episodes": []}'}}]})
            if "历史补查决策器" in sys_msg:
                return httpx.Response(200, json={"choices": [{"message": {"content": '{"need_lookup": false, "queries": [], "reason": "ok"}'}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories": [], "open_loops": []}'}}]})
        if "tools" in body:
            calls.append("tools")
            if mode["case"] == "bad_reasoning":
                return httpx.Response(400, json={"message": "Invalid value for reasoning_effort"})
            if mode["case"] == "tools_unsupported":
                return httpx.Response(400, json={"error": {"message": "tools parameter is not supported"}})
        calls.append("plain")
        return httpx.Response(200, json={"choices": [{"message": {"content": "正常回退回复。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://api.example.com/v1",
            "model": "test-model",
            "api_key": "sk-secret-abc",
            "reasoning_effort": "max",
        }).raise_for_status()
        ws = client.post("/api/workspaces", json={"name": "错误分流", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        s_old = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "旧"}).json()["id"]
        with client.app.state.store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid, s_old, "user", "早期记录内容。", utcnow(), uid()))
        client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()
        s_new = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "新"}).json()["id"]

        # 1) 无效 reasoning_effort 400：绝不能误判为 ToolsUnsupportedError，不得多花一次 JSON 回退调用
        calls.clear()
        resp = client.post(f"/api/workspaces/{wid}/sessions/{s_new}/chat", json={"content": "聊点别的事吧", "request_id": uid()})
        assert resp.status_code == 502
        assert "Invalid value for reasoning_effort" in resp.json()["detail"]
        assert "tools" in calls and "plain" not in calls

        # 2) 真正不支持 tools 才回退
        mode["case"] = "tools_unsupported"
        calls.clear()
        ok_fb = _send(client, wid, s_new, "再试一次工具回退")
        assert "tools" in calls and "plain" in calls
        assert any("不支持只读工具调用" in w for w in ok_fb["debug"]["warnings"])

        # 3) 空回与超时均返回清晰 ProviderError（502）
        mode["case"] = "empty"
        r_empty = client.post(f"/api/workspaces/{wid}/sessions/{s_new}/chat", json={"content": "测试空回", "request_id": uid()})
        assert r_empty.status_code == 502

        mode["case"] = "timeout"
        r_to = client.post(f"/api/workspaces/{wid}/sessions/{s_new}/chat", json={"content": "测试超时", "request_id": uid()})
        assert r_to.status_code == 502
        assert "超过75秒" in r_to.json()["detail"] and "不等于密钥错误" in r_to.json()["detail"]


# =====================================================================
# 3. 归档真正影响 recent_digest + 长期偏好/混合来源/撤回/同句双事实/无卡/头尾保留
# =====================================================================

def test_appendix_repro_archived_recent_digest_fades_while_recall_still_works(tmp_path):
    s = Store(tmp_path / "example.sqlite3")
    w = s.create_workspace("测试", "holistic", holistic_mode="standard")["id"]
    sid = s.create_session(w)["id"]
    mid, text = uid(), "我收了一张带贝壳的邮票。"
    with s.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid, w, sid, "user", text, utcnow(), uid()))
    h, m = HolisticEngine(s), MemoryEngine(s)
    m.ingest(w, mid, [Candidate(kind="episode", key="stamp", content="收贝壳邮票", evidence_quote=text, importance=0.25)])
    out = HolisticReviewOutput(claims=[dict(section="recent_digest", text="最近收了贝壳邮票。", quotes=[dict(message_id=mid, quote=text)])])
    h.apply_review_output(w, h.prepare_review_inputs(w, m), out, memory_engine=m)

    # 第 0 天：普通话题带 recent_digest（含贝壳），寒暄不带
    m.maintain(w, 0)
    active0 = h.eligible_cards(w, m, include_archived=False)
    assert len(active0) == 1
    ctx0_hi = h.assemble_context(w, "你好", h.get_state(w), [], {}, active_cards=active0)
    ctx0_park = h.assemble_context(w, "公园开放了", h.get_state(w), [], {}, active_cards=active0)
    assert "贝壳" not in ctx0_hi["context"]
    assert "recent_digest" in ctx0_park["used_sections"] and "贝壳" in ctx0_park["context"]

    # 第 15 天与第 90 天（不新增任何消息）：卡已归档 -> 近期笔记自动退场，不再以“最近”口吻注入
    for delta in (15, 75):
        m.maintain(w, delta)
        active = h.eligible_cards(w, m, include_archived=False)
        assert len(active) == 0
        for query in ("你好", "公园开放了"):
            x = h.assemble_context(w, query, h.get_state(w), [], {}, active_cards=active)
            assert "recent_digest" not in x["used_sections"]
            assert "贝壳" not in x["context"]

    # 显式追问邮票仍可查回原话
    assert any(text in item["content"] for item in h.controlled_search(w, m, ["邮票"]))


def test_archiving_preserves_long_term_preferences_and_revisions(tmp_path):
    s = Store(tmp_path / "long_pref.sqlite3")
    w = s.create_workspace("长期偏好", "holistic")["id"]
    sid = s.create_session(w)["id"]
    h, m = HolisticEngine(s), MemoryEngine(s)
    m1, m2 = uid(), uid()
    t1, t2 = "以前喜欢在咖啡馆写东西。", "后来改口了，现在只在安静图书馆写。"
    with s.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m1, w, sid, "user", t1, s.now(w), uid()))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m2, w, sid, "user", t2, s.now(w), uid()))
    m.ingest(w, m1, [Candidate(kind="fact", key="place", content="喜欢咖啡馆", evidence_quote=t1, importance=0.25)])
    m.ingest(w, m2, [Candidate(kind="fact", key="place_new", content="现在只在图书馆写", evidence_quote=t2, importance=0.25)])
    out = HolisticReviewOutput(claims=[
        dict(section="user_model", text="以前喜欢在咖啡馆写，后来明确改口现在只在安静图书馆写。", quotes=[
            dict(message_id=m1, quote=t1), dict(message_id=m2, quote=t2),
        ]),
    ])
    h.apply_review_output(w, h.prepare_review_inputs(w, m), out, memory_engine=m)
    m.maintain(w, 90)
    st = h.get_state(w)
    assert "图书馆" in st["user_model"]
    x = h.assemble_context(w, "周末去哪写东西？", st, [], {})
    assert "图书馆" in x["context"]


def test_recent_digest_mixed_sources_retracted_same_sentence_and_cardless(tmp_path):
    s = Store(tmp_path / "edge_cases.sqlite3")
    w = s.create_workspace("边界验证", "holistic", holistic_mode="standard")["id"]
    sid = s.create_session(w)["id"]
    h, m = HolisticEngine(s), MemoryEngine(s)

    # 1) 同句双事实：猫名高重要度(0.9，第 15 天仍活跃) vs 贝壳邮票低重要度(0.25，第 15 天归档)
    mid_dual = uid()
    dual_text = "我猫叫桂圆，另外我顺手收了一张带贝壳的邮票。"
    # 2) 无卡短期条目（只存消息不建卡）
    mid_cardless = uid()
    cardless_text = "今天路过巷口看到一只橘猫在打盹。"
    # 3) 混合多条来源（旧卡会归档，新卡仍活跃）
    mid_mix1 = uid()
    mix1_text = "周一买了木工砂纸准备修书桌。"
    with s.connect() as db:
        for mid, txt in ((mid_dual, dual_text), (mid_cardless, cardless_text), (mid_mix1, mix1_text)):
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid, w, sid, "user", txt, s.now(w), uid()))
    cat_ids, _ = m.ingest(w, mid_dual, [
        Candidate(kind="fact", key="cat_name", content="猫叫桂圆", evidence_quote="我猫叫桂圆", importance=0.9),
        Candidate(kind="episode", key="stamp", content="收贝壳邮票", evidence_quote="我顺手收了一张带贝壳的邮票", importance=0.25),
    ])
    m.ingest(w, mid_mix1, [
        Candidate(kind="episode", key="desk_1", content="买砂纸修书桌", evidence_quote=mix1_text, importance=0.25),
    ])

    # 推进 10 天后加入混合来源的第 2 条（高重要度活跃卡）
    m.maintain(w, 10)
    mid_mix2 = uid()
    mix2_text = "今天终于把书桌打磨上蜡修好了。"
    with s.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid_mix2, w, sid, "user", mix2_text, s.now(w), uid()))
    m.ingest(w, mid_mix2, [
        Candidate(kind="episode", key="desk_2", content="书桌打磨上蜡修好了", evidence_quote=mix2_text, importance=0.85),
    ])

    out = HolisticReviewOutput(claims=[
        # 同句双事实：即使邮票条引了整句，也能按语义消歧只绑邮票卡；猫条只绑猫卡
        dict(section="recent_digest", text="养的猫叫桂圆。", quotes=[dict(message_id=mid_dual, quote="我猫叫桂圆")]),
        dict(section="recent_digest", text="最近收了贝壳邮票。", quotes=[dict(message_id=mid_dual, quote=dual_text)]),
        dict(section="recent_digest", text="最近路过巷口看到橘猫打盹。", quotes=[dict(message_id=mid_cardless, quote=cardless_text)]),
        dict(section="recent_digest", text="这阵子在修书桌并打磨上蜡。", quotes=[
            dict(message_id=mid_mix1, quote=mix1_text),
            dict(message_id=mid_mix2, quote=mix2_text),
        ]),
    ])
    h.apply_review_output(w, h.prepare_review_inputs(w, m), out, memory_engine=m)

    # 再推进 6 天（总第 16 天）：
    # - 邮票卡(第 0 天, I=0.25) 已归档 -> 贝壳邮票退场
    # - 猫卡(第 0 天, I=0.9) 仍活跃 -> 桂圆仍在
    # - 混合来源(desk_1 归档但 desk_2 活跃) -> 修书桌仍在
    # - 无卡条目(第 0 天, 16天 > 14天且 <= 30天) -> 降级带日期历史参考，不再说“最近”
    m.maintain(w, 6)
    st16 = h.get_state(w)
    ctx16 = h.assemble_context(w, "随便聊聊周末安排", st16, [], {})["context"]
    assert "桂圆" in ctx16
    assert "贝壳" not in ctx16
    assert "修书桌" in ctx16
    assert "历史参考" in ctx16 and "橘猫" in ctx16
    assert "最近路过巷口" not in ctx16

    # 再推进 20 天（总第 36 天）：无卡条目 > 30 天 -> 退场
    m.maintain(w, 20)
    st36 = h.get_state(w)
    ctx36 = h.assemble_context(w, "随便聊聊周末安排", st36, [], {})["context"]
    assert "橘猫" not in ctx36
    assert "桂圆" in ctx36  # 猫卡 I=0.9，第 36 天仍活跃！

    # 撤回猫卡 -> 与归档不同，撤回立即阻断衍生内容
    m.edit(w, cat_ids[0], MemoryEdit(status="retracted"))
    st_ret = h.get_state(w)
    ctx_ret = h.assemble_context(w, "随便聊聊", st_ret, [], {})["context"]
    assert "桂圆" not in ctx_ret


def test_review_payload_preserves_tail_correction_and_prioritizes_batch_cards(tmp_path):
    captured_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured_payloads.append(json.loads(body["messages"][-1]["content"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": '{"unchanged": true, "claims": [], "episodes": []}'}}]})

    store = Store(tmp_path / "trunc.sqlite3")
    from yuyi.config import Settings
    settings = Settings(tmp_path)
    prov = Provider(settings, store, httpx.MockTransport(handler))
    h, m = HolisticEngine(store), MemoryEngine(store)
    wid = store.create_workspace("截断测试", "holistic")["id"]
    sid = store.create_session(wid)["id"]

    # 创建 28 条旧卡，再创建 1 条超过 700 字、末尾包含修正的长消息及对应本批卡
    for i in range(28):
        mid_i = uid()
        txt_i = f"旧记录条目编号 {i}，普通内容。"
        with store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid_i, wid, sid, "user", txt_i, store.now(wid), uid()))
        m.ingest(wid, mid_i, [Candidate(kind="episode", key=f"old_{i}", content=txt_i, evidence_quote=txt_i, importance=0.3)])

    long_tail_correction = "刚才说反了，其实我最后选的是蓝莓派。"
    long_msg = "前面先铺垫一大段背景描述。" * 60 + long_tail_correction
    assert len(long_msg) > 700
    mid_long = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (mid_long, wid, sid, "user", long_msg, store.now(wid), uid()))
    batch_card_ids, _ = m.ingest(wid, mid_long, [
        Candidate(kind="fact", key="pie_choice", content="最后选的是蓝莓派", evidence_quote=long_tail_correction, importance=0.4),
    ])

    cfg = {**settings.snapshot(), "provider": "api", "model": "mock", "base_url": "https://api.example.com/v1"}
    h.review(wid, uid(), prov, m, cfg)
    assert captured_payloads
    sent = captured_payloads[-1]
    long_entry = next(x for x in sent["recent_dialogue_messages"] if x["id"] == mid_long)
    assert long_entry["truncated"] is True
    assert "蓝莓派" in long_entry["content"]
    assert mid_long in sent["input_truncation"]["clipped_message_ids"]
    assert sent["input_truncation"]["full_history_shown"] is False
    assert sent["input_truncation"]["cards_included"] == 24
    assert sent["input_truncation"]["cards_omitted"] >= 5
    # 本批关联卡必须优先进入前 24 张卡快照
    assert any(c["id"] == batch_card_ids[0] and c["in_current_batch"] is True for c in sent["card_lifecycle_snapshot"])


# =====================================================================
# 4. 原话注解 [N1] 按条核对、安全拦截（N99/跨空间/临排除/不提往事/仅当前）与归属规则
# =====================================================================

def test_note_id_on_demand_lookup_and_security_guards(tmp_path):
    tool_outputs: list[str] = []
    req_case = {"note_ids": ["N1"], "exclude_before_tool": None}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories": [], "open_loops": []}'}}]})
        if "tools" in body:
            return httpx.Response(200, json={
                "choices": [{
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_note_1",
                            "type": "function",
                            "function": {
                                "name": "search_past_memory",
                                "arguments": json.dumps({"note_ids": req_case["note_ids"], "reason": "按编号核对原话"}, ensure_ascii=False),
                            },
                        }],
                    }
                }]
            })
        tool_msg = next((m["content"] for m in body["messages"] if m.get("role") == "tool"), "")
        if tool_msg:
            tool_outputs.append(tool_msg)
        return httpx.Response(200, json={"choices": [{"message": {"content": "已按核对结果回应。"}}]})

    # 确认复盘提示词包含严格的归属、否定与转述要求（不宣称带引文就不会错）
    assert "带原话引文并不等于不会理解错" in HOLISTIC_REVIEW_PROMPT
    assert "朋友" in HOLISTIC_REVIEW_PROMPT and "同句出现两个人" in HOLISTIC_REVIEW_PROMPT

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        client.put("/api/settings", json={
            "provider": "api", "base_url": "https://api.example.com/v1", "model": "mock-m", "api_key": "k",
        }).raise_for_status()
        ws_a = client.post("/api/workspaces", json={"name": "空间A", "strategy": "holistic"}).raise_for_status().json()
        ws_b = client.post("/api/workspaces", json={"name": "空间B", "strategy": "holistic"}).raise_for_status().json()
        wid_a, wid_b = ws_a["id"], ws_b["id"]
        s_a1 = client.get(f"/api/workspaces/{wid_a}/sessions").json()[0]["id"]
        s_b1 = client.get(f"/api/workspaces/{wid_b}/sessions").json()[0]["id"]

        h = client.app.state.service.holistic
        m = client.app.state.service.memory
        store = client.app.state.store

        # 在空间 A 写入朋友口味 / 同句两人 / 改口反例，并用结构化 claims 写入
        m_friend = uid()
        txt_friend = "我朋友小周特别喜欢吃香菜，但我自己一点也不吃香菜。"
        m_rev = uid()
        txt_rev = "我以前喜欢喝美式，现在彻底改喝拿铁了。"
        m_secret_b = uid()
        txt_b = "空间B的机密笔记：暗语松鼠。"
        with store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_friend, wid_a, s_a1, "user", txt_friend, utcnow(), uid()))
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_rev, wid_a, s_a1, "user", txt_rev, utcnow(), uid()))
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_secret_b, wid_b, s_b1, "user", txt_b, utcnow(), uid()))

        h.apply_review_output(wid_a, h.prepare_review_inputs(wid_a, m), HolisticReviewOutput(claims=[
            dict(section="user_model", basis="user_fact", text="朋友小周喜欢香菜，但用户本人不吃香菜。", quotes=[dict(message_id=m_friend, quote=txt_friend)]),
            dict(section="user_model", basis="user_fact", text="以前喝美式，现在改喝拿铁。", quotes=[dict(message_id=m_rev, quote=txt_rev)]),
        ]), memory_engine=m)
        h.apply_review_output(wid_b, h.prepare_review_inputs(wid_b, m), HolisticReviewOutput(claims=[
            dict(section="user_model", basis="user_fact", text="空间B暗语松鼠。", quotes=[dict(message_id=m_secret_b, quote=txt_b)]),
        ]), memory_engine=m)

        s_a2 = client.post(f"/api/workspaces/{wid_a}/sessions", json={"title": "核对测试"}).json()["id"]

        # 1) 正常按 [N1] 核对：只传 note_ids（不传 queries）也能精准取回原话，且保留正确归属
        req_case["note_ids"] = ["N1"]
        tool_outputs.clear()
        res_ok = _send(client, wid_a, s_a2, "中午点菜要不要加香菜？")
        assert "[N1]" in res_ok["debug"]["memory_context"]
        assert "N1" in res_ok["debug"]["holistic"]["rendered_note_ids"]
        assert tool_outputs and "朋友小周特别喜欢吃香菜，但我自己一点也不吃香菜" in tool_outputs[-1]
        assert "松鼠" not in tool_outputs[-1]  # 跨空间绝对隔离

        # 2) 模型编造 N99：必须被拦截，不得访问任意消息
        req_case["note_ids"] = ["N99"]
        tool_outputs.clear()
        res_bad = _send(client, wid_a, s_a2, "再帮我核对一下别的事")
        assert "N99" in (res_bad["debug"]["holistic"]["lookup"].get("rejected_note_ids") or [])
        assert tool_outputs and "已拒绝访问" in tool_outputs[-1]

        # 3) no_past_mention 不传 [N1] 编号也不开放工具；current_only 连笔记与编号都不传
        tool_outputs.clear()
        res_np = _send(client, wid_a, s_a2, "帮我选杯喝的", history_mode="no_past_mention")
        assert "[N1]" not in res_np["debug"]["memory_context"]
        assert res_np["debug"]["holistic"]["rendered_note_ids"] == []
        assert not tool_outputs

        res_co = _send(client, wid_a, s_a2, "只看这句推荐饮品", history_mode="current_only")
        assert res_co["debug"]["memory_context"] == ""
        assert res_co["debug"]["holistic"]["rendered_note_ids"] == []
        assert not tool_outputs

        # 4) 工具执行前临时排除原话 -> resolve_note_ids 实时重校验立即阻断
        h.exclude_evidence(wid_a, m_friend)
        hits_after_excl, rej_after_excl = h.resolve_note_ids(wid_a, ["N1"], allowed_note_ids={"N1"})
        assert hits_after_excl == [] and "N1" in rej_after_excl
