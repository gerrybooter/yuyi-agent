"""Tests for v0.5.1 holistic 4-layer synergy strategy (offline, zero network calls)."""
import json
from datetime import datetime, timedelta

import httpx
import pytest
from fastapi.testclient import TestClient

from yuyi.app import create_app
from yuyi.holistic import HOLISTIC_TOTAL_CHARS
from yuyi.store import uid


@pytest.fixture
def client(tmp_path):
    def forbid(_):
        pytest.fail("Unexpected network call in offline holistic test")

    app = create_app(tmp_path, httpx.MockTransport(forbid))
    st = app.state.store
    st.now = lambda wid: (datetime(2026, 1, 1, 12) + timedelta(days=st.workspace(wid)["clock_days"])).isoformat()
    with TestClient(app) as c:
        yield c


def send(client, root, sid, text):
    return client.post(
        f"{root}/sessions/{sid}/chat",
        json={"content": text, "request_id": uid()},
    ).raise_for_status().json()


def test_holistic_demo_counter_evidence_and_agentic_lookup(client):
    sample = client.post("/api/demo/holistic").raise_for_status().json()
    wid = sample["workspace"]["id"]
    sid = sample["session"]["id"]
    root = f"/api/workspaces/{wid}"

    state = client.get(f"{root}/holistic").raise_for_status().json()
    assert state["enabled"] is True
    assert state["version"] >= 1
    assert "两面证据" in state["user_model"]
    assert state["relationship_model"] and state["self_model"] and state["recent_digest"]
    assert len(state["evidence"]) >= 3
    assert state["budget"]["blocks_used"] <= HOLISTIC_TOTAL_CHARS

    # 1. Explicit past-decision query triggers controlled Agentic DB Lookup and retrieves Day 0 reason
    recall = send(client, root, sid, "你还记得我当初为什么放弃那个老方案吗？")
    h_dbg = recall["debug"]["holistic"]
    assert h_dbg["scene_tier"] == "full"
    assert h_dbg["lookup"]["need_lookup"] is True
    assert h_dbg["lookup"]["hits"]
    assert any("老方案" in h["content"] or "纯全文总结" in h["content"] for h in h_dbg["lookup"]["hits"])
    assert h_dbg["total_chars"] <= HOLISTIC_TOTAL_CHARS

    # 2. Casual greeting uses minimal tier: dramatically smaller prompt, skips user_model & lookup
    hi = send(client, root, sid, "早啊")
    assert hi["debug"]["holistic"]["scene_tier"] == "minimal"
    assert hi["debug"]["holistic"]["lookup"]["need_lookup"] is False
    assert hi["debug"]["holistic"]["budget_used"]["user_model"] == 0
    assert hi["debug"]["holistic"]["budget_used"]["recent_digest"] == 0
    assert hi["debug"]["holistic"]["total_chars"] < 550

    # 3. New-topic casual recommendation uses focused tier with implicitness restraint & skips DB lookup
    casual = send(client, root, sid, "有什么悬疑片推荐？")
    assert casual["debug"]["holistic"]["scene_tier"] == "focused"
    assert casual["debug"]["holistic"]["lookup"]["need_lookup"] is False
    assert casual["debug"]["holistic"]["temp_override"] is False
    assert "严禁点破" in casual["debug"]["memory_context"]
    assert casual["debug"]["holistic"]["budget_used"]["recent_digest"] == 0

    # 4. Temporary relax request suspends user_model habits cleanly
    relax = send(client, root, sid, "今天不想动脑，推荐部轻松的电影。")
    assert relax["debug"]["holistic"]["scene_tier"] == "focused"
    assert relax["debug"]["holistic"]["temp_override"] is True
    assert relax["debug"]["holistic"]["budget_used"]["user_model"] == 0
    assert "完全放下过往" in relax["debug"]["memory_context"]

    # Demo workspace never invokes paid LLM APIs
    assert client.get(f"{root}/stats").json()["llm"]["calls"] == 0


def test_holistic_excluded_message_blocks_card_backflow_in_review_and_lookup(client):
    """P0 regression (Codex audit): clicking '不作依据' MUST block BOTH the raw message AND derived cards!"""
    ws = client.post("/api/workspaces", json={"name": "排除防回流", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid1 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid1, "上次去星砂影院看了场午夜电影，印象特别深。")
    send(client, root, sid1, "这份实验结论有什么证据支持？我想核对推导过程。")

    rev1 = client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
    assert rev1["version"] == 1
    st = client.app.state.store
    cinema_msg = st.one("SELECT id FROM messages WHERE workspace_id=? AND content LIKE '%星砂影院%'", (wid,))
    assert cinema_msg is not None

    # Verify a memory card WAS created from that message
    cards = client.get(f"{root}/memories").json()
    assert any("星砂影院" in c["content"] for c in cards)

    # User clicks "不作依据" on the cinema message
    after_excl = client.delete(f"{root}/holistic/evidence/{cinema_msg['id']}").raise_for_status().json()
    assert after_excl["dirty"] is True
    assert after_excl["user_model"] == ""
    # Original message stays intact in DB
    assert st.one("SELECT id FROM messages WHERE id=?", (cinema_msg["id"],))

    # Next review MUST NOT receive the cinema card or mention 星砂影院
    rebuilt = client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
    assert rebuilt["dirty"] is False
    assert "星砂影院" not in json.dumps(rebuilt, ensure_ascii=False)

    # Agentic lookup MUST NOT retrieve the cinema card or raw message either!
    sid2 = client.post(f"{root}/sessions", json={"title": "追问影院"}).json()["id"]
    res = send(client, root, sid2, "你还记得我上次去星砂影院看电影吗？")
    assert "星砂影院" not in res["debug"]["memory_context"]
    assert not any("星砂影院" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])


def test_holistic_session_deletion_blocks_backflow(client):
    sample = client.post("/api/demo/holistic").raise_for_status().json()
    wid = sample["workspace"]["id"]
    sid = sample["session"]["id"]
    root = f"/api/workspaces/{wid}"
    st = client.app.state.store

    sessions = client.get(f"{root}/sessions").json()
    day0_sess = next(s for s in sessions if "老方案" in s["title"])
    client.delete(f"{root}/sessions/{day0_sess['id']}").raise_for_status()
    after_del = client.get(f"{root}/holistic").json()
    assert after_del["dirty"] is True
    res = send(client, root, sid, "你还记得我当初为什么放弃那个老方案吗？")
    assert "纯全文总结" not in res["debug"]["memory_context"]
    assert not any("纯全文总结" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])
    assert not st.rows("PRAGMA foreign_key_check")


def test_holistic_retracted_and_superseded_cards_cannot_leak_via_lookup(client):
    ws = client.post("/api/workspaces", json={"name": "撤回与替代测试", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid1 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid1, "上次去星砂影院看了场午夜电影，印象特别深。")
    client.post(f"{root}/maintenance", json={"advance_days": 20}).raise_for_status()

    cards = client.get(f"{root}/memories").json()
    cinema_card = next(c for c in cards if "星砂影院" in c["content"])
    client.patch(f"{root}/memories/{cinema_card['id']}", json={"status": "retracted"}).raise_for_status()

    sid2 = client.post(f"{root}/sessions", json={"title": "追问测试"}).json()["id"]
    res = send(client, root, sid2, "你还记得我上次去哪家影院看电影吗？")
    assert "星砂影院" not in res["debug"]["memory_context"]
    assert not any("星砂影院" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])


def test_holistic_retracting_one_card_preserves_unrelated_earlier_history(client):
    """Surgical blocking regression: retracting a Day 20 card MUST NOT erase unrelated Day 0 history!"""
    ws = client.post("/api/workspaces", json={"name": "精准阻断不失忆", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid0 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid0, "今天顺手把原来那套纸质手账法换掉了，每次抄写太耗时。")
    client.post(f"{root}/maintenance", json={"advance_days": 20}).raise_for_status()
    sid1 = client.post(f"{root}/sessions", json={"title": "影院记录"}).json()["id"]
    send(client, root, sid1, "上次去星砂影院看了场午夜电影，印象特别深。")
    client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()

    # Retract ONLY the Day 20 cinema card
    cards = client.get(f"{root}/memories").json()
    cinema_card = next(c for c in cards if "星砂影院" in c["content"])
    client.patch(f"{root}/memories/{cinema_card['id']}", json={"status": "retracted"}).raise_for_status()

    # Advance 75 more days so Day 0 notebook card archives
    client.post(f"{root}/maintenance", json={"advance_days": 75}).raise_for_status()
    rebuilt = client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
    assert "星砂影院" not in json.dumps(rebuilt, ensure_ascii=False)

    # Day 0 unrelated archived notebook decision MUST STILL be retrievable via controlled lookup!
    sid2 = client.post(f"{root}/sessions", json={"title": "追问手账"}).json()["id"]
    res = send(client, root, sid2, "你还记得我最早为什么换掉原来那套纸质手账法吗？")
    assert res["debug"]["holistic"]["lookup"]["need_lookup"] is True
    assert any("纸质手账" in h["content"] for h in res["debug"]["holistic"]["lookup"]["hits"])
    assert "星砂影院" not in res["debug"]["memory_context"]


def test_holistic_ungrounded_hallucination_blocked_in_both_claims_and_flat_paths(tmp_path):
    """P0 regression (Codex audit): hallucinated judgment with fake quote MUST NOT be saved into holistic_state!"""
    mode = {"use_claims": True}

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            if mode["use_claims"]:
                out = {
                    "claims": [
                        {
                            "section": "user_model",
                            "text": "用户非常讨厌所有电影。",
                            "scope": "娱乐",
                            "quotes": [{"message_id": "nonexistent-id", "quote": "我讨厌所有电影"}],
                        }
                    ]
                }
            else:
                out = {
                    "user_model": "用户非常讨厌所有电影。",
                    "relationship_model": "我们无话不谈。",
                    "self_model": "我是余忆。",
                    "recent_digest": "聊了电影。",
                    "evidence": [
                        {"section": "user_model", "claim": "讨厌电影", "message_id": "fake-id", "quote": "不存在的假话"}
                    ],
                }
            content = json.dumps(out, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            content = "好的，今天吃鸡蛋挺清淡的。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "幻觉拦截", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "今天午饭吃的鸡蛋。")

        # 1. Claims path blocks ungrounded hallucination completely
        mode["use_claims"] = True
        rev_claims = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in rev_claims["user_model"]
        assert rev_claims["user_model"] == ""
        assert rev_claims["evidence"] == []
        assert len(rev_claims["warnings"]) >= 1

        # 2. Legacy flat path ALSO blocks ungrounded hallucination completely
        mode["use_claims"] = False
        rev_flat = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in rev_flat["user_model"]
        assert rev_flat["user_model"] == ""
        assert rev_flat["relationship_model"] == ""
        assert rev_flat["recent_digest"] == ""
        assert len(rev_flat["warnings"]) >= 1

        # 3. Next turn prompt MUST NOT contain the hallucinated claim
        sid2 = c.post(f"{root}/sessions", json={"title": "新窗口"}).json()["id"]
        nxt = send(c, root, sid2, "有什么悬疑片推荐？")
        assert "讨厌所有电影" not in nxt["debug"]["memory_context"]


def test_holistic_live_claims_protocol_verifies_quotes_and_rejects_hallucinations(tmp_path):
    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            real_user_msg = next(m for m in payload["recent_dialogue_messages"] if m["role"] == "user")
            real_asst_msg = next((m for m in payload["recent_dialogue_messages"] if m["role"] == "assistant"), None)
            out = {
                "claims": [
                    {
                        "section": "user_model",
                        "text": "重视方法的可追溯性与细节准确度。",
                        "scope": "工作方法",
                        "quotes": [{"message_id": real_user_msg["id"], "quote": real_user_msg["content"][:10]}],
                    },
                    {
                        "section": "user_model",
                        "text": "编造的无效判断应当被丢弃。",
                        "scope": "假判断",
                        "quotes": [{"message_id": real_user_msg["id"], "quote": "从未说过的假话"}],
                    },
                    *(
                        [{
                            "section": "relationship_model",
                            "text": "拿助手冒充用户会被丢弃。",
                            "quotes": [{"message_id": real_asst_msg["id"], "quote": real_asst_msg["content"][:6]}],
                        }]
                        if real_asst_msg else []
                    ),
                ]
            }
            content = json.dumps(out, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            q = json.loads(body["messages"][-1]["content"])["current_query"]
            need = "手账" in q
            content = json.dumps({"need_lookup": need, "queries": ["纸质手账法"] if need else [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            content = "这是模拟的真实模型回复。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "API协同", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "我决定把原来那套纸质手账法换掉，因为抄写太耗时。")
        rev = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "可追溯性" in rev["user_model"]
        assert "编造的无效判断" not in rev["user_model"]
        assert rev["relationship_model"] == ""
        assert len(rev["evidence"]) == 1
        assert len(rev["warnings"]) >= 2

        sid2 = c.post(f"{root}/sessions", json={"title": "新窗口"}).json()["id"]
        reply = send(c, root, sid2, "你还记得我最早为什么换掉原来那套纸质手账法吗？")
        assert reply["debug"]["holistic"]["lookup"]["need_lookup"] is True
        assert any("手账" in h["content"] for h in reply["debug"]["holistic"]["lookup"]["hits"])
        assert reply["debug"]["holistic"]["total_chars"] <= HOLISTIC_TOTAL_CHARS


@pytest.mark.parametrize("strategy", ["lifecycle", "summary", "none"])
def test_non_holistic_workspace_rejects_holistic_review(client, strategy):
    ws = client.post("/api/workspaces", json={"name": f"对照-{strategy}", "strategy": strategy}).raise_for_status().json()
    root = f"/api/workspaces/{ws['id']}"
    assert client.get(f"{root}/holistic").json()["enabled"] is False
    assert client.post(f"{root}/holistic/review", json={"force": True}).status_code == 400


@pytest.mark.parametrize(
    "query",
    [
        "你还记得我最早为什么换掉原来那套纸质手账法吗？",
        "我为什么不用纸质手账了？",
        "我为啥不用纸质手账了？",
        "手账那会儿为啥换掉的？",
        "我记手账遇到了什么问题？",
    ],
)
def test_holistic_colloquial_recall_variants_all_trigger_lookup(client, query):
    """P0 regression (Codex v0.5.2): all colloquial recall phrasings MUST reach lookup and recover Day 0."""
    ws = client.post("/api/workspaces", json={"name": "口语翻库", "strategy": "holistic"}).raise_for_status().json()
    wid = ws["id"]
    root = f"/api/workspaces/{wid}"
    sid0 = client.get(f"{root}/sessions").json()[0]["id"]
    send(client, root, sid0, "今天顺手把原来那套按颜色分类的纸质手账法换掉了，每次抄写太耗时，翻找旧笔记也老对不上日期。")
    client.post(f"{root}/maintenance", json={"advance_days": 95}).raise_for_status()
    client.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()

    sid1 = client.post(f"{root}/sessions", json={"title": "口语追问"}).json()["id"]
    res = send(client, root, sid1, query)
    lk = res["debug"]["holistic"]["lookup"]
    assert lk["need_lookup"] is True, f"Failed to trigger lookup for: {query}"
    assert any("纸质手账" in h["content"] for h in lk["hits"]), f"Failed to recover notebook note for: {query}"


@pytest.mark.parametrize(
    "utterance",
    [
        "我拿到录取了！",
        "我又没考过",
        "我是不是不适合写东西",
        "我又卡住了",
        "我到底适不适合写小说？",
    ],
)
def test_holistic_substantive_short_utterances_never_downgrade_to_minimal(client, utterance):
    """P0 regression (Codex v0.5.2): only true greetings use minimal; real life/emotion lines MUST NOT."""
    from yuyi.holistic import classify_holistic_scene

    tier, _ = classify_holistic_scene(utterance)
    assert tier != "minimal", f"Misclassified as minimal: {utterance}"
    assert tier == "full"


def test_holistic_mixed_real_and_fake_quote_drops_entire_claim_and_blocks_flat_borrowing(tmp_path):
    """P0 regression (Codex v0.5.2): mixing 1 real quote + 1 fake quote MUST drop the ENTIRE claim."""
    stage = {"mode": "seed"}

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            real_msg = next(m for m in payload["recent_dialogue_messages"] if m["role"] == "user")
            if stage["mode"] == "seed":
                out = {
                    "claims": [
                        {
                            "section": "user_model",
                            "text": "午饭吃了鸡蛋。",
                            "quotes": [{"message_id": real_msg["id"], "quote": "鸡蛋"}],
                        }
                    ]
                }
            elif stage["mode"] == "mixed_claims":
                out = {
                    "claims": [
                        {
                            "section": "user_model",
                            "text": "用户今天吃了鸡蛋，而且讨厌所有电影。",
                            "quotes": [
                                {"message_id": real_msg["id"], "quote": "鸡蛋"},
                                {"message_id": real_msg["id"], "quote": "我讨厌电影"},
                            ],
                        }
                    ]
                }
            else:
                # Legacy flat mode trying to smuggle hallucinated text by borrowing prior valid evidence
                out = {
                    "user_model": "用户今天吃了鸡蛋，而且讨厌所有电影。",
                    "relationship_model": "",
                    "self_model": "",
                    "recent_digest": "",
                    "evidence": [],
                }
            content = json.dumps(out, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            content = "挺清淡的。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "原子核验", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "今天午饭吃的鸡蛋。")

        # Seed valid v1 state
        stage["mode"] = "seed"
        v1 = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "鸡蛋" in v1["user_model"]

        # Mixed 1 real + 1 fake quote -> entire tainted claim MUST be dropped!
        stage["mode"] = "mixed_claims"
        v2 = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in v2["user_model"]
        assert v2["user_model"] == ""

        # Re-seed v1, then try legacy flat smuggling without new verified evidence -> blocked!
        stage["mode"] = "seed"
        c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()
        stage["mode"] = "flat_borrow"
        v3 = c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "讨厌所有电影" not in v3["user_model"]


def test_holistic_exclusion_blocks_paired_assistant_reply_and_retract_hides_notice(tmp_path):
    """P0 regression (Codex v0.5.2):
    1. Excluding user message MUST also exclude its paired assistant reply from review inputs.
    2. Retracted card old_content MUST NOT enter recent_lifecycle_notices.
    3. Regenerating (retry_turn) a cited assistant reply MUST invalidate stale holistic_state.
    """
    seen_review_payloads = []

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            seen_review_payloads.append(payload)
            asst_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "assistant"]
            user_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            claims = []
            if user_msgs:
                claims.append({
                    "section": "user_model",
                    "text": "近期聊了日常。",
                    "quotes": [{"message_id": user_msgs[-1]["id"], "quote": user_msgs[-1]["content"][:6]}],
                })
            if asst_msgs:
                claims.append({
                    "section": "self_model",
                    "text": "回应了对方的话题。",
                    "quotes": [{"message_id": asst_msgs[-1]["id"], "quote": asst_msgs[-1]["content"][:6]}],
                })
            content = json.dumps({"claims": claims}, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            text = json.loads(body["messages"][-1]["content"]).get("user_message", "")
            if "星砂影院" in text:
                content = json.dumps({
                    "memories": [{
                        "operation": "add", "kind": "episode", "key": "cinema_visit",
                        "content": "上次去星砂影院看了场午夜电影", "quote": "星砂影院",
                        "importance": 0.7, "topics": ["电影"],
                    }],
                    "open_loops": [],
                }, ensure_ascii=False)
            else:
                content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            user_q = body["messages"][-1]["content"]
            content = "星砂影院午夜场挺有气氛的。" if "星砂影院" in user_q else "这是另一段普通对话回复。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "隔离全链路", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        send(c, root, sid, "上次去星砂影院看了场午夜电影，印象特别深。")
        t2 = send(c, root, sid, "今天天气挺好的，散了会儿步。")
        c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()

        # 1. Exclude cinema user message -> paired assistant reply ("星砂影院午夜场...") MUST NOT reach next review!
        st = c.app.state.store
        cinema_msg = st.one("SELECT id FROM messages WHERE workspace_id=? AND content LIKE '%星砂影院%' AND role='user'", (wid,))
        c.delete(f"{root}/holistic/evidence/{cinema_msg['id']}").raise_for_status()
        seen_review_payloads.clear()
        c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()
        assert seen_review_payloads
        assert "星砂影院" not in json.dumps(seen_review_payloads[-1], ensure_ascii=False)

        # 2. Retracting a card MUST NOT leak its old_content in recent_lifecycle_notices!
        cards = c.get(f"{root}/memories").json()
        if cards:
            c.patch(f"{root}/memories/{cards[0]['id']}", json={"status": "retracted"}).raise_for_status()
            seen_review_payloads.clear()
            c.post(f"{root}/holistic/review", json={"force": True}).raise_for_status()
            assert "星砂影院" not in json.dumps(seen_review_payloads[-1]["recent_lifecycle_notices"], ensure_ascii=False)

        # 3. Retrying/regenerating a cited assistant reply MUST clear stale holistic_state & mark dirty!
        before_retry = c.get(f"{root}/holistic").json()
        assert before_retry["self_model"] != ""
        c.post(f"{root}/sessions/{sid}/turns/{t2['turn_id']}/retry").raise_for_status()
        # Wait if background rebuild ran, or check that old assistant message id is gone from evidence
        c.app.state.service.wait_holistic_review(wid, timeout=5.0)
        after_retry = c.get(f"{root}/holistic").json()
        assert all(ev["message_id"] != t2["message"]["id"] for ev in after_retry["evidence"])


def test_holistic_background_review_does_not_block_reply_and_companion_policy_fires(tmp_path):
    """P1 regression (Codex v0.5.2):
    1. Routine live review runs in background after reply returns (review_mode == 'background').
    2. Self-doubt query activates mention_policy == 'companion'.
    """
    seen_system_prompts = []

    def mock(req):
        body = json.loads(req.content)
        sys_msg = body["messages"][0]["content"]
        if "定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            u = next(m for m in payload["recent_dialogue_messages"] if m["role"] == "user")
            content = json.dumps({
                "claims": [{
                    "section": "user_model",
                    "text": "后台复盘写入的观察。",
                    "quotes": [{"message_id": u["id"], "quote": u["content"][:6]}],
                }]
            }, ensure_ascii=False)
        elif "回忆检索决策器" in sys_msg:
            content = json.dumps({"need_lookup": False, "queries": [], "reason": "mock"}, ensure_ascii=False)
        elif "response_format" in body:
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        else:
            seen_system_prompts.append(sys_msg)
            content = "自然的朋友回应。"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(mock))) as c:
        c.put("/api/settings", json={"provider": "api", "model": "mock-model"}).raise_for_status()
        ws = c.post("/api/workspaces", json={"name": "后台复盘测试", "strategy": "holistic"}).raise_for_status().json()
        wid = ws["id"]
        root = f"/api/workspaces/{wid}"
        sid = c.get(f"{root}/sessions").json()[0]["id"]
        # Send 5 turns -> 5th turn schedules background holistic review AFTER reply!
        last = None
        for i in range(5):
            last = send(c, root, sid, f"第 {i + 1} 轮测试记录一下日常进展，慢慢摸索节奏。")
        assert last["debug"]["holistic"]["review_mode"] == "background"
        c.app.state.service.wait_holistic_review(wid, timeout=5.0)
        hs = c.get(f"{root}/holistic").json()
        assert hs["version"] >= 1
        assert "后台复盘写入的观察" in hs["user_model"]

        # Self-doubt query activates companion mention policy!
        doubt = send(c, root, sid, "老是卡文写不出来，你说我是不是根本没写故事的天赋？")
        assert doubt["debug"]["holistic"]["mention_policy"] == "companion"
        assert "朋友式自然回应" in doubt["debug"]["memory_context"]
        assert "不要只给泛泛的通用安慰" in seen_system_prompts[-1]

