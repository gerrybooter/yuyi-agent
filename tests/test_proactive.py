import json
import httpx
import pytest
from fastapi.testclient import TestClient
from yuyi.app import create_app
from yuyi.store import uid


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(tmp_path)) as test_client:
        yield test_client


def create_space(client, strategy="lifecycle"):
    ws = client.post("/api/workspaces", json={"name": "主动缓冲测试", "strategy": strategy}).json()
    wid = ws["id"]
    sid = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
    return wid, sid


def send(client, wid, sid, text, request_id=None):
    return client.post(
        f"/api/workspaces/{wid}/sessions/{sid}/chat",
        json={"content": text, "request_id": request_id or uid()},
    )


def test_open_loop_waits_speaks_on_maturity_and_guards_unanswered_repeats(client):
    wid, s1 = create_space(client)
    res = send(client, wid, s1, "明天下午我要交开题报告，现在还有两页没写完。").json()
    assert res["debug"]["buffered_open_loop_ids"]

    items = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
    assert len(items) == 1
    assert items[0]["loop_key"] == "open_loop:proposal"
    assert items[0]["window_state"] == "waiting"

    # 未到成熟时间窗时，自动门控必须保持 NO_REPLY 沉默
    early = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": s1}).json()
    assert early["action"] == "NO_REPLY"
    assert early["message"] is None

    # 推进 1 个模拟日，开题报告进入成熟时间窗
    client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
    after_wait = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
    assert after_wait[0]["window_state"] == "due"

    s2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第二天"}).json()["id"]
    spoke = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": s2}).json()
    assert spoke["action"] == "SPEAK"
    assert "开题报告" in spoke["message"]["content"]
    assert spoke["message"]["request_id"].startswith("proactive:")

    msgs = client.get(f"/api/workspaces/{wid}/sessions/{s2}/messages").json()
    assert len(msgs) == 1 and msgs[0]["id"] == spoke["message"]["id"]

    # 用户未回应前，即使推进时间也不能连环打扰
    client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
    no_repeat = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": s2}).json()
    assert no_repeat["action"] == "NO_REPLY"
    assert "尚未收到用户回应" in no_repeat["reason"]


def test_open_loop_auto_resolves_on_closure_and_expires_after_window(client):
    wid_a, s1_a = create_space(client)
    send(client, wid_a, s1_a, "明天下午我要交开题报告，今晚还得赶进度。").raise_for_status()
    assert client.get(f"/api/workspaces/{wid_a}/mind-buffer").json()[0]["window_state"] == "waiting"

    res_close = send(client, wid_a, s1_a, "松了口气，开题报告今天终于交完了！").json()
    assert res_close["debug"]["resolved_open_loop_ids"]
    buffer_a = client.get(f"/api/workspaces/{wid_a}/mind-buffer").json()
    assert buffer_a[0]["status"] == "resolved"

    client.post(f"/api/workspaces/{wid_a}/maintenance", json={"advance_days": 1}).raise_for_status()
    after_resolve = client.post(f"/api/workspaces/{wid_a}/proactive/check", json={"session_id": s1_a}).json()
    assert after_resolve["action"] == "NO_REPLY"

    # 未闭环事项超过过期时间窗后自然失效，不再触发主动打扰
    wid_b, s1_b = create_space(client)
    send(client, wid_b, s1_b, "明天要去参加那家公司面试，好紧张。").raise_for_status()
    client.post(f"/api/workspaces/{wid_b}/maintenance", json={"advance_days": 6}).raise_for_status()
    expired_items = client.get(f"/api/workspaces/{wid_b}/mind-buffer").json()
    assert expired_items[0]["status"] == "expired"
    assert client.post(f"/api/workspaces/{wid_b}/proactive/check", json={"session_id": s1_b}).json()["action"] == "NO_REPLY"


def test_boundary_cooldown_none_isolation_cutoff_and_workspace_delete(client):
    # 1. strategy='none' 完全不建缓冲，也不触发主动发言
    wid_none, s_none = create_space(client, strategy="none")
    res_none = send(client, wid_none, s_none, "明天下午我要交开题报告。").json()
    assert res_none["debug"]["buffered_open_loop_ids"] == []
    assert client.get(f"/api/workspaces/{wid_none}/mind-buffer").json() == []
    client.post(f"/api/workspaces/{wid_none}/maintenance", json={"advance_days": 2}).raise_for_status()
    assert client.post(f"/api/workspaces/{wid_none}/proactive/check", json={"session_id": s_none}).json()["action"] == "NO_REPLY"

    # 2. 用户说“别烦我/打住”后触发 48 小时冷却，即便有已成熟事项也保持 NO_REPLY
    wid, s1 = create_space(client)
    send(client, wid, s1, "明天要去面试了，心里直打鼓。").raise_for_status()
    client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
    send(client, wid, s1, "今天先别问我面试的事了，有点心累别烦我。").raise_for_status()
    blocked = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": s1}).json()
    assert blocked["action"] == "NO_REPLY"

    # 3. 删卡截断会同步抑制旧缓冲，且删除整空间能外键安全清理 mind_buffer
    wid_del, s_del = create_space(client)
    send(client, wid_del, s_del, "我终于拿到内诺很重要；而且明天要去交方案。").raise_for_status()
    assert client.get(f"/api/workspaces/{wid_del}/mind-buffer").json()[0]["status"] == "pending"
    mems = client.get(f"/api/workspaces/{wid_del}/memories").json()
    client.delete(f"/api/workspaces/{wid_del}/memories/{mems[0]['id']}").raise_for_status()
    assert client.get(f"/api/workspaces/{wid_del}/mind-buffer").json()[0]["status"] == "suppressed"

    deleted = client.delete(f"/api/workspaces/{wid_del}")
    assert deleted.status_code == 200 and deleted.json()["deleted"] is True


def test_api_proactive_gate_no_reply_throttle_and_speak_rewrite(tmp_path):
    gate_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "口语去 AI 腔改写器" in sys_msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": "开题报告今天顺不顺，赶完没？"}}]})
        if "思维缓冲区（Mind Buffer）主动发言门控" in sys_msg:
            gate_calls.append(json.loads(body["messages"][-1]["content"]))
            if len(gate_calls) == 1:
                decision = {"action": "NO_REPLY", "message": "", "reason": "对方刚聊完不久，先留白不打扰"}
            else:
                decision = {
                    "action": "SPEAK",
                    "message": "很高兴为您跟进，开题报告交上去没？加油！你一定可以！(笑)",
                    "reason": "已过约定时窗且适合轻问一句",
                }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(decision, ensure_ascii=False)}}]})
        if "response_format" in body:
            extraction = {
                "memories": [],
                "open_loops": [
                    {
                        "key": "open_loop:proposal",
                        "summary": "明天交开题报告",
                        "evidence_quote": "明天下午要交开题报告",
                        "topic": "学习",
                        "salience": 0.78,
                        "follow_up_after_hours": 16,
                        "expires_after_hours": 96,
                        "operation": "open",
                    }
                ],
            }
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(extraction, ensure_ascii=False)}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "行，先把最后两页收个尾。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "test-model",
            "api_key": "test-key",
            "persona_mode": "v2_banter",
            "proactive_enabled": True,
            "json_mode": True,
        }).raise_for_status()
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        send(client, wid, sid, "明天下午要交开题报告，好赶。").raise_for_status()

        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
        first_gate = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": sid}).json()
        assert first_gate["action"] == "NO_REPLY"
        assert len(gate_calls) == 1

        # 6 小时内再次自动检查必须节流，不重复烧 LLM 门控调用
        throttled = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": sid, "manual": False}).json()
        assert throttled["action"] == "NO_REPLY"
        assert len(gate_calls) == 1

        # 手动触发门控放行 SPEAK，且命中客服套话与舞台括号时自动触发去 AI 腔改写
        manual_speak = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": sid, "manual": True}).json()
        assert manual_speak["action"] == "SPEAK"
        assert len(gate_calls) == 2
        assert "很高兴为您" not in manual_speak["message"]["content"]
        assert "开题报告今天顺不顺" in manual_speak["message"]["content"]


def test_open_loop_dedup_dismiss_and_proactive_toggle(client):
    wid, s1 = create_space(client)
    send(client, wid, s1, "明天要交开题报告，还差摘要。").raise_for_status()
    send(client, wid, s1, "明天上午就得交开题报告了，得抓紧改。").raise_for_status()
    items = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
    assert len(items) == 1

    # 关闭 proactive_enabled 开关后自动/手动门控均保持沉默
    client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
    saved = client.put("/api/settings", json={"provider": "demo", "proactive_enabled": False}).json()
    assert saved["proactive_enabled"] is False
    disabled_res = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": s1}).json()
    assert disabled_res["action"] == "NO_REPLY"

    # 重新开启，但手动点击“暂不提起”抑制该事项
    client.put("/api/settings", json={"provider": "demo", "proactive_enabled": True}).raise_for_status()
    dismissed = client.post(f"/api/workspaces/{wid}/mind-buffer/{items[0]['id']}/dismiss").json()
    assert dismissed["status"] == "suppressed"
    after_dismiss = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": s1}).json()
    assert after_dismiss["action"] == "NO_REPLY"
