import json
import httpx
import pytest
from fastapi.testclient import TestClient
from yuyi.app import create_app
from yuyi.models import AgentStanceCandidate, Candidate, MemoryEdit
from yuyi.persona import build_v2_messages, detect_ai_isms
from yuyi.store import uid


def _setup_api(client: TestClient, **extra_settings):
    wid = client.post("/api/workspaces", json={"name": "legacy-lifecycle", "strategy": "lifecycle"}).raise_for_status().json()["id"]
    sid = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
    payload = {
        "provider": "api",
        "base_url": "https://model.example/v1",
        "model": "test-model",
        "api_key": "placeholder-not-a-real-key",
        "json_mode": True,
        **extra_settings,
    }
    res = client.put("/api/settings", json=payload)
    res.raise_for_status()
    return wid, sid, res.json()


def test_temperature_setting_passes_single_variable_only_to_dialogue_stages(tmp_path):
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories":[]}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "收到。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, sid, saved = _setup_api(client)
        assert saved["temperature"] == 0.7

        res = client.post(
            f"/api/workspaces/{wid}/sessions/{sid}/chat",
            json={"content": "你好啊", "request_id": uid()},
        ).raise_for_status().json()
        assert res["debug"]["temperature"] == 0.7

        extract_req = next(r for r in captured if "response_format" in r)
        reply_req = next(r for r in captured if "response_format" not in r)
        assert "temperature" not in extract_req
        assert reply_req["temperature"] == 0.7
        assert "top_p" not in reply_req

        # 置为 null 时遵循服务端默认：不传 temperature，也不改动 top_p
        captured.clear()
        _, _, saved_default = _setup_api(client, temperature=None)
        assert saved_default["temperature"] is None
        res2 = client.post(
            f"/api/workspaces/{wid}/sessions/{sid}/chat",
            json={"content": "今天天气怎么样", "request_id": uid()},
        ).raise_for_status().json()
        assert res2["debug"]["temperature"] is None
        reply_req2 = next(r for r in captured if "response_format" not in r)
        assert "temperature" not in reply_req2
        assert "top_p" not in reply_req2

        # 边界值校验
        for bad_temp in (-0.1, 2.5):
            bad = client.put(
                "/api/settings",
                json={
                    "provider": "api",
                    "base_url": "https://model.example/v1",
                    "model": "test-model",
                    "temperature": bad_temp,
                },
            )
            assert bad.status_code == 422


def test_reasoning_effort_setting_passes_through_complete_and_tools_and_validates(tmp_path):
    captured = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories":[]}'}}]})
        return httpx.Response(200, json={"choices": [{"message": {"content": "收到，明白。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        # 1) 默认 None：不发送 reasoning_effort，兼容非思考模型
        wid, sid, saved = _setup_api(client)
        assert saved["reasoning_effort"] is None
        res_default = client.post(
            f"/api/workspaces/{wid}/sessions/{sid}/chat",
            json={"content": "今天挺轻松的", "request_id": uid()},
        ).raise_for_status().json()
        assert res_default["debug"]["reasoning_effort"] is None
        assert all("reasoning_effort" not in req for req in captured)

        # 2) 设置 low / medium / high / none 时，complete 与 complete_message 均携带并写入 debug
        for level in ("low", "medium", "high", "none"):
            captured.clear()
            _, _, saved_lvl = _setup_api(client, reasoning_effort=level)
            assert saved_lvl["reasoning_effort"] == level
            assert client.post("/api/settings/test").status_code == 200
            assert captured[-1]["reasoning_effort"] == level

        # 3) holistic 主路径（complete_message + tools）也透传 reasoning_effort
        captured.clear()
        h_wid = client.post("/api/workspaces", json={"name": "holistic-effort", "strategy": "holistic"}).raise_for_status().json()["id"]
        h_sid = client.get(f"/api/workspaces/{h_wid}/sessions").json()[0]["id"]
        client.put(
            "/api/settings",
            json={
                "provider": "api",
                "base_url": "https://model.example/v1",
                "model": "test-model",
                "api_key": "placeholder-not-a-real-key",
                "reasoning_effort": "medium",
                "json_mode": True,
            },
        ).raise_for_status()
        res_h = client.post(
            f"/api/workspaces/{h_wid}/sessions/{h_sid}/chat",
            json={"content": "最近有点纠结要不要换个方向做研究", "request_id": uid()},
        ).raise_for_status().json()
        assert res_h["debug"]["reasoning_effort"] == "medium"
        assert captured and all(req.get("reasoning_effort") == "medium" for req in captured)

        # 4) 切回 None 后不再传参
        captured.clear()
        client.put(
            "/api/settings",
            json={
                "provider": "api",
                "base_url": "https://model.example/v1",
                "model": "test-model",
                "reasoning_effort": None,
                "json_mode": True,
            },
        ).raise_for_status()
        assert client.post("/api/settings/test").status_code == 200
        assert "reasoning_effort" not in captured[-1]

        # 5) 非法档位拒绝（422）
        bad = client.put(
            "/api/settings",
            json={
                "provider": "api",
                "base_url": "https://model.example/v1",
                "model": "test-model",
                "reasoning_effort": "ultra",
            },
        )
        assert bad.status_code == 422

    # 6) 持久化并重启恢复验证
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client2:
        saved_m = client2.put(
            "/api/settings",
            json={
                "provider": "api",
                "base_url": "https://model.example/v1",
                "model": "test-model",
                "reasoning_effort": "low",
            },
        ).raise_for_status().json()
        assert saved_m["reasoning_effort"] == "low"
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client3:
        assert client3.get("/api/settings").json()["reasoning_effort"] == "low"


def test_v2_prompt_avoids_negative_cliche_exemplars_while_detector_catches_them():
    messages = build_v2_messages("今天有点累", [], "这是参考背景")
    sys_prompt = messages[0]["content"]
    for forbidden_verbatim in ("很高兴为您", "(笑)", "总而言之", "还有什么可以帮您"):
        assert forbidden_verbatim not in sys_prompt
    assert "过往聊过的背景参考" in sys_prompt
    # 无记忆时不出现醒目的外部长期记忆提示词
    empty_prompt = build_v2_messages("今天有点累", [], "")[0]["content"]
    assert "外部长期记忆" not in empty_prompt
    assert "过往聊过的背景参考" not in empty_prompt

    hits = detect_ai_isms("很高兴为您解答！(笑) 总而言之，还有什么我可以帮您的吗？")
    assert len(hits) >= 4


def test_stranger_to_familiar_transitions_from_real_history_without_scripts(tmp_path):
    prompts = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "response_format" in body:
            text = json.loads(body["messages"][-1]["content"]).get("current_user_text", "")
            if "听我说" in text:
                mem = [{
                    "key": "communication:listen_first",
                    "content": "用户倾诉烦恼时希望先被倾听。",
                    "evidence_quote": text,
                    "kind": "habit",
                    "scope": "general",
                    "importance": 0.85,
                    "topics": ["交流"],
                }]
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"memories": mem}, ensure_ascii=False)}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories":[]}'}}]})
        prompts.append((body["messages"][0]["content"], body["messages"][-1]["content"]))
        return httpx.Response(200, json={"choices": [{"message": {"content": "行，收到。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, s1, _ = _setup_api(client)
        r1 = client.post(
            f"/api/workspaces/{wid}/sessions/{s1}/chat",
            json={"content": "你好，今天刚加上聊几句。", "request_id": uid()},
        ).raise_for_status().json()
        assert r1["debug"]["familiarity"]["stage"] == "stranger"
        assert "你们刚认识" in prompts[-1][0]

        # 写入一条跨对话默契并跨过 3 个模拟日 + 累积多轮
        client.post(
            f"/api/workspaces/{wid}/sessions/{s1}/chat",
            json={"content": "以后我倾诉烦恼时希望你先听我说。", "request_id": uid()},
        ).raise_for_status()
        for day_advance in (1, 1):
            client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": day_advance}).raise_for_status()
            client.post(
                f"/api/workspaces/{wid}/sessions/{s1}/chat",
                json={"content": f"第 {day_advance} 天顺便聊两句日常。", "request_id": uid()},
            ).raise_for_status()

        # 再多写几轮并补充一条印象，满足 distinct_active_days >= 3 且 (completed_turns >= 15 或 >= 2 项沉淀)
        for i in range(4):
            client.post(
                f"/api/workspaces/{wid}/sessions/{s1}/chat",
                json={"content": f"继续日常闲聊第 {i} 句。", "request_id": uid()},
            ).raise_for_status()
        with client.app.state.store.connect() as db:
            db.execute(
                """INSERT INTO memories(id,workspace_id,kind,memory_key,content,topics,emotion,scope,interaction_note,habit_mode,
                   consolidated,embedding_json,importance,confidence,event_time,base_strength,half_life_days,
                   strength_at,created_at,updated_at,supersedes)
                   VALUES(?,?, 'impression', 'imp:daily', '平时忙起来会吃得很凑合。', '["饮食"]', '', '饮食', '', '', 0, NULL, 0.8, 0.9, NULL, 0.8, 30.0, ?, ?, ?, NULL)""",
                (uid(), wid, client.app.state.store.now(wid), client.app.state.store.now(wid), client.app.state.store.now(wid)),
            )

        r_fam = client.post(
            f"/api/workspaces/{wid}/sessions/{s1}/chat",
            json={"content": "今晚又点了个外卖。", "request_id": uid()},
        ).raise_for_status().json()
        assert r_fam["debug"]["familiarity"]["distinct_active_days"] >= 3
        assert r_fam["debug"]["familiarity"]["stage"] == "familiar"
        assert "聊熟了" in prompts[-1][0]

        # strategy='none' 不注入熟悉度；v1_calm 不受影响
        ws_none = client.post("/api/workspaces", json={"name": "无记忆对照", "strategy": "none"}).json()
        s_none = client.get(f"/api/workspaces/{ws_none['id']}/sessions").json()[0]["id"]
        prompts.clear()
        r_none = client.post(
            f"/api/workspaces/{ws_none['id']}/sessions/{s_none}/chat",
            json={"content": "你好呀", "request_id": uid()},
        ).raise_for_status().json()
        assert r_none["debug"]["familiarity"] is None
        assert "当前相处现状" not in prompts[-1][0]

        _setup_api(client, persona_mode="v1_calm")
        prompts.clear()
        r_v1 = client.post(
            f"/api/workspaces/{wid}/sessions/{s1}/chat",
            json={"content": "随便聊聊", "request_id": uid()},
        ).raise_for_status().json()
        assert r_v1["debug"]["familiarity"] is None
        assert "当前相处现状" not in prompts[-1][0]


def test_agent_stance_extraction_revision_and_scarcity_cap(tmp_path):
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "response_format" in body and "余忆自身观点" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            reply_text = payload["assistant_reply"]
            existing = payload.get("existing_stances", [])
            if "火箭回收" in reply_text:
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
                    "stances": [{
                        "key": "topic:ma_musk",
                        "content": "对比马云和马斯克时，余忆目前更偏马斯克，觉得火箭回收是硬工夫。",
                        "evidence_quote": "硬要挑一个我偏马斯克，火箭回收实打实飞出来了。",
                        "topics": ["讨论"],
                        "importance": 0.65,
                        "operation": "add",
                    }]
                }, ensure_ascii=False)}}]})
            if "倒也是" in reply_text and existing:
                return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
                    "stances": [{
                        "key": "topic:ma_musk",
                        "content": "被用户从零售基建角度说服，余忆改观认为两边其实不在一个维度上较劲，各自厉害。",
                        "evidence_quote": "你这么说倒也是，我刚才确实没算上早期国内支付和物流底盘那套，那算我收回刚才那句。",
                        "topics": ["讨论"],
                        "change_note": "原先偏马斯克看重硬件工程；经用户提醒零售与支付基建后改观。",
                        "importance": 0.72,
                        "operation": "revise",
                        "target_id": existing[0]["id"],
                    }]
                }, ensure_ascii=False)}}]})
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"stances":[]}'}}]})
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories":[]}'}}]})

        user_msg = body["messages"][-1]["content"]
        if "马云和马斯克谁更强" in user_msg:
            content = "硬要挑一个我偏马斯克，火箭回收实打实飞出来了。"
        elif "但国内那套零售" in user_msg:
            content = "你这么说倒也是，我刚才确实没算上早期国内支付和物流底盘那套，那算我收回刚才那句。"
        else:
            content = f"看到参考了：{sys_msg[:20]}"
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, s1, _ = _setup_api(client)
        r1 = client.post(
            f"/api/workspaces/{wid}/sessions/{s1}/chat",
            json={"content": "马云和马斯克谁更强？", "request_id": uid()},
        ).raise_for_status().json()
        assert len(r1["debug"]["agent_stance_ids"]) == 1
        old_id = r1["debug"]["agent_stance_ids"][0]

        r2 = client.post(
            f"/api/workspaces/{wid}/sessions/{s1}/chat",
            json={"content": "但国内那套零售和支付基建其实当年也很难拆开重来。", "request_id": uid()},
        ).raise_for_status().json()
        assert len(r2["debug"]["agent_stance_ids"]) == 1
        new_id = r2["debug"]["agent_stance_ids"][0]
        assert new_id != old_id

        mems = client.get(f"/api/workspaces/{wid}/memories").json()
        old_card = next(m for m in mems if m["id"] == old_id)
        new_card = next(m for m in mems if m["id"] == new_id)
        assert old_card["status"] == "superseded"
        assert new_card["status"] == "active"
        assert new_card["supersedes"] == old_id
        assert "支付基建" in new_card["interaction_note"]

        # 来源校验：指向助手消息且引文不在原文中时被机械拒绝
        detail = client.get(f"/api/workspaces/{wid}/memories/{new_id}").json()
        assert detail["sources"][0]["source_role"] == "assistant"

        engine = client.app.state.service.memory
        user_msg_row = client.app.state.store.one("SELECT id FROM messages WHERE workspace_id=? AND role='user' LIMIT 1", (wid,))
        _, bad_rej = engine.ingest_agent_stances(
            wid, user_msg_row["id"], r2["message"]["id"],
            [AgentStanceCandidate(key="fake", content="瞎编看法", evidence_quote="回复里根本没有这句话")],
        )
        assert bad_rej
        # 原用户 ingest 接口仍禁止传 assistant message_id
        with pytest.raises(ValueError):
            engine.ingest(wid, r2["message"]["id"], [Candidate(key="bad", content="伪用户事实", evidence_quote="支付")])

        # 推进时间超过 2 小时并新开会话，验证跨会话召回出现余忆自身看法栏
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
        s2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "之后聊"}).json()["id"]
        r3 = client.post(
            f"/api/workspaces/{wid}/sessions/{s2}/chat",
            json={"content": "前几天聊的马云和马斯克，你现在怎么看？", "request_id": uid()},
        ).raise_for_status().json()
        assert "[余忆自己过往表达过的看法与变化" in r3["debug"]["memory_context"]
        assert "支付基建" in r3["debug"]["memory_context"]

        # 写入超过 12 条活跃 agent_stance 时自动软归档最弱条目（不物理删除）
        for i in range(14):
            u_id, a_id = uid(), uid()
            now_at = client.app.state.store.now(wid)
            quote = f"我觉得观点{i}值得单独记一下。"
            with client.app.state.store.connect() as db:
                db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u_id, wid, s2, "user", f"问观点{i}", now_at, uid()))
                db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a_id, wid, s2, "assistant", quote, now_at, uid()))
            engine.ingest_agent_stances(
                wid, u_id, a_id,
                [AgentStanceCandidate(key=f"stance:cap_{i}", content=quote, evidence_quote=quote)],
            )
        all_stances = [m for m in engine.list(wid) if m["kind"] == "agent_stance"]
        active_stances = [m for m in all_stances if m["status"] == "active"]
        archived_stances = [m for m in all_stances if m["status"] == "archived"]
        assert len(active_stances) == 12
        assert len(archived_stances) >= 2


def test_agent_stance_long_content_entity_recall_vs_filler_guard(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        ws = client.post("/api/workspaces", json={"name": "实体召回与虚词防误触", "strategy": "lifecycle"}).json()
        wid = ws["id"]
        s1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        engine = client.app.state.service.memory
        u_id, a_id = uid(), uid()
        now_at = client.app.state.store.now(wid)
        long_reply = "确实难复制。但在巨大市场把规模磨到极致之外，我还是更偏向马斯克那种从物理上开路的路子。"
        long_stance = "余忆认为阿里移动支付与物流体系确实难复制，但本质是在巨大市场把规模和体验磨到极致；相较之下更偏向马斯克那种从物理上没人干成过的事里开路，但不否认前者价值。"
        with client.app.state.store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u_id, wid, s1, "user", "阿里也很强吧？", now_at, uid()))
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a_id, wid, s1, "assistant", long_reply, now_at, uid()))
        ids, rej = engine.ingest_agent_stances(
            wid, u_id, a_id,
            [AgentStanceCandidate(
                key="stance:ali_vs_musk",
                content=long_stance,
                evidence_quote=long_reply,
                topics=["讨论"],
            )],
        )
        assert not rej and len(ids) == 1

        # 包含真实实体“马斯克”的长短对比问句必须成功召回（即便立场正文用的是“阿里”而非“马云”）
        _, hit_cards = engine.retrieve(wid, "昨天咱俩聊马云和马斯克来着，你后来怎么想的？")
        assert ids[0] in {m["id"] for m in hit_cards}

        # 仅重叠虚词（“觉得/什么/可以/昨天/其实”）的无实体闲聊不得误召回
        _, miss_cards = engine.retrieve(wid, "我昨天也觉得这个其实没什么可以聊的。")
        assert ids[0] not in {m["id"] for m in miss_cards}


def test_recall_ledger_cooldown_suppression_and_delivery_only_guarantee(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        ws = client.post("/api/workspaces", json={"name": "冷却测试", "strategy": "lifecycle"}).json()
        wid = ws["id"]
        s1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        s2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "新聊天"}).json()["id"]

        engine = client.app.state.service.memory
        u_id = uid()
        u_hab = uid()
        now_at = client.app.state.store.now(wid)
        with client.app.state.store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u_id, wid, s1, "user", "我特别喜欢在老街那家馆子吃白切鸡，肉质特别嫩。", now_at, uid()))
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u_hab, wid, s1, "user", "以后我倾诉烦恼时希望你先听我说，别急着给建议。", now_at, uid()))
        ep_ids, _ = engine.ingest(wid, u_id, [Candidate(
            key="chicken", content="用户喜欢在老街那家馆子吃白切鸡，觉得肉质很嫩。",
            evidence_quote="我特别喜欢在老街那家馆子吃白切鸡，肉质特别嫩。",
            kind="episode", topics=["饮食"], importance=0.85,
        )])
        ep_id = ep_ids[0]
        engine.ingest(wid, u_hab, [Candidate(
            key="listen_first", content="用户倾诉烦恼时希望先被倾听。",
            evidence_quote="以后我倾诉烦恼时希望你先听我说，别急着给建议。",
            kind="habit", topics=["情绪", "交流"], scope="倾诉烦恼", importance=0.85,
        )])

        # 若回复阶段 502 失败，绝不得登记冷却账本（Serein 实际交付原则）
        req_fail = uid()
        original_reply = client.app.state.service.provider.reply

        def fail_once(*args, **kwargs):
            from yuyi.provider import ProviderError
            raise ProviderError("上游暂时故障")

        client.app.state.service.provider.reply = fail_once
        assert client.post(
            f"/api/workspaces/{wid}/sessions/{s2}/chat",
            json={"content": "今晚晚饭想吃白切鸡了，好烦恼加班。", "request_id": req_fail},
        ).status_code == 502
        assert client.app.state.store.rows("SELECT * FROM recall_ledger WHERE workspace_id=?", (wid,)) == []

        client.app.state.service.provider.reply = original_reply
        turn1 = client.post(
            f"/api/workspaces/{wid}/sessions/{s2}/chat",
            json={"content": "今晚晚饭想吃白切鸡了，好烦恼加班。", "request_id": req_fail},
        ).raise_for_status().json()
        assert ep_id in {m["id"] for m in turn1["debug"]["selected_memories"]}
        assert any(m["kind"] == "habit" for m in turn1["debug"]["selected_memories"])

        # 同会话第 2 轮普通聊天：episode 被会话冷却拦下，habit 不被冷却
        turn2 = client.post(
            f"/api/workspaces/{wid}/sessions/{s2}/chat",
            json={"content": "老街那家白切鸡馆子今晚不知道开没开，有点烦。", "request_id": uid()},
        ).raise_for_status().json()
        assert ep_id not in {m["id"] for m in turn2["debug"]["selected_memories"]}
        assert any(m["kind"] == "habit" for m in turn2["debug"]["selected_memories"])
        assert turn2["debug"]["retrieval_report"]["suppressed_counts"]["session_cooldown"] >= 1
        assert any(s["id"] == ep_id and s["gate"] == "session_cooldown" for s in turn2["debug"]["retrieval_report"]["suppressed_samples"])

        # 用户显式追问“还记得...”可以穿透会话冷却
        turn3_recall = client.post(
            f"/api/workspaces/{wid}/sessions/{s2}/chat",
            json={"content": "你还记得我说喜欢哪家白切鸡吗？", "request_id": uid()},
        ).raise_for_status().json()
        assert ep_id in {m["id"] for m in turn3_recall["debug"]["selected_memories"]}

        # 新开会话后冷却立即解除；或者推进超过 2 小时（如 0.1 天 = 2.4h）冷却也自动解除
        s3 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "另一个会话"}).json()["id"]
        other_sess = client.post(
            f"/api/workspaces/{wid}/sessions/{s3}/chat",
            json={"content": "今晚晚饭又想点老街那家白切鸡了。", "request_id": uid()},
        ).raise_for_status().json()
        assert ep_id in {m["id"] for m in other_sess["debug"]["selected_memories"]}

        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 0.15}).raise_for_status()
        after_hours = client.post(
            f"/api/workspaces/{wid}/sessions/{s2}/chat",
            json={"content": "过了几个小时还是想吃那家白切鸡。", "request_id": uid()},
        ).raise_for_status().json()
        assert ep_id in {m["id"] for m in after_hours["debug"]["selected_memories"]}


def test_rejection_backflow_protection_and_workspace_cleanup(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        ws = client.post("/api/workspaces", json={"name": "防回流测试", "strategy": "lifecycle"}).json()
        wid = ws["id"]
        s1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        engine = client.app.state.service.memory

        # 1. 删卡防回流
        msg1 = uid()
        now_at = client.app.state.store.now(wid)
        with client.app.state.store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (msg1, wid, s1, "user", "我住在上海徐汇区很多年了。", now_at, uid()))
        ids1, _ = engine.ingest(wid, msg1, [Candidate(
            key="city", content="用户住在上海徐汇区很多年了。",
            evidence_quote="我住在上海徐汇区很多年了。", kind="fact", topics=["生活"],
        )])
        # 先模拟有过一次 recall_ledger 记录，确保删卡时外键清理顺畅
        engine.record_delivered_recalls(wid, s1, 1, [{"id": ids1[0], "kind": "fact"}], explicit_recall=False, at=now_at)
        assert client.delete(f"/api/workspaces/{wid}/memories/{ids1[0]}").status_code == 200

        msg2 = uid()
        with client.app.state.store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (msg2, wid, s1, "user", "我住在上海徐汇区好多年了。", now_at, uid()))
        changed2, rej2 = engine.ingest(wid, msg2, [Candidate(
            key="city", content="住在上海徐汇区好多年了。",
            evidence_quote="我住在上海徐汇区好多年了。", kind="fact", topics=["生活"],
        )])
        assert changed2 == []
        assert any("防回流" in w for w in rej2)
        assert any(c["action"] == "backflow_blocked" for c in client.get(f"/api/workspaces/{wid}/changes").json())

        # 2. 撤回后防回流 + 手动恢复后解除屏蔽
        msg3 = uid()
        with client.app.state.store.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (msg3, wid, s1, "user", "我平时特别喜欢喝手冲黑咖啡。", now_at, uid()))
        coffee_id = engine.ingest(wid, msg3, [Candidate(
            key="coffee", content="用户平时喜欢喝手冲黑咖啡。",
            evidence_quote="我平时特别喜欢喝手冲黑咖啡。", kind="fact", topics=["饮食"],
        )])[0][0]
        client.patch(f"/api/workspaces/{wid}/memories/{coffee_id}", json={"status": "retracted"}).raise_for_status()
        blocked_again, _ = engine.ingest(wid, msg3, [Candidate(
            key="coffee", content="平时特别喜欢喝手冲黑咖啡。",
            evidence_quote="我平时特别喜欢喝手冲黑咖啡。", kind="fact", topics=["饮食"],
        )])
        assert blocked_again == []

        # 用户自己改回 active 应清除对应的拒绝指纹
        engine.edit(wid, coffee_id, MemoryEdit(status="active"))
        assert client.app.state.store.rows("SELECT * FROM memory_rejections WHERE source_memory_id=?", (coffee_id,)) == []

        # 3. 保留一个活跃 recall_ledger 与 memory_rejections 记录，验证整空间删除外键清理
        engine.record_delivered_recalls(wid, s1, 2, [{"id": coffee_id, "kind": "fact"}], explicit_recall=False, at=now_at)
        assert client.delete(f"/api/workspaces/{wid}").json()["deleted"] is True
