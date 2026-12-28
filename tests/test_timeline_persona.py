"""三层时间轴和日常对话风格的回归与边界测试。"""
import json
import httpx
from fastapi.testclient import TestClient
from yuyi.app import create_app
from yuyi.persona import build_v2_messages, detect_ai_isms
from yuyi.store import uid
from yuyi.timeline import format_mid_timeline, format_near_timeline, relative_time_label


def _setup_api(client: TestClient, **extra_settings):
    wid = client.post("/api/workspaces", json={"name": "legacy-timeline", "strategy": "lifecycle"}).raise_for_status().json()["id"]
    sid = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
    payload = {
        "provider": "api",
        "base_url": "https://model.example/v1",
        "model": "test-model",
        "api_key": "placeholder-not-a-real-key",
        "json_mode": True,
        **extra_settings,
    }
    client.put("/api/settings", json=payload).raise_for_status()
    return wid, sid


def test_v2_natural_prompt_and_triage_detector():
    now_iso = "2026-11-20T12:00:00+00:00"
    tail = [
        {"role": "user", "content": "教我怎么打棒球", "created_at": "2026-11-20T09:00:00+00:00"},
        {"role": "assistant", "content": "先抓好握棒和挥棒重心就行。", "created_at": "2026-11-20T09:00:10+00:00"},
    ]
    footprints = [
        {
            "day_key": "2026-11-18",
            "vibe": "杂题问答+日常吐槽",
            "summary": "连问了冷笑话和历史问题，中途吐槽办公室桌子太硬没睡好。",
            "last_message_at": "2026-11-18T12:00:00+00:00",
        }
    ]
    msgs = build_v2_messages(
        "感觉这几天好折磨...又要毕设又要托业又要实习",
        [{"role": "user", "content": "唐朝和宋朝有什么区别？"}, {"role": "assistant", "content": "唐更外放，宋更精细。"}],
        "[可参考的过往经历与事实]\n- 用户在准备毕设。",
        cross_session_tail=tail,
        familiarity_text="当前相处现状：你们刚认识（第 1 天，已完成 2 轮对话）。",
        timeline_footprints=footprints,
        now_iso=now_iso,
    )
    sys_prompt = msgs[0]["content"]
    assert "跟着对方这句的意思和节奏走" in sys_prompt
    assert "过去一次的事不代表惯例或现在的情况" in sys_prompt
    assert "电子空间" not in sys_prompt and "兴致高低" not in sys_prompt
    assert "过往聊过的背景参考" in sys_prompt
    assert "前几天的聊天画风脚印" in sys_prompt
    assert "过去 24 小时其他窗口的聊天流水" in sys_prompt
    # 远 -> 中 -> 近 严格顺序排布
    assert sys_prompt.index("过往聊过的背景参考") < sys_prompt.index("前几天的聊天画风脚印") < sys_prompt.index("过去 24 小时其他窗口的聊天流水")
    assert "[3小时前] 用户：教我怎么打棒球" in sys_prompt
    assert "[2天前 · 11-18 · 杂题问答+日常吐槽]" in sys_prompt
    # 系统提示仍不泄露反面套话原文
    for forbidden in ("很高兴为您", "(笑)", "总而言之", "还有什么可以帮您", "你这几天最急的是哪件"):
        assert forbidden not in sys_prompt

    # 后置护栏命中典型客服分诊反问，但不误伤正常好奇提问或技术排错
    hits = detect_ai_isms("三件事挤一块儿确实够呛。你这几天最急的是哪件？")
    assert "客服式分诊/梳理反问" in hits
    assert detect_ai_isms("画风转得也太快了，刚不还在聊唐宋吗？等等，你考托业是打算毕业往外跑吗？") == []


def test_timeline_formatting_relative_labels_and_budget_prioritizes_latest():
    now_iso = "2026-11-20T12:00:00+00:00"
    assert relative_time_label("2026-11-20T11:58:00+00:00", now_iso) == "刚才"
    assert relative_time_label("2026-11-20T11:30:00+00:00", now_iso) == "30分钟前"
    assert relative_time_label("2026-11-20T09:00:00+00:00", now_iso) == "3小时前"
    assert relative_time_label("2026-11-18T12:00:00+00:00", now_iso) == "2天前"

    many_msgs = [
        {"role": "user", "content": f"第{i}条较长的跨会话闲聊内容测试预算截断行为" * 4, "created_at": "2026-11-20T11:00:00+00:00"}
        for i in range(25)
    ]
    near_text = format_near_timeline(many_msgs, now_iso=now_iso, budget=600)
    assert len(near_text.encode("utf-8")) <= 600
    assert "第24条" in near_text
    assert "第0条" not in near_text

    many_fps = [
        {"day_key": f"2026-11-{d:02d}", "vibe": "杂题问答", "summary": f"第{d}天的聊天画风概要内容测试。" * 3, "last_message_at": f"2026-11-{d:02d}T12:00:00+00:00"}
        for d in range(10, 19)
    ]
    mid_text = format_mid_timeline(many_fps, now_iso=now_iso, budget=360)
    assert len(mid_text.encode("utf-8")) <= 360
    assert "11-18" in mid_text
    assert "11-10" not in mid_text


def test_near_timeline_persists_past_three_turns_and_graduates_to_mid_footprints_with_caching(tmp_path):
    footprint_calls = []
    reply_prompts = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "response_format" in body and "中期时间轴压缩模块" in sys_msg:
            footprint_calls.append(json.loads(body["messages"][-1]["content"]))
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
                "vibe": "杂题百科+午睡吐槽",
                "summary": "先后问了打棒球和讲故事，还吐槽了办公室桌子太硬没睡好。",
            }, ensure_ascii=False)}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}})
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories":[]}'}}]})
        reply_prompts.append(sys_msg)
        return httpx.Response(200, json={"choices": [{"message": {"content": "行，我记着这画风了。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid, s1 = _setup_api(client)
        # 1. 第 1 天在不同窗口留下杂题与日常闲聊
        client.post(f"/api/workspaces/{wid}/sessions/{s1}/chat", json={"content": "教我怎么打棒球", "request_id": uid()}).raise_for_status()
        s2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "窗口二"}).json()["id"]
        client.post(f"/api/workspaces/{wid}/sessions/{s2}/chat", json={"content": "今天午觉没睡好，办公室桌子太硬了。", "request_id": uid()}).raise_for_status()

        # 2. 在新窗口 s3 聊满 4 轮（> 原先 3 轮截断线），第 4 轮依然能看到 24h 内跨窗流水
        s3 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "窗口三"}).json()["id"]
        for i in range(4):
            r = client.post(f"/api/workspaces/{wid}/sessions/{s3}/chat", json={"content": f"唐朝和宋朝第{i}问", "request_id": uid()}).raise_for_status().json()
        assert len(r["debug"]["cross_session_tail_ids"]) == 4
        assert r["debug"]["timeline_summary"]["near_messages"] == 4
        assert r["debug"]["timeline_summary"]["mid_days"] == 0
        assert "教我怎么打棒球" in reply_prompts[-1]
        assert "办公室桌子太硬" in reply_prompts[-1]
        assert footprint_calls == []

        # 3. 推进 +2 天（超过 24h，在 14 天内）：近窗清空，自然平滑升级为中期每日脚印（且仅调用 1 次压缩 API 并缓存）
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 2}).raise_for_status()
        s4 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "两天后"}).json()["id"]
        r_mid1 = client.post(f"/api/workspaces/{wid}/sessions/{s4}/chat", json={"content": "感觉这几天好折磨，又要毕设又要实习。", "request_id": uid()}).raise_for_status().json()
        assert r_mid1["debug"]["cross_session_tail_ids"] == []
        assert r_mid1["debug"]["timeline_summary"]["mid_days"] == 1
        assert len(footprint_calls) == 1
        assert "杂题百科+午睡吐槽" in reply_prompts[-1]
        assert any(c["stage"] == "timeline_footprint" for c in r_mid1["debug"]["calls"])

        # 同天再发一句：直接命中 SQLite 缓存，不重复调压缩 API
        r_mid2 = client.post(f"/api/workspaces/{wid}/sessions/{s4}/chat", json={"content": "真的累死了。", "request_id": uid()}).raise_for_status().json()
        assert len(footprint_calls) == 1
        assert r_mid2["debug"]["timeline_summary"]["mid_days"] == 1

        # 读只读时间轴接口
        tl_api = client.get(f"/api/workspaces/{wid}/timeline").raise_for_status().json()
        assert len(tl_api["footprints"]) == 1
        assert tl_api["footprints"][0]["vibe"] == "杂题百科+午睡吐槽"

        # 4. 再推进 +15 天（累计 17 天 > 14 天）：中期脚印自动淡出，不再挤占上下文
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 15}).raise_for_status()
        s5 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "两周后"}).json()["id"]
        r_far = client.post(f"/api/workspaces/{wid}/sessions/{s5}/chat", json={"content": "好久不见！", "request_id": uid()}).raise_for_status().json()
        assert r_far["debug"]["timeline_summary"]["mid_days"] == 0
        assert "杂题百科+午睡吐槽" not in reply_prompts[-1]


def test_mid_term_footprints_respect_deletion_cutoff_and_workspace_isolation(tmp_path):
    with TestClient(create_app(tmp_path)) as client:
        ws = client.post("/api/workspaces", json={"name": "脚印截断测试", "strategy": "lifecycle"}).json()
        wid = ws["id"]
        s1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        client.post(f"/api/workspaces/{wid}/sessions/{s1}/chat", json={"content": "今天午饭吃了一碗牛肉面，下午继续写毕设。", "request_id": uid()}).raise_for_status()

        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 2}).raise_for_status()
        s2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "两天后"}).json()["id"]
        r_before = client.post(f"/api/workspaces/{wid}/sessions/{s2}/chat", json={"content": "今天好累。", "request_id": uid()}).raise_for_status().json()
        assert r_before["debug"]["timeline_summary"]["mid_days"] == 1

        # 删除任意记忆触发 cutoff_created_at 后，截断前的旧日期脚印立即屏蔽，不再泄露
        mems = client.get(f"/api/workspaces/{wid}/memories").json()
        assert mems
        client.delete(f"/api/workspaces/{wid}/memories/{mems[0]['id']}").raise_for_status()
        r_after = client.post(f"/api/workspaces/{wid}/sessions/{s2}/chat", json={"content": "再随便聊聊。", "request_id": uid()}).raise_for_status().json()
        assert r_after["debug"]["timeline_summary"]["mid_days"] == 0
        assert client.get(f"/api/workspaces/{wid}/timeline").json()["footprints"] == []

        # 删除包含 timeline_footprints 的空间外键清理正常
        assert client.delete(f"/api/workspaces/{wid}").json()["deleted"] is True

        # strategy="none" 严格隔离：无近窗跨会话、无中期脚印
        ws_none = client.post("/api/workspaces", json={"name": "无记忆", "strategy": "none"}).json()
        sn1 = client.get(f"/api/workspaces/{ws_none['id']}/sessions").json()[0]["id"]
        client.post(f"/api/workspaces/{ws_none['id']}/sessions/{sn1}/chat", json={"content": "你好", "request_id": uid()}).raise_for_status()
        client.post(f"/api/workspaces/{ws_none['id']}/maintenance", json={"advance_days": 2}).raise_for_status()
        sn2 = client.post(f"/api/workspaces/{ws_none['id']}/sessions", json={"title": "新窗口"}).json()["id"]
        r_none = client.post(f"/api/workspaces/{ws_none['id']}/sessions/{sn2}/chat", json={"content": "记得前几天吗？", "request_id": uid()}).raise_for_status().json()
        assert r_none["debug"]["timeline_summary"] == {"near_messages": 0, "mid_days": 0, "long_memories": 0}
