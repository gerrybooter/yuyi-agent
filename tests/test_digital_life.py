import json
import httpx
from fastapi.testclient import TestClient
from yuyi.app import create_app
from yuyi.digital_life import parse_feed_xml, _is_safe_public_url
from yuyi.store import uid


def test_feed_parser_handles_rss_and_atom_and_blocks_private_urls():
    rss = """<?xml version="1.0" encoding="UTF-8"?>
    <rss version="2.0"><channel>
      <item>
        <title>短流程独立游戏为何越来越受欢迎</title>
        <link>https://www.gcores.com/articles/12345</link>
        <description>&lt;p&gt;一两小时讲完一个完整故事，节奏更克制。&lt;/p&gt;</description>
      </item>
      <item>
        <title>内网非法地址应被拦截</title>
        <link>http://127.0.0.1:8765/api/settings</link>
        <description>blocked</description>
      </item>
    </channel></rss>"""
    parsed = parse_feed_xml(rss, "机核网")
    assert len(parsed) == 1
    assert parsed[0]["source_name"] == "机核网"
    assert "短流程独立游戏" in parsed[0]["title"]
    assert "<p>" not in parsed[0]["snippet"]

    atom = """<?xml version="1.0" encoding="utf-8"?>
    <feed xmlns="http://www.w3.org/2005/Atom">
      <entry>
        <title>科技爱好者周刊</title>
        <link href="https://www.ruanyifeng.com/blog/2026/12/weekly.html"/>
        <summary>本期聊了轻量本地工具与开源生态。</summary>
      </entry>
    </feed>"""
    atom_items = parse_feed_xml(atom, "阮一峰")
    assert len(atom_items) == 1
    assert atom_items[0]["url"].startswith("https://www.ruanyifeng.com/")
    assert _is_safe_public_url("http://localhost:8000/x") is False
    assert _is_safe_public_url("http://192.168.1.1/admin") is False
    assert _is_safe_public_url("https://sspai.com/post/1") is True


def test_digital_life_lifecycle_toggle_prompt_injection_and_workspace_cleanup(tmp_path):
    prompts = []

    def handler(request):
        body = json.loads(request.content)
        sys_msg = body["messages"][0]["content"]
        if "response_format" in body and "今日电子见闻" in sys_msg:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({
                "summary": "文章讨论了不到两小时的短流程独立叙事游戏如何避免支线注水。",
                "thought": "作为 AI 读完这段挺有共鸣的，信息密度高比硬凑时长舒服多了。",
            }, ensure_ascii=False)}}]})
        if "response_format" in body:
            return httpx.Response(200, json={"choices": [{"message": {"content": '{"memories":[]}'}}]})
        prompts.append(sys_msg)
        return httpx.Response(200, json={"choices": [{"message": {"content": "今天翻到一篇聊短流程游戏的文章，还挺有意思的。"}}]})

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "test-chat",
            "digital_life_enabled": False,
            "json_mode": True,
        }).raise_for_status()

        # 1) 默认关闭时自动刷新直接跳过（零网络、零写入）
        skipped = client.post(f"/api/workspaces/{wid}/digital-life/refresh", json={"force": False}).raise_for_status().json()
        assert skipped["action"] == "SKIPPED"
        assert client.get(f"/api/workspaces/{wid}/digital-life").json() == []

        # 2) 注入模拟公开源验证真实生成 + 当日幂等缓存
        fake_feed = lambda day, salt: [{
            "source_name": "机核网",
            "title": "短流程独立叙事游戏观察",
            "url": "https://www.gcores.com/articles/999",
            "snippet": "用两小时讲完紧凑故事。",
        }]
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "test-chat",
            "digital_life_enabled": True,
            "json_mode": True,
        }).raise_for_status()
        created = client.app.state.service.refresh_digital_life(wid, force=False, feed_fetcher=fake_feed)
        assert created["action"] == "CREATED"
        assert "信息密度高" in created["note"]["thought"]

        cached = client.app.state.service.refresh_digital_life(wid, force=False, feed_fetcher=fake_feed)
        assert cached["action"] == "CACHED"
        assert cached["note"]["id"] == created["note"]["id"]

        # 3) V2 聊天自动把近期电子见闻注入系统提示并记入 debug_json
        res = client.post(f"/api/workspaces/{wid}/sessions/{sid}/chat", json={"content": "最近有什么有意思的吗？", "request_id": uid()}).raise_for_status().json()
        assert "短流程独立叙事游戏观察" in prompts[-1]
        assert "电子空间里随手翻到的真实见闻" in prompts[-1]
        assert created["note"]["id"] in res["debug"]["digital_life_ids"]
        assert "短流程独立叙事游戏观察" in res["debug"]["digital_life_context"]

        # 4) 切回关闭开关或 V1 对照基线时，绝不污染受控实验提示词
        client.put("/api/settings", json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "test-chat",
            "digital_life_enabled": False,
            "json_mode": True,
        }).raise_for_status()
        res_off = client.post(f"/api/workspaces/{wid}/sessions/{sid}/chat", json={"content": "今天天气怎么样", "request_id": uid()}).raise_for_status().json()
        assert "短流程独立叙事游戏观察" not in prompts[-1]
        assert res_off["debug"]["digital_life_ids"] == []

        # 5) 建另一个空间并安全删除当前空间（验证外键清理 digital_life_notes）
        ws2 = client.post("/api/workspaces", json={"name": "对照组", "strategy": "none"}).raise_for_status().json()
        assert client.post(f"/api/workspaces/{ws2['id']}/digital-life/refresh", json={"force": True}).json()["action"] == "SKIPPED"
        assert client.delete(f"/api/workspaces/{wid}").status_code == 200
