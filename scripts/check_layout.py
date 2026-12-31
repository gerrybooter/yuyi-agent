"""无头 Chrome 检查聊天、记忆演示和响应式布局。默认使用隔离的规则演示库。"""
import argparse
import json
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
OUT = ROOT / "artifacts" / "ui"
SCREENS = [(1920, 836), (1280, 557), (900, 600), (390, 844), (320, 568)]
MEASURE = """() => ({
 width:innerWidth,height:innerHeight,
 rootHeight:document.documentElement.scrollHeight,
 rootWidth:document.documentElement.scrollWidth,
 composerBottom:document.querySelector('.composer-wrap').getBoundingClientRect().bottom,
 settingsBottom:document.querySelector('.sidebar-bottom').getBoundingClientRect().bottom,
 messagesHeight:document.querySelector('.messages').clientHeight,
 messagesScroll:document.querySelector('.messages').scrollHeight,
 messagesOverflow:document.querySelector('.messages').scrollWidth-document.querySelector('.messages').clientWidth,
 scrollbar:getComputedStyle(document.querySelector('.messages')).scrollbarWidth
})"""


def isolated_app(page, temp):
    os.environ.update(YUYI_DATA_DIR=temp, YUYI_PROVIDER="demo", YUYI_EMBEDDING_MODEL="")
    from fastapi.testclient import TestClient
    from yuyi.app import create_app
    client = TestClient(create_app(temp))

    def serve(route):
        req = route.request
        if not req.url.startswith("http://127.0.0.1/"):
            return route.abort()
        response = client.request(req.method, req.url.split("127.0.0.1", 1)[1],
                                  content=req.post_data_buffer, headers={"content-type": "application/json"})
        headers = {k: v for k, v in response.headers.items() if k in ("content-type", "content-security-policy")}
        route.fulfill(status=response.status_code, headers=headers, body=response.content)

    page.route("**/*", serve)
    return client


def check_interactions(page):
    click = page.click
    page.set_viewport_size({"width": 1280, "height": 800})
    page.goto("http://127.0.0.1/", wait_until="networkidle")
    page.wait_for_selector("#messageInput:not([disabled])")
    assert page.locator(".intro-emblem img").evaluate("img => img.naturalWidth > 0")
    click("#footAction")
    page.wait_for_selector("#settingsDialog[open]")
    click('[data-close="settingsDialog"]')
    click("#appearanceButton")
    click('button[data-skin="mono"]')
    click('button[data-lang="en"]')
    assert page.locator(".intro-emblem").is_hidden()
    page.reload(wait_until="networkidle")
    assert page.locator("html").get_attribute("data-skin") == "mono"
    assert page.locator("html").get_attribute("lang") == "en"
    click("#appearanceButton")
    click('button[data-skin="blue"]')
    click('button[data-lang="ja"]')
    assert page.locator("html").get_attribute("lang") == "ja"
    click('button[data-lang="zh"]')
    click("#appearanceButton")
    click("#themeToggleButton")
    assert page.locator("html").get_attribute("data-theme") == "dark"
    click(".starter-grid button:first-child")
    assert "白切鸡" not in page.input_value("#messageInput")
    click("#emojiToggle")
    click("#emojiMenu button:first-child")
    assert "😂" in page.input_value("#messageInput")
    # v0.6.0: explicit turn-level control pills work in user mode & auto-reset on send
    click("#btnNoPastMention")
    assert page.locator("#btnNoPastMention").get_attribute("aria-pressed") == "true"
    page.fill("#messageInput", "今天坐了最后一班地铁。")
    page.press("#messageInput", "Enter")
    page.wait_for_selector(".message.assistant:not(.pending)")
    assert not page.input_value("#messageInput")
    assert page.locator("#btnNoPastMention").get_attribute("aria-pressed") == "false"
    assert page.locator(".starter-grid").is_hidden()
    # v0.6.0: single user entry — clicking #openProfile stays in user mode (never secretly flips to dev!)
    click("#appearanceButton")
    click("#openProfile")
    assert page.locator("body").get_attribute("data-mode") == "user"
    assert page.locator("#memoriesView").is_visible()
    assert page.locator("#userBackToChat").is_visible()
    assert page.locator("#profileDemo").is_hidden()
    click("#userBackToChat")
    assert page.locator("#chatView").is_visible()
    click("#btnCurrentOnly")
    assert page.locator("#btnCurrentOnly").get_attribute("aria-pressed") == "true"
    click("#userNewSession")
    page.wait_for_selector("#emptyChat")
    assert page.locator("#btnCurrentOnly").get_attribute("aria-pressed") == "false"
    click("#searchSessions")
    page.fill("#sessionFilter", "地铁")
    assert page.locator(".session-row").count() == 1
    page.press("#sessionFilter", "Escape")
    assert page.locator(".session-row").count() == 2
    click("#closeSidebar")
    assert page.locator("#sidebar").is_hidden()
    click("#sidebarToggle")
    click("#openSettings")
    page.wait_for_selector("#settingsDialog[open]")
    click('[data-close="settingsDialog"]')
    click("#appearanceButton")
    click("#modeToggleButton")
    click("#demoButton")
    page.wait_for_function("() => document.querySelector('#messageInput').value.includes('面试')")
    click("#sendButton")
    click(".memory-trace-chip")
    page.wait_for_function("() => document.querySelector('#contextText').textContent.includes('倾听')")
    assert page.locator("#lessonAction").get_attribute("data-step") == "clock"
    with page.expect_response("**/maintenance") as response:
        click("#lessonAction")
    assert response.value.ok
    page.wait_for_selector('#lessonAction[data-step="ask"]:not([disabled])')
    click("#lessonAction")
    page.wait_for_selector("#messageInput:not([disabled])")
    page.wait_for_function("() => document.querySelector('#messageInput').value.includes('考试')")
    click("#sendButton")
    click(".memory-trace-chip")
    page.wait_for_function("() => document.querySelector('#contextText').textContent.includes('归档回溯')")
    assert "原话" in page.locator("#memoryExplanation").inner_text()
    page.wait_for_selector("#toast", state="hidden")
    page.screenshot(path=str(OUT / "research.png"))
    click('#lessonAction[data-step="proof"]')
    assert page.input_value("#memoryFilter") == "archived"
    page.locator(".memory-card").first.click()
    page.wait_for_selector("#memoryDialog[open]")
    click('[data-close="memoryDialog"]')
    click('[data-view="chat"]')
    click("#appearanceButton")
    click("#modeToggleButton")
    assert page.locator("body").get_attribute("data-mode") == "user"
    click("#footAction")
    page.wait_for_selector("#userNewSession:not([disabled])")
    assert "连接模型" in page.locator("#footAction").inner_text()
    # Explicitly enter developer mode via single #modeToggleButton: default workspace is holistic -> test #holisticDemo first
    click("#appearanceButton")
    click("#modeToggleButton")
    assert page.locator("body").get_attribute("data-mode") == "dev"
    click('[data-view="memories"]')
    click("#holisticDemoAlt")
    page.wait_for_function("() => document.querySelector('#messageInput').value.includes('老方案')")
    click("#sendButton")
    click(".memory-trace-chip")
    page.wait_for_function("() => document.querySelector('#profileReason').textContent.includes('只读补查')")
    click('#lessonAction[data-step="holistic"]')
    page.wait_for_function("() => document.querySelectorAll('.holistic-card').length === 4")
    colors = page.locator(".holistic-card").evaluate_all(
        "els => els.map(el => getComputedStyle(el).backgroundColor)"
    )
    assert len(set(colors)) == 1, colors
    assert page.locator(".claim-scope").first.is_visible()
    assert page.evaluate("halfLifeLabel(4 / 24, 0)") == "4小时"
    page.wait_for_selector(".claim-evidence-details summary")
    page.locator(".claim-evidence-details summary").first.click()
    page.wait_for_selector(".claim-quote-row")
    page.screenshot(path=str(OUT / "holistic.png"))
    # Also verify legacy lifecycle cross-topic profile demo in developer mode (create/switch via #demoButton -> lifecycle)
    click("#demoButton")
    page.wait_for_function("() => document.querySelector('#messageInput').value.includes('面试')")
    click('[data-view="memories"]')
    click("#profileDemo")
    page.wait_for_function("() => document.querySelector('#messageInput').value.includes('悬疑片')")
    click("#sendButton")
    click(".memory-trace-chip")
    page.wait_for_function("() => document.querySelector('#contextText').textContent.includes('内部逻辑')")
    click('#lessonAction[data-step="profile"]')
    page.wait_for_function("() => document.querySelector('#profileSummary').textContent.includes('观察到 3 次')")
    click("#profileCount")
    assert page.locator("#profileEvidence .profile-proof").count() == 3
    page.screenshot(path=str(OUT / "profile.png"))
    click("#profileEnabled")
    page.wait_for_function("() => document.querySelector('#profileInfo').textContent.includes('暂停')")
    click("#profileEnabled")
    page.wait_for_selector("#profileEvidence .profile-proof")
    page.once("dialog", lambda dialog: dialog.accept())
    page.locator("#profileEvidence .profile-proof button").first.click()
    page.wait_for_function("() => document.querySelectorAll('#profileEvidence .profile-proof').length === 2")
    assert "观察到 3 次" not in page.inner_text("#profileSummary")
    click("#bannerSettings")
    page.wait_for_selector("#userNewSession:not([disabled])")
    # Switch back to user mode before mobile checks
    if page.locator("body").get_attribute("data-mode") == "dev":
        click("#appearanceButton")
        click("#modeToggleButton")
    page.set_viewport_size({"width": 390, "height": 844})
    page.wait_for_selector("#sidebarToggle")
    click("#sidebarToggle")
    click("#userNewSession")
    page.wait_for_selector("#emptyChat")
    assert page.locator("#sidebar").is_hidden()
    click("#appearanceButton")
    click('button[data-lang="ja"]')
    click("#appearanceButton")
    page.screenshot(path=str(OUT / "mobile.png"))
    assert page.evaluate("document.documentElement.scrollWidth <= innerWidth")
    click("#sidebarToggle")
    page.keyboard.press("Escape")
    assert page.locator("#sidebar").is_hidden()


def check_workspace_selection(browser):
    """v0.6.2 Spec §1 验收：临时库先建 lifecycle 后建 holistic，验证旧空间提示、切换、刷新、无效链接、删除后回退。"""
    with TemporaryDirectory() as temp_ws:
        page = browser.new_page()
        page.set_default_timeout(7500)
        ws_errors = []
        page.on("pageerror", lambda ex: ws_errors.append(str(ex)))
        page.on("response", lambda r: ws_errors.append(r.url) if r.status >= 400 else None)
        client = isolated_app(page, temp_ws)
        try:
            # 替换默认首空间为先 lifecycle 后 holistic
            init_ws = client.get("/api/workspaces").json()[0]
            ws_lc = client.post("/api/workspaces", json={"name": "旧版私人空间", "strategy": "lifecycle"}).json()
            client.delete(f"/api/workspaces/{init_ws['id']}").raise_for_status()
            ws_h = client.post("/api/workspaces", json={"name": "整体认识空间", "strategy": "holistic"}).json()
            assert [w["strategy"] for w in client.get("/api/workspaces").json()] == ["lifecycle", "holistic"]

            page.set_viewport_size({"width": 1280, "height": 800})
            page.goto("http://127.0.0.1/", wait_until="networkidle")
            page.wait_for_selector("#legacySpaceBanner:not([hidden])")
            # 1) 点击一键切换到唯一的非演示 holistic 空间
            page.click("#legacyBannerSwitch")
            page.wait_for_function("() => document.querySelector('#legacySpaceBanner').hidden === true")
            assert page.locator("#appearanceSpaceValue").text_content().startswith("整体认识空间")

            # 2) 刷新页面应记住用户主动选择的 holistic 空间，且旧空间提示不再重复弹出
            page.reload(wait_until="networkidle")
            page.wait_for_selector("#messageInput:not([disabled])")
            assert "整体认识空间" in page.locator("#appearanceSpaceValue").text_content()
            assert page.locator("#legacySpaceBanner").is_hidden()

            # 3) 访问无效 ?space= 链接应优雅回退到有效空间，不报错
            page.goto("http://127.0.0.1/?space=nonexistent-space-id", wait_until="networkidle")
            page.wait_for_selector("#messageInput:not([disabled])")
            assert "整体认识空间" in page.locator("#appearanceSpaceValue").text_content()

            # 4) 用户模式打开设置能看见并切换空间（简短标签：整体认识 / 旧版卡片），同时过滤演示空间（含无 demo_only 标记的旧版“体验示例”空间）
            ws_legacy_demo = client.post("/api/workspaces", json={"name": "体验示例 · 规则演示", "strategy": "lifecycle"}).json()
            ws_demo = client.post("/api/demo").json()["workspace"]
            page.reload(wait_until="networkidle")
            page.wait_for_selector("#messageInput:not([disabled])")
            page.click("#openSettings")
            page.wait_for_selector("#settingsDialog[open]")
            opts_text = page.locator("#userWorkspaceSelect").inner_text()
            assert "整体认识" in opts_text and "旧版卡片" in opts_text
            assert "体验示例" not in opts_text, f"Demo space leaked into userWorkspaceSelect: {opts_text}"
            page.select_option("#userWorkspaceSelect", ws_lc["id"])
            page.wait_for_function("() => document.querySelector('#appearanceSpaceValue').textContent.includes('旧版私人空间')")
            page.click('[data-close="settingsDialog"]')
            client.delete(f"/api/workspaces/{ws_legacy_demo['id']}").raise_for_status()
            client.delete(f"/api/workspaces/{ws_demo['id']}").raise_for_status()

            # 5) 刷新后保持用户新选的 lifecycle 空间；删掉当前空间后重开首页自动回退到剩余 holistic 空间
            page.reload(wait_until="networkidle")
            page.wait_for_selector("#messageInput:not([disabled])")
            assert "旧版私人空间" in page.locator("#appearanceSpaceValue").text_content()
            client.delete(f"/api/workspaces/{ws_lc['id']}").raise_for_status()
            page.reload(wait_until="networkidle")
            page.wait_for_selector("#messageInput:not([disabled])")
            assert "整体认识空间" in page.locator("#appearanceSpaceValue").text_content()
            assert ws_h["id"] == page.input_value("#workspaceSelect")
            assert not ws_errors, ws_errors
        finally:
            client.close()
            page.close()


def check_v080_new_space_page_flow(browser):
    """v0.8.0 Spec §4 验收：从已有旧空间一键新建新版普通空间到实际页面「近况与进展」全流程演示（0 付费调用）。"""
    with TemporaryDirectory() as temp_v080:
        page = browser.new_page()
        page.set_default_timeout(7500)
        v080_errors = []
        page.on("pageerror", lambda ex: v080_errors.append(str(ex)))
        page.on("response", lambda r: v080_errors.append(r.url) if r.status >= 400 else None)
        client = isolated_app(page, temp_v080)
        try:
            # 模拟已有旧版整体认识空间（holistic_mode='standard'），验证可一键新建新版空间且旧空间保留
            init_ws = client.get("/api/workspaces").json()[0]
            with client.app.state.store.connect() as db:
                db.execute("UPDATE workspaces SET name='旧版对话空间', holistic_mode='standard' WHERE id=?", (init_ws["id"],))

            page.set_viewport_size({"width": 1280, "height": 800})
            page.goto("http://127.0.0.1/", wait_until="networkidle")
            page.wait_for_selector("#legacySpaceBanner:not([hidden])")
            assert "旧版整体认识" in page.locator("#legacyBannerText").inner_text()

            # 打开设置查看空间下拉与“新建新版空间”按钮，点击新建并自动切换到新版空间
            page.click("#openSettings")
            page.wait_for_selector("#settingsDialog[open]")
            assert "旧版整体认识" in page.locator("#userWorkspaceSelect").inner_text()
            # 验证运行方式未保存变更拦截：切到 api 但不保存 -> 点新建空间留在弹窗并提示先保存，不误切到 api
            page.select_option("#providerInput", "api")
            page.click("#userNewSpaceBtn")
            assert page.locator("#settingsDialog").get_attribute("open") is not None
            assert "未保存" in page.locator("#settingsFeedback").inner_text()
            assert client.get("/api/settings").json()["provider"] == "demo"
            # 切回 demo（与已保存一致）后再新建空间 -> 正常创建并关闭弹窗
            page.select_option("#providerInput", "demo")
            page.click("#userNewSpaceBtn")
            page.wait_for_function("() => document.querySelector('#appearanceSpaceValue').textContent.includes('新版余忆')")
            assert page.locator("#legacySpaceBanner").is_hidden()

            # 反向校验：若原先保存的是 api，打开设置改成 demo 但不保存时点新建空间同样拦截；保存后再新建并发送 -> 0 次模型请求
            client.put(
                "/api/settings",
                json={
                    "provider": "api",
                    "base_url": "https://mock.invalid/v1",
                    "model": "mock-model",
                    "api_key": "sk-mock",
                    "remember_key": False,
                },
            ).raise_for_status()
            page.click("#openSettings")
            page.wait_for_selector("#settingsDialog[open]")
            assert page.locator("#providerInput").input_value() == "api"
            page.select_option("#providerInput", "demo")
            page.click("#userNewSpaceBtn")
            assert page.locator("#settingsDialog").get_attribute("open") is not None
            assert "未保存" in page.locator("#settingsFeedback").inner_text()
            page.click("#settingsForm button[type='submit']")
            page.wait_for_function("() => !document.querySelector('#settingsDialog').open")
            assert client.get("/api/settings").json()["provider"] == "demo"
            assert not client.app.state.store.rows("SELECT 1 FROM llm_calls LIMIT 1")

            # 在新建的新版空间发送一条普通日常 + 一条待跟进申请，打开印象页点击“立即整理”
            page.fill("#messageInput", "昨天和朋友去吃了顿火锅，挺开心的。")
            page.press("#messageInput", "Enter")
            page.wait_for_selector(".message.assistant:not(.pending)")

            page.click("#userNewSession")
            page.wait_for_selector("#emptyChat")
            page.fill("#messageInput", "今天刚提交了青岚项目申请，目前在等通知。")
            page.press("#messageInput", "Enter")
            page.wait_for_selector(".message.assistant:not(.pending)")

            page.click("#appearanceButton")
            page.click("#openProfile")
            page.wait_for_selector("#holisticPanel:not([hidden])")
            page.click("#holisticReviewBtn")
            page.wait_for_function("() => document.querySelector('#holisticGrid').textContent.includes('还在跟进的事')")
            grid_text = page.locator("#holisticGrid").inner_text()
            assert "④ 近况与进展" in grid_text
            assert "还在跟进的事" in grid_text
            assert "最近发生" in grid_text
            assert "青岚" in grid_text
            assert "火锅" in grid_text
            assert "最后确认" in grid_text
            # 确认普通用户页面不出现内部实验组编号
            assert "S_B" not in grid_text and "candidate_b" not in grid_text
            page.screenshot(path=str(OUT / "v080-recent-progress.png"))

            # 确认旧版空间原样保留未被改写
            all_ws = {w["id"]: w for w in client.get("/api/workspaces").json()}
            assert all_ws[init_ws["id"]]["holistic_mode"] == "standard"
            assert not v080_errors, v080_errors
        finally:
            client.close()
            page.close()


def check_layout(page, url):
    messages = [{"role": "user" if i % 2 == 0 else "assistant",
                 "content": f"合成布局检查 {i}，这是一段用于验证长聊天布局的文字。" * 5} for i in range(100)]
    page.route(re.compile(r"/api/workspaces/[^/]+/sessions/[^/]+/messages$"), lambda r: r.fulfill(json=messages))
    # 指定外部测试服务时也禁止自动发起门控或 RSS 请求。
    page.route(re.compile(r"/(proactive/check|digital-life/refresh)$"), lambda r: r.fulfill(json={"action": "NO_REPLY"}))
    checks = []
    for w, h in SCREENS:
        page.set_viewport_size({"width": w, "height": h})
        page.goto(url, wait_until="networkidle")
        page.wait_for_selector("#messageInput:not([disabled])")
        m = page.evaluate(MEASURE)
        assert m["rootHeight"] <= h and m["rootWidth"] <= w, m
        assert m["composerBottom"] <= h and m["settingsBottom"] <= h, m
        assert m["messagesScroll"] > m["messagesHeight"] > 0, m
        assert m["scrollbar"] == "none" and m["messagesOverflow"] <= 1, m
        page.screenshot(path=str(OUT / f"layout-{w}x{h}.png"))
        checks.append(m)
    return checks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", help="仅测指定服务的布局，跳过交互操作")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    errors = []
    with TemporaryDirectory() as temp, sync_playwright() as runtime:
        browser = runtime.chromium.launch(channel="chrome", headless=True)
        try:
            page = browser.new_page()
            page.set_default_timeout(7500)
            page.on("pageerror", lambda ex: errors.append(str(ex)))
            page.on("response", lambda response: errors.append(response.url) if response.status >= 400 else None)
            if not args.url:
                client = isolated_app(page, temp)
                check_interactions(page)
                check_workspace_selection(browser)
                check_v080_new_space_page_flow(browser)
            checks = check_layout(page, args.url or "http://127.0.0.1/")
            if not args.url:
                assert not client.app.state.store.rows("SELECT 1 FROM llm_calls LIMIT 1")
                client.close()
            assert not errors, errors
            result = {"synthetic_messages": 100, "interactions": not args.url, "errors": errors, "checks": checks}
            (OUT / "layout-check.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
            print(json.dumps(result))
        except Exception:
            if not args.url:
                page.screenshot(path=str(OUT / "failure.png"))
                print("Browser errors:", errors)
            raise
        finally:
            browser.close()


if __name__ == "__main__":
    main()
