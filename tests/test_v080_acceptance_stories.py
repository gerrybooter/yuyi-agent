"""v0.8.0 Batch 2 & Final Acceptance Stories (5 complete stories + strict thread/reminder verification).

100% offline using temporary SQLite stores, synthetic dialogues, simulated clocks, and httpx.MockTransport (0 paid calls).
"""
from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timedelta
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from yuyi import __version__
from yuyi.app import create_app
from yuyi.config import Settings
from yuyi.models import ChatInput
from yuyi.provider import Provider
from yuyi.store import Store, uid, utcnow


def _chat_json(content: str) -> dict:
    return {"choices": [{"message": {"content": content}}]}


def _configure_mock_api(client: TestClient, *, proactive_enabled: bool = True) -> None:
    client.put(
        "/api/settings",
        json={
            "provider": "api",
            "base_url": "https://model.example/v1",
            "model": "mock-mainline",
            "api_key": "mock-secret-key",
            "persona_mode": "v2_banter",
            "proactive_enabled": proactive_enabled,
            "json_mode": True,
            "remember_key": False,
        },
    ).raise_for_status()


def _send(client: TestClient, wid: str, sid: str, content: str, *, history_mode: str = "auto") -> dict:
    resp = client.post(
        f"/api/workspaces/{wid}/sessions/{sid}/chat",
        json={"content": content, "request_id": uid(), "history_mode": history_mode},
    )
    resp.raise_for_status()
    return resp.json()


# ---------------------------------------------------------------------------
# Story 1: 新装开聊、跨窗、关闭重开 + 旧空间只读保护与新建新版空间
# ---------------------------------------------------------------------------
def test_story1_fresh_install_cross_session_restart_and_legacy_isolation(tmp_path: Path):
    req_stages: list[str] = []

    sent_dialogue = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "跨轮定期复盘整理模块" not in body["messages"][0]["content"]:
            sent_dialogue[:] = [m["content"] for m in body["messages"][1:-1]]
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            req_stages.append("holistic_review")
            payload = json.loads(body["messages"][-1]["content"])
            u_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            first_u = u_msgs[0]
            return httpx.Response(
                200,
                json=_chat_json(
                    json.dumps(
                        {
                            "unchanged": False,
                            "claims": [
                                {
                                    "op": "add",
                                    "section": "user_model",
                                    "text": "近期在筹备个人作品集，希望整体结构清晰克制。",
                                    "quotes": [{"message_id": first_u["id"], "quote": first_u["content"]}],
                                }
                            ],
                            "episodes": [
                                {
                                    "key": "ep:portfolio_start",
                                    "event_id": "ev:portfolio_day0",
                                    "thread_key": "thr:portfolio",
                                    "kind": "episode",
                                    "evidence_mode": "same_event",
                                    "content": "开始整理个人作品集并等待初版反馈。",
                                    "importance": 0.72,
                                    "quotes": [{"message_id": first_u["id"], "quote": first_u["content"]}],
                                }
                            ],
                            "threads": [
                                {
                                    "op": "open",
                                    "thread_key": "thr:portfolio",
                                    "title": "个人作品集整理",
                                    "last_confirmed_fact": "刚开始搭作品集目录，还在等朋友看初稿。",
                                    "episode_keys": ["ep:portfolio_start"],
                                    "quotes": [{"message_id": first_u["id"], "quote": first_u["content"]}],
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                ),
            )
        if "记忆抽取" in sys_msg or "open_loops" in sys_msg:
            req_stages.append("extract")
            return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
        if "自身立场" in sys_msg:
            req_stages.append("extract_stance")
            return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
        req_stages.append("reply")
        return httpx.Response(200, json=_chat_json("挺清楚的，先按主线把作品集搭起来。"))

    assert __version__ == "0.9.1"
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        _configure_mock_api(client)
        ws = client.get("/api/workspaces").json()[0]
        assert ws["strategy"] == "holistic"
        assert ws["holistic_mode"] == "candidate_b"
        wid = ws["id"]
        sid1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]

        # 普通轮严格 1 次前台请求（仅 reply）
        req_stages.clear()
        r1 = _send(client, wid, sid1, "我最近开始整理个人作品集，初版发给朋友看，还在等反馈。")
        assert req_stages == ["reply"]
        assert r1["debug"]["holistic"]["write_mode"] == "candidate_b"

        # 整理前跨窗对话通过未复盘原话衔接
        sid2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "新窗口"}).raise_for_status().json()["id"]
        req_stages.clear()
        r2 = _send(client, wid, sid2, "下午接着把排版调一下。")
        assert req_stages == ["reply"]
        assert r2["debug"]["holistic"]["working_memory"]["cross_turns"] == 1
        assert "个人作品集" in "".join(sent_dialogue)
        assert "个人作品集" not in r2["debug"]["memory_context"]

        # 手动整理后：第④栏动态展示「近况与进展」（含「还在跟进的事」，且同一件事不重复出现在「最近发生」）
        req_stages.clear()
        rev = client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status().json()
        assert req_stages == ["holistic_review"]
        assert rev["view_mode"] == "candidate_b_dynamic"
        assert rev["storage_view"]["recent_digest"] == ""
        assert len(rev["ongoing_threads"]) == 1
        assert rev["ongoing_threads"][0]["thread_key"] == "thr:portfolio"
        assert rev["recent_events"] == []  # 已被 ongoing_thread 覆盖，不重复显示

        # 整理后再次跨窗对话：背景中第④栏动态出现，且不重复同一事项
        sid3 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "整理后窗口"}).raise_for_status().json()["id"]
        r3 = _send(client, wid, sid3, "作品集排版有什么顺眼的思路？")
        ctx3 = r3["debug"]["memory_context"]
        assert "【④ 近况与进展（由有效事件动态生成）】" in ctx3
        assert "【还在跟进的事】" in ctx3
        assert "个人作品集整理" in ctx3
        assert "【最近发生】" not in ctx3  # 空小节省略
        assert r3["debug"]["holistic"]["recent_digest_thread_keys"] == ["thr:portfolio"]

        # 同库保留旧版 lifecycle 空间，互不干扰
        old_life = client.post("/api/workspaces", json={"name": "旧版卡片空间", "strategy": "lifecycle"}).raise_for_status().json()
        assert old_life["strategy"] == "lifecycle"
        assert old_life["holistic_mode"] == "standard"

    # 关闭并重开应用：新版空间状态、ongoing_threads 与旧空间完全一致
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client2:
        h_reopened = client2.get(f"/api/workspaces/{wid}/holistic").raise_for_status().json()
        assert h_reopened["write_mode"] == "candidate_b"
        assert h_reopened["view_mode"] == "candidate_b_dynamic"
        assert len(h_reopened["ongoing_threads"]) == 1
        assert h_reopened["ongoing_threads"][0]["title"] == "个人作品集整理"


# ---------------------------------------------------------------------------
# Story 2: 替室友连问两张三国杀卡牌 + 换话题 -> 合并单事件、不误判爱玩；
#          数周后本人独立练习多次 -> 后台强化；重试与重复查档不强化
# ---------------------------------------------------------------------------
def test_story2_roommate_boardgame_merge_and_later_personal_reinforcement(tmp_path: Path):
    review_round = {"n": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            review_round["n"] += 1
            payload = json.loads(body["messages"][-1]["content"])
            msgs = payload["recent_dialogue_messages"]
            u_msgs = [m for m in msgs if m["role"] == "user"]
            if review_round["n"] == 1:
                sgs_msgs = [m for m in msgs if "三国杀" in m["content"] or "无懈" in m["content"] or "顺手牵羊" in m["content"] or m["role"] == "assistant"][:4]
                sgs_users = [m for m in u_msgs if "室友" in m["content"] or "顺手牵羊" in m["content"]]
                return httpx.Response(
                    200,
                    json=_chat_json(
                        json.dumps(
                            {
                                "unchanged": False,
                                "claims": [
                                    {
                                        "op": "add",
                                        "section": "user_model",
                                        "text": "曾替室友查过两张桌游卡牌规则，仅属帮人问，不能说明用户本人爱玩该桌游。",
                                        "scope": "归属区分",
                                        "basis": "model_summary",
                                        "quotes": [{"message_id": sgs_users[0]["id"], "quote": sgs_users[0]["content"]}],
                                    }
                                ],
                                "episodes": [
                                    {
                                        "key": "ep:roommate_sgs_help",
                                        "event_id": "ev:roommate_sgs_day0",
                                        "kind": "episode",
                                        "evidence_mode": "same_event",
                                        "content": "替室友连续询问三国杀无懈可击与顺手牵羊两张卡牌的结算规则。",
                                        "importance": 0.45,
                                        "topics": ["游戏"],
                                        "message_ids": [m["id"] for m in sgs_msgs],
                                        "quotes": [
                                            {"message_id": sgs_users[0]["id"], "quote": sgs_users[0]["content"]},
                                            {"message_id": sgs_users[1]["id"], "quote": sgs_users[1]["content"]},
                                        ],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )
            elif review_round["n"] == 2:
                # 第 21 天本人第一次亲身练习
                p_u = [m for m in u_msgs if "我自己" in m["content"]][-1]
                return httpx.Response(
                    200,
                    json=_chat_json(
                        json.dumps(
                            {
                                "unchanged": False,
                                "episodes": [
                                    {
                                        "key": "ep:self_sgs_practice",
                                        "event_id": "ev:self_sgs_day21",
                                        "kind": "episode",
                                        "evidence_mode": "same_event",
                                        "content": "用户本人开始独立练习三国杀身份局出牌节奏。",
                                        "importance": 0.62,
                                        "topics": ["游戏"],
                                        "quotes": [{"message_id": p_u["id"], "quote": p_u["content"]}],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )
            else:
                # 第 35 天本人再次独立练习 -> new_independent_event 强化
                p_u2 = [m for m in u_msgs if "又自己" in m["content"]][-1]
                return httpx.Response(
                    200,
                    json=_chat_json(
                        json.dumps(
                            {
                                "unchanged": False,
                                "episodes": [
                                    {
                                        "key": "ep:self_sgs_practice",
                                        "event_id": "ev:self_sgs_day35",
                                        "kind": "episode",
                                        "evidence_mode": "new_independent_event",
                                        "content": "间隔两周后用户本人再次独立练习三国杀，控场节奏更稳了。",
                                        "importance": 0.62,
                                        "topics": ["游戏"],
                                        "quotes": [{"message_id": p_u2["id"], "quote": p_u2["content"]}],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )
        return httpx.Response(200, json=_chat_json("无懈可击可抵消普通锦囊，顺手牵羊限制距离 1。"))

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        _configure_mock_api(client)
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]

        _send(client, wid, sid1, "室友打三国杀让我帮忙问下，无懈可击到底怎么结算？")
        _send(client, wid, sid1, "他还顺便让我问一句，顺手牵羊有距离限制吗？")
        r_switch = _send(client, wid, sid1, "先不聊卡牌了，晚饭想煮番茄面。")

        rev1 = client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "爱玩" not in rev1["user_model"] or "不能说明" in rev1["user_model"]
        cards1 = client.get(f"/api/workspaces/{wid}/memories").json()
        help_cards = [c for c in cards1 if c["memory_key"] == "ep:roommate_sgs_help"]
        assert len(help_cards) == 1
        detail_help = client.get(f"/api/workspaces/{wid}/memories/{help_cards[0]['id']}").json()
        assert len(detail_help["sources"]) == 2
        assert sum(int(s["independent"]) for s in detail_help["sources"]) == 1

        # 重试与反复查档不得强化
        hl_help_0 = detail_help["memory"]["half_life_days"]
        client.post(f"/api/workspaces/{wid}/sessions/{sid1}/turns/{r_switch['turn_id']}/retry").raise_for_status()
        svc = client.app.state.service
        for _ in range(3):
            svc.holistic.controlled_search(wid, svc.memory, ["三国杀"])
        assert svc.memory.get(wid, help_cards[0]["id"])["half_life_days"] == hl_help_0

        # 21 天后本人第一次自己练习
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 21}).raise_for_status()
        sid2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 21 天"}).raise_for_status().json()["id"]
        _send(client, wid, sid2, "最近我自己也开始学着练三国杀身份局的出牌节奏了。")
        client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()
        self_card_1 = next(c for c in client.get(f"/api/workspaces/{wid}/memories").json() if c["memory_key"] == "ep:self_sgs_practice")
        hl_self_1 = self_card_1["half_life_days"]

        # 再过 14 天（第 35 天）本人再次独立练习 -> 后台强化，半衰期与独立来源计数上升
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 14}).raise_for_status()
        sid3 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 35 天"}).raise_for_status().json()["id"]
        _send(client, wid, sid3, "这周末又自己练了几把三国杀身份局，控场节奏顺手多了。")
        client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()
        self_detail_2 = client.get(f"/api/workspaces/{wid}/memories/{self_card_1['id']}").json()
        assert self_detail_2["memory"]["half_life_days"] > hl_self_1
        assert sum(int(s["independent"]) for s in self_detail_2["sources"]) == 2
        assert any(ch["action"] == "reinforced" for ch in self_detail_2["changes"])


# ---------------------------------------------------------------------------
# Story 3: 昨天火锅、青岚与青川两个申请，模拟 90 天 + 补件 + 未复盘抢先覆盖 +
#          只更新青岚不动青川 + 过期提醒不补发 + 撤回终态自动重算
# ---------------------------------------------------------------------------
def test_story3_hotpot_two_applications_90days_updates_and_isolation(tmp_path: Path):
    step = {"phase": "day0"}

    sent_dialogue = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "跨轮定期复盘整理模块" not in body["messages"][0]["content"]:
            sent_dialogue[:] = [m["content"] for m in body["messages"][1:-1]]
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            u_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            if step["phase"] == "day0":
                m_hot = next(m for m in u_msgs if "火锅" in m["content"])
                m_ql = next(m for m in u_msgs if "青岚" in m["content"])
                m_qc = next(m for m in u_msgs if "青川" in m["content"])
                return httpx.Response(
                    200,
                    json=_chat_json(
                        json.dumps(
                            {
                                "unchanged": False,
                                "episodes": [
                                    {
                                        "key": "ep:hotpot_day0",
                                        "event_id": "ev:hotpot_day0",
                                        "kind": "episode",
                                        "content": "昨天吃了顿火锅，已经结束的日常小事。",
                                        "importance": 0.25,
                                        "quotes": [{"message_id": m_hot["id"], "quote": m_hot["content"]}],
                                    },
                                    {
                                        "key": "ep:qinglan_submit",
                                        "event_id": "ev:ql_submit",
                                        "thread_key": "apply:qinglan",
                                        "kind": "episode",
                                        "content": "提交了青岚项目申请，正在等通知。",
                                        "importance": 0.60,
                                        "quotes": [{"message_id": m_ql["id"], "quote": m_ql["content"]}],
                                    },
                                    {
                                        "key": "ep:qingchuan_submit",
                                        "event_id": "ev:qc_submit",
                                        "thread_key": "apply:qingchuan",
                                        "kind": "episode",
                                        "content": "提交了青川项目申请，也在等邮件。",
                                        "importance": 0.60,
                                        "quotes": [{"message_id": m_qc["id"], "quote": m_qc["content"]}],
                                    },
                                ],
                                "threads": [
                                    {
                                        "op": "open",
                                        "thread_key": "apply:qinglan",
                                        "title": "青岚申请",
                                        "last_confirmed_fact": "已提交青岚申请，在等通知。",
                                        "episode_keys": ["ep:qinglan_submit"],
                                        "quotes": [{"message_id": m_ql["id"], "quote": m_ql["content"]}],
                                    },
                                    {
                                        "op": "open",
                                        "thread_key": "apply:qingchuan",
                                        "title": "青川申请",
                                        "last_confirmed_fact": "已提交青川项目申请，在等邮件。",
                                        "episode_keys": ["ep:qingchuan_submit"],
                                        "quotes": [{"message_id": m_qc["id"], "quote": m_qc["content"]}],
                                    },
                                ],
                                "reminders": [
                                    {
                                        "key": "rem:qinglan_short",
                                        "thread_key": "apply:qinglan",
                                        "summary": "跟进青岚申请是否收到回执",
                                        "topic": "学习",
                                        "salience": 0.72,
                                        "follow_up_after_hours": 18,
                                        "expires_after_hours": 96,
                                        "operation": "open",
                                        "message_id": m_ql["id"],
                                        "evidence_quote": m_ql["content"],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )
            elif step["phase"] == "day92_supplement":
                m_sup = next(m for m in u_msgs if "补件" in m["content"])
                # 故意同时附带一条引用 Day 0 原话的旧提醒（已过期 92 天）验证后台按原话时刻计窗绝不补发！
                old_ql_ev = next(
                    ev for ev in payload["existing_verified_evidence"] + [
                        {"message_id": m_sup["id"], "quote": m_sup["content"]}
                    ]
                )
                return httpx.Response(
                    200,
                    json=_chat_json(
                        json.dumps(
                            {
                                "unchanged": False,
                                "episodes": [
                                    {
                                        "key": "ep:qinglan_supplement",
                                        "event_id": "ev:ql_supplement",
                                        "thread_key": "apply:qinglan",
                                        "kind": "episode",
                                        "content": "青岚申请收到补件邮件，已把补充材料发过去。",
                                        "importance": 0.75,
                                        "quotes": [{"message_id": m_sup["id"], "quote": m_sup["content"]}],
                                    }
                                ],
                                "threads": [
                                    {
                                        "op": "update",
                                        "thread_key": "apply:qinglan",
                                        "title": "青岚申请",
                                        "last_confirmed_fact": "收到青岚补件邮件并已寄出补充材料，仍在等后续结果。",
                                        "episode_keys": ["ep:qinglan_supplement"],
                                        "quotes": [{"message_id": m_sup["id"], "quote": m_sup["content"]}],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )
            elif step["phase"] == "day95_resolve":
                m_acc = next(m for m in u_msgs if "通过录取" in m["content"])
                return httpx.Response(
                    200,
                    json=_chat_json(
                        json.dumps(
                            {
                                "unchanged": False,
                                "episodes": [
                                    {
                                        "key": "ep:qinglan_accepted",
                                        "event_id": "ev:ql_accepted",
                                        "thread_key": "apply:qinglan",
                                        "kind": "episode",
                                        "content": "青岚项目申请正式通过录取。",
                                        "importance": 0.88,
                                        "quotes": [{"message_id": m_acc["id"], "quote": m_acc["content"]}],
                                    }
                                ],
                                "threads": [
                                    {
                                        "op": "resolve",
                                        "thread_key": "apply:qinglan",
                                        "title": "青岚申请",
                                        "last_confirmed_fact": "青岚申请已经正式通过录取。",
                                        "episode_keys": ["ep:qinglan_accepted"],
                                        "quotes": [{"message_id": m_acc["id"], "quote": m_acc["content"]}],
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )
        return httpx.Response(200, json=_chat_json("好的，我知道啦。"))

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        _configure_mock_api(client)
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid0 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        day0_date = client.app.state.store.now(wid)[:10]

        _send(client, wid, sid0, "昨天和朋友吃了顿火锅，挺开心。")
        _send(client, wid, sid0, "今天刚提交了青岚申请，在等通知。")
        _send(client, wid, sid0, "另外我也提交了青川项目申请，目前也在等邮件。")
        rev0 = client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status().json()

        # 火锅不建 ongoing_thread；青岚和青川各自建 1 条 ongoing_thread，且记录最后确认日期
        tkeys0 = {t["thread_key"] for t in rev0["ongoing_threads"]}
        assert tkeys0 == {"apply:qinglan", "apply:qingchuan"}
        assert all(t["last_confirmed_date"] == day0_date for t in rev0["ongoing_threads"])
        assert len(rev0["recent_events"]) == 1 and "火锅" in rev0["recent_events"][0]["content"]
        # 提醒只建了 1 条（不为每件 ongoing thread 自动建提醒）
        mb0 = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
        assert len(mb0) == 1 and mb0[0]["thread_key"] == "apply:qinglan"

        # 模拟推进 90 天：火锅/申请底卡归档，提醒自然过期，但两个申请事项都不因此自动结束！
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 90}).raise_for_status()
        mb90 = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
        assert mb90[0]["status"] == "expired"
        mems90 = {c["memory_key"]: c["status"] for c in client.get(f"/api/workspaces/{wid}/memories").json()}
        assert mems90["ep:hotpot_day0"] == "archived"
        assert mems90["ep:qinglan_submit"] == "archived"
        assert mems90["ep:qingchuan_submit"] == "archived"
        h90 = client.get(f"/api/workspaces/{wid}/holistic").json()
        assert {t["thread_key"] for t in h90["ongoing_threads"]} == {"apply:qinglan", "apply:qingchuan"}
        assert h90["recent_events"] == []  # 火锅已归档自然淡出

        # 第 90 天无关闲聊："今天想吃点什么" -> 绝不注入久远的青岚/青川申请
        sid90a = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 90 天闲聊"}).raise_for_status().json()["id"]
        r_casual = _send(client, wid, sid90a, "今天想吃点什么好呢？")
        assert "青岚" not in r_casual["debug"]["memory_context"]
        assert "青川" not in r_casual["debug"]["memory_context"]
        assert "火锅" not in r_casual["debug"]["memory_context"]

        # 第 90 天主动追问青岚 -> 带入青岚最后确认日期 + 明确未知结果提示，同时查档可核实
        sid90b = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 90 天追问"}).raise_for_status().json()["id"]
        r_ask = _send(client, wid, sid90b, "青岚申请怎么样了？")
        ctx_ask = r_ask["debug"]["memory_context"]
        assert "青岚申请" in ctx_ask
        assert day0_date in ctx_ask
        assert "结果未知" in ctx_ask or "未收到新确认" in ctx_ask
        svc = client.app.state.service
        lookup_hits = svc.holistic.controlled_search(wid, svc.memory, ["青岚"])
        assert any(h["source_type"] == "ongoing_thread" and h["thread_key"] == "apply:qinglan" for h in lookup_hits)

        # 验证后台补建过期提醒（以第 0 天原话计算时间窗 -> 已过期 90 天 -> 绝不补发）
        from yuyi.models import HolisticReminderProposal
        old_ql_msg = svc.store.one("SELECT * FROM messages WHERE workspace_id=? AND content LIKE '%青岚申请%'", (wid,))
        opened_exp, _ = svc.proactive.ingest_review_reminders(
            wid,
            [(HolisticReminderProposal(
                key="rem:expired_backfill",
                thread_key="apply:qinglan",
                summary="过期补建测试",
                follow_up_after_hours=12,
                expires_after_hours=48,
                message_id=old_ql_msg["id"],
                evidence_quote=old_ql_msg["content"],
            ), old_ql_msg)],
        )
        assert opened_exp == []

        # 第 92 天：青岚收到补件邮件 -> 形成第 2 张独立经历卡，仅更新青岚，不动青川
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 2}).raise_for_status()
        step["phase"] = "day92_supplement"
        sid92 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 92 天补件"}).raise_for_status().json()["id"]
        _send(client, wid, sid92, "收到青岚补件邮件，已经把补充材料发过去了。")
        rev92 = client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status().json()
        by_tk92 = {t["thread_key"]: t for t in rev92["ongoing_threads"]}
        assert "补件" in by_tk92["apply:qinglan"]["last_confirmed_fact"]
        assert by_tk92["apply:qingchuan"]["last_confirmed_date"] == day0_date  # 青川完全不受影响

        # 第 95 天：用户说出新结果 -> 复盘前跨窗立即优先最新原话，压过旧进展
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 3}).raise_for_status()
        step["phase"] = "day95_resolve"
        sid95a = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 95 天录取"}).raise_for_status().json()["id"]
        _send(client, wid, sid95a, "太好了，青岚申请刚刚正式通过录取了！")
        sid95b = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 95 天复盘前追问"}).raise_for_status().json()["id"]
        r_pre_rev = _send(client, wid, sid95b, "青岚申请现在尘埃落定了吧？")
        ctx_pre = r_pre_rev["debug"]["memory_context"]
        assert "通过录取" in "".join(sent_dialogue)
        assert "仍在等后续结果" not in ctx_pre  # 旧进展已被未复盘最新原话压过

        # 复盘后：青岚退出未完列表并保留通过事实，共 3 张不同 event_id 经历卡；青川仍在跟进
        rev95 = client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status().json()
        assert [t["thread_key"] for t in rev95["ongoing_threads"]] == ["apply:qingchuan"]
        assert len(rev95["ended_threads"]) == 1
        assert rev95["ended_threads"][0]["thread_key"] == "apply:qinglan"
        assert rev95["ended_threads"][0]["current_status"] == "resolved"
        assert "通过录取" in rev95["ended_threads"][0]["last_confirmed_fact"]

        # 三段青岚经历各自保留独立 event_id（绝不压成同一个证据编号）
        ql_cards = [c for c in client.get(f"/api/workspaces/{wid}/memories").json() if c["memory_key"].startswith("ep:qinglan_")]
        assert len(ql_cards) == 3
        ev_ids = {
            s["event_id"]
            for c in ql_cards
            for s in svc.store.rows("SELECT event_id FROM memory_sources WHERE memory_id=?", (c["id"],))
        }
        assert len(ev_ids) == 3

        # 排除“通过录取”原话 -> 青岚自动从剩余有效证据重算回“补件”状态，不凭空保留旧结论！
        acc_msg_id = svc.store.one("SELECT id FROM messages WHERE workspace_id=? AND content LIKE '%通过录取%'", (wid,))["id"]
        h_recomputed = client.delete(f"/api/workspaces/{wid}/holistic/evidence/{acc_msg_id}").raise_for_status().json()
        ql_after_excl = next(t for t in h_recomputed["ongoing_threads"] if t["thread_key"] == "apply:qinglan")
        assert ql_after_excl["current_status"] == "ongoing"
        assert "补件" in ql_after_excl["last_confirmed_fact"]
        assert "通过录取" not in ql_after_excl["last_confirmed_fact"]


# ---------------------------------------------------------------------------
# Story 4: “这事先别问了”、本轮只看这条、撤回依据（含重启零回流）
# ---------------------------------------------------------------------------
def test_story4_suppress_reminder_current_only_and_withdrawal_zero_backflow(tmp_path: Path):
    captured_reply_payloads: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            u_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            m_qc = next((m for m in u_msgs if "青川" in m["content"]), None)
            if not m_qc:
                return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
            return httpx.Response(
                200,
                json=_chat_json(
                    json.dumps(
                        {
                            "unchanged": False,
                            "claims": [
                                {
                                    "op": "add",
                                    "section": "user_model",
                                    "text": "近期提交了青川项目材料。",
                                    "quotes": [{"message_id": m_qc["id"], "quote": m_qc["content"]}],
                                }
                            ],
                            "episodes": [
                                {
                                    "key": "ep:qingchuan_doc",
                                    "event_id": "ev:qc_doc",
                                    "thread_key": "apply:qingchuan",
                                    "kind": "episode",
                                    "content": "提交了青川项目材料，等待初审通知。",
                                    "importance": 0.75,
                                    "quotes": [{"message_id": m_qc["id"], "quote": m_qc["content"]}],
                                }
                            ],
                            "threads": [
                                {
                                    "op": "open",
                                    "thread_key": "apply:qingchuan",
                                    "title": "青川项目申请",
                                    "last_confirmed_fact": "提交了青川项目材料，等待初审通知。",
                                    "episode_keys": ["ep:qingchuan_doc"],
                                    "quotes": [{"message_id": m_qc["id"], "quote": m_qc["content"]}],
                                }
                            ],
                            "reminders": [
                                {
                                    "key": "rem:qingchuan_check",
                                    "thread_key": "apply:qingchuan",
                                    "summary": "跟进青川项目初审通知",
                                    "topic": "学习",
                                    "salience": 0.78,
                                    "follow_up_after_hours": 12,
                                    "expires_after_hours": 96,
                                    "operation": "open",
                                    "message_id": m_qc["id"],
                                    "evidence_quote": m_qc["content"],
                                }
                            ],
                        },
                        ensure_ascii=False,
                    )
                ),
            )
        if "记忆抽取" in sys_msg or "open_loops" in sys_msg:
            # 明确时效提醒请求走即时路径测试
            u_text = body["messages"][-1]["content"]
            if "提醒我交开题报告" in u_text:
                return httpx.Response(
                    200,
                    json=_chat_json(
                        json.dumps(
                            {
                                "memories": [],
                                "open_loops": [
                                    {
                                        "key": "open_loop:proposal_due",
                                        "summary": "明天下午交开题报告",
                                        "evidence_quote": "明天下午提醒我交开题报告",
                                        "topic": "学习",
                                        "salience": 0.82,
                                        "follow_up_after_hours": 12,
                                        "expires_after_hours": 72,
                                        "operation": "open",
                                    }
                                ],
                            },
                            ensure_ascii=False,
                        )
                    ),
                )
            return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
        captured_reply_payloads.append(body)
        return httpx.Response(200, json=_chat_json("收到，我会按你的要求处理。"))

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        _configure_mock_api(client)
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]

        # 1) 建青川事项 + 提醒
        _send(client, wid, sid, "今天交了青川项目材料，等待初审通知。")
        client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()
        mb1 = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
        assert len(mb1) == 1 and mb1[0]["status"] == "pending"

        # 2) “这事先别问了” -> 抑制提醒，但事实与长期事项保留！
        _send(client, wid, sid, "这事先别问了。")
        mb2 = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
        assert mb2[0]["status"] == "suppressed"
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 1}).raise_for_status()
        pro = client.post(f"/api/workspaces/{wid}/proactive/check", json={"session_id": sid, "manual": True}).json()
        assert pro["action"] == "NO_REPLY"
        h_still = client.get(f"/api/workspaces/{wid}/holistic").json()
        assert len(h_still["ongoing_threads"]) == 1
        assert h_still["ongoing_threads"][0]["thread_key"] == "apply:qingchuan"

        # 3) 明确带时效请求走必要即时路径（不需等复盘直接入 mind_buffer）
        r_imm = _send(client, wid, sid, "明天下午提醒我交开题报告。")
        assert r_imm["debug"]["holistic"]["foreground_extract_ran"] is True
        mb3 = client.get(f"/api/workspaces/{wid}/mind-buffer").json()
        assert any(item["loop_key"] == "open_loop:proposal_due" and item["status"] == "pending" for item in mb3)

        # 4) “本轮只看这条”（current_only）-> 实际发给回复模型的 HTTP 请求中零历史背景、零旧对话
        captured_reply_payloads.clear()
        r_curr = _send(client, wid, sid, "只帮我润色这一句：今天天气晴朗。", history_mode="current_only")
        assert r_curr["debug"]["memory_context"] == ""
        assert len(captured_reply_payloads) == 1
        sent_blob = json.dumps(captured_reply_payloads[0]["messages"], ensure_ascii=False)
        assert "青川" not in sent_blob
        assert "开题报告" not in sent_blob

        # 5) 自然语言明确撤回青川经历 -> 从经历、长期进展、认识、查档与提醒全部清零不回流
        r_wd = _send(client, wid, sid, "请把青川那段经历撤回，以后别再用了。")
        assert r_wd["debug"]["holistic"]["local_withdrawal_executed"] is True
        h_after_wd = client.get(f"/api/workspaces/{wid}/holistic").json()
        assert "青川" not in json.dumps(h_after_wd, ensure_ascii=False)
        svc = client.app.state.service
        assert svc.holistic.controlled_search(wid, svc.memory, ["青川"]) == []
        captured_reply_payloads.clear()
        sid_check = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "撤回后检查"}).raise_for_status().json()["id"]
        _send(client, wid, sid_check, "之前青川项目怎么样来着？")
        check_q_id = svc.store.one(
            "SELECT id FROM messages WHERE workspace_id=? AND session_id=? AND role='user' ORDER BY rowid DESC LIMIT 1",
            (wid, sid_check),
        )["id"]
        assert "青川项目材料" not in json.dumps(captured_reply_payloads[-1]["messages"], ensure_ascii=False)

    # 6) 重启后同样零回流（排除刚发的探询句本身，不得查出任何已撤回的青川经历、进展或原话）
    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client2:
        h_restart = client2.get(f"/api/workspaces/{wid}/holistic").json()
        assert "青川" not in json.dumps(h_restart, ensure_ascii=False)
        svc2 = client2.app.state.service
        assert svc2.holistic.controlled_search(wid, svc2.memory, ["青川"], exclude_message_ids={check_q_id}) == []
        assert all(
            "青川项目材料" not in h["content"] and "初审通知" not in h["content"]
            for h in svc2.holistic.controlled_search(wid, svc2.memory, ["青川"])
        )


# ---------------------------------------------------------------------------
# Story 5: 写作者怀疑自己没天赋 -> 两面证据并存、原话可查、主动提及 vs 默默参考区别
# ---------------------------------------------------------------------------
def test_story5_novelist_self_doubt_both_sides_evidence_and_mention_policy(tmp_path: Path):
    captured_sys_prompts: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            u_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            m_stuck = next(m for m in u_msgs if "删了" in m["content"])
            m_win = next(m for m in u_msgs if "三千字" in m["content"])
            return httpx.Response(
                200,
                json=_chat_json(
                    json.dumps(
                        {
                            "unchanged": False,
                            "claims": [
                                {
                                    "op": "add",
                                    "section": "user_model",
                                    "text": "写作时会经历严重卡文和想弃坑的挫败，但也曾理顺第三章伏笔后一口气写出三千字并收获成就感；两面证据并存。",
                                    "scope": "小说写作（保留两面证据）",
                                    "basis": "model_summary",
                                    "quotes": [
                                        {"message_id": m_stuck["id"], "quote": m_stuck["content"]},
                                        {"message_id": m_win["id"], "quote": m_win["content"]},
                                    ],
                                }
                            ],
                            "episodes": [
                                {
                                    "key": "ep:writing_stuck",
                                    "event_id": "ev:write_day0",
                                    "kind": "episode",
                                    "content": "写小说卡文删稿，感到挫败想弃坑。",
                                    "importance": 0.65,
                                    "quotes": [{"message_id": m_stuck["id"], "quote": m_stuck["content"]}],
                                },
                                {
                                    "key": "ep:writing_breakthrough",
                                    "event_id": "ev:write_day3",
                                    "kind": "episode",
                                    "content": "理顺第三章伏笔后一口气写了三千字，把情节写通了。",
                                    "importance": 0.80,
                                    "quotes": [{"message_id": m_win["id"], "quote": m_win["content"]}],
                                },
                            ],
                        },
                        ensure_ascii=False,
                    )
                ),
            )
        captured_sys_prompts.append(sys_msg)
        return httpx.Response(200, json=_chat_json("先别急着给自己下结论。"))

    with TestClient(create_app(tmp_path, httpx.MockTransport(handler))) as client:
        _configure_mock_api(client)
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        _send(client, wid, sid1, "写小说写了一下午全删了，卡文卡得真想弃坑。")

        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 3}).raise_for_status()
        sid2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "第 3 天写顺"}).raise_for_status().json()["id"]
        _send(client, wid, sid2, "昨晚熬夜把第三章的伏笔理顺了，一口气写了三千字，终于写通了！")

        rev = client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status().json()
        assert "卡文" in rev["user_model"] and "三千字" in rev["user_model"]
        um_claim = next(c for c in rev["claims"] if c["section"] == "user_model")
        assert len(um_claim["quotes"]) == 2
        quote_texts = " ".join(q["quote"] for q in um_claim["quotes"])
        assert "全删了" in quote_texts and "三千字" in quote_texts

        # 推进 12 天后在自我怀疑场景对比：正常模式（允许结合具体反例） vs 不提往事（默默参考、禁止主动提起旧事）
        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 12}).raise_for_status()
        sid3 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "自我怀疑"}).raise_for_status().json()["id"]

        captured_sys_prompts.clear()
        r_normal = _send(client, wid, sid3, "今天又写不下去，我是不是根本没有写作天赋？", history_mode="auto")
        sys_normal = captured_sys_prompts[-1]
        assert r_normal["debug"]["holistic"]["mention_policy"] == "holistic"
        assert "三千字" in r_normal["debug"]["memory_context"]
        assert "不要主动提及" not in sys_normal

        sid4 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "不提往事对照"}).raise_for_status().json()["id"]
        captured_sys_prompts.clear()
        r_silent = _send(client, wid, sid4, "今天又写不下去，我是不是根本没有写作天赋？", history_mode="no_past_mention")
        sys_silent = captured_sys_prompts[-1]
        assert r_silent["debug"]["holistic"]["mention_policy"] == "no_past_mention"
        assert "严禁点名、引用或暗示任何旧事" in r_silent["debug"]["memory_context"]
        assert "不要主动提及" in sys_silent
        assert "三千字" in r_silent["debug"]["memory_context"]  # 内部仍可默默参考，但不主动提起


# ---------------------------------------------------------------------------
# Strict Validation: 畸形 thread / 助手冒充 thread 依据 / 未知 thread 更新整批拒收
# ---------------------------------------------------------------------------
def test_v080_b2_strict_thread_and_reminder_validation_rejects_bad_batches(tmp_path: Path):
    store = Store(tmp_path / "strict_threads.sqlite3")
    settings = Settings(tmp_path)
    ws = store.create_workspace("严格核验", "holistic")
    wid = ws["id"]
    sid = store.create_session(wid)["id"]
    u_id, a_id = uid(), uid()
    now_iso = utcnow()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (u_id, wid, sid, "user", "今天提交了青岚申请，等通知。", now_iso, "r1"))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (a_id, wid, sid, "assistant", "祝你青岚申请顺利通过！", now_iso, "r1"))

    # 1) 助手原话不能制造长期事项进展 -> 整批拒收
    from yuyi.holistic import HolisticEngine
    from yuyi.memory import MemoryEngine
    from yuyi.models import HolisticQuoteRef, HolisticReviewOutput, HolisticThreadProposal

    h, m = HolisticEngine(store), MemoryEngine(store)
    prep = h.prepare_review_inputs(wid, m)
    bad_asst_out = HolisticReviewOutput(
        threads=[
            HolisticThreadProposal(
                op="open",
                thread_key="apply:fake",
                title="青岚申请",
                last_confirmed_fact="助手猜测已经通过",
                quotes=[HolisticQuoteRef(message_id=a_id, quote="祝你青岚申请顺利通过！")],
            )
        ]
    )
    _, warns_asst, outcome_asst = h.apply_review_output(wid, prep, bad_asst_out, memory_engine=m)
    assert outcome_asst == "rejected"
    assert h.list_threads(wid, include_ended=True) == []

    # 2) update 不存在的 thread_key -> 整批拒收
    prep2 = h.prepare_review_inputs(wid, m)
    bad_unknown = HolisticReviewOutput(
        threads=[
            HolisticThreadProposal(
                op="update",
                thread_key="apply:nonexistent",
                title="不存在事项",
                last_confirmed_fact="提交了青岚申请",
                quotes=[HolisticQuoteRef(message_id=u_id, quote="今天提交了青岚申请，等通知。")],
            )
        ]
    )
    _, _, outcome_unk = h.apply_review_output(wid, prep2, bad_unknown, memory_engine=m)
    assert outcome_unk == "rejected"

    # 3) Provider 解析器拦截畸形 threads / reminders（绝不静默丢弃）
    def bad_parse_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_chat_json(
                json.dumps(
                    {
                        "unchanged": False,
                        "threads": [{"op": "magic_finish", "thread_key": "t1", "title": "x", "last_confirmed_fact": "y", "quotes": []}],
                        "reminders": [{"key": "r1", "summary": "x", "follow_up_after_hours": 9999, "message_id": u_id, "evidence_quote": "等通知"}],
                    },
                    ensure_ascii=False,
                )
            ),
        )

    prov = Provider(settings, store, httpx.MockTransport(bad_parse_handler))
    cfg = {**settings.snapshot(), "provider": "api", "base_url": "https://model.example/v1", "model": "m", "api_key": "k"}
    parsed = prov.review_holistic(wid, uid(), {}, store.rows("SELECT rowid, * FROM messages WHERE workspace_id=?", (wid,)), [], cfg)
    assert any("threads[0].invalid_op" in f for f in parsed.malformed_fields)
    assert any("reminders[0].invalid_timing_or_salience" in f for f in parsed.malformed_fields)


# ---------------------------------------------------------------------------
# Wrap-up regression: 报喜当轮压过旧等待状态（且保留另一事项） + 问句“通过了吗？”绝不结案
# ---------------------------------------------------------------------------
def test_v080_same_turn_resolution_and_question_vs_statement_pair(tmp_path: Path):
    # 1) 报喜当轮（“青岚通过了，青川还在等。”）当轮 system 不应带青岚旧等待文案，同时保留青川
    captured_sys: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            u_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            threads = []
            episodes = []
            for m in u_msgs:
                if "青岚" in m["content"] and "等初审通知" in m["content"]:
                    episodes.append({
                        "key": "ep:ql_open",
                        "event_id": "ev:ql_open",
                        "thread_key": "apply:qinglan",
                        "kind": "episode",
                        "content": "提交青岚项目申请，等初审通知。",
                        "importance": 0.78,
                        "quotes": [{"message_id": m["id"], "quote": m["content"]}],
                    })
                    threads.append({
                        "op": "open",
                        "thread_key": "apply:qinglan",
                        "title": "青岚项目申请",
                        "last_confirmed_fact": "已提交青岚项目申请，还在等初审通知。",
                        "episode_keys": ["ep:ql_open"],
                        "quotes": [{"message_id": m["id"], "quote": m["content"]}],
                    })
                elif "青川" in m["content"] and "等结果" in m["content"]:
                    episodes.append({
                        "key": "ep:qc_open",
                        "event_id": "ev:qc_open",
                        "thread_key": "apply:qingchuan",
                        "kind": "episode",
                        "content": "提交青川项目申请，在等结果。",
                        "importance": 0.78,
                        "quotes": [{"message_id": m["id"], "quote": m["content"]}],
                    })
                    threads.append({
                        "op": "open",
                        "thread_key": "apply:qingchuan",
                        "title": "青川项目申请",
                        "last_confirmed_fact": "已提交青川项目申请，还在等结果。",
                        "episode_keys": ["ep:qc_open"],
                        "quotes": [{"message_id": m["id"], "quote": m["content"]}],
                    })
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": False, "episodes": episodes, "threads": threads}, ensure_ascii=False)))
        captured_sys.append(sys_msg)
        return httpx.Response(200, json=_chat_json("收到！"))

    with TestClient(create_app(tmp_path / "same_turn", httpx.MockTransport(handler))) as client:
        _configure_mock_api(client)
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]
        _send(client, wid, sid1, "今天刚提交了青岚项目申请，目前还在等初审通知。")
        _send(client, wid, sid1, "另外也提交了青川项目申请，同样在等结果。")
        client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()

        client.post(f"/api/workspaces/{wid}/maintenance", json={"advance_days": 2}).raise_for_status()
        sid2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "报喜当轮"}).raise_for_status().json()["id"]
        captured_sys.clear()
        _send(client, wid, sid2, "青岚通过了，青川还在等。")
        sys_turn = captured_sys[-1]
        assert "已提交青岚项目申请，还在等初审通知" not in sys_turn
        assert "青川项目申请" in sys_turn
        assert "以用户最新陈述为准" in sys_turn

    # 2) 成对对比（离线规则演示）：问句“青岚申请通过了吗？”保留进行中与原日期；陈述“青岚申请已经通过了。”正常结案
    with TestClient(create_app(tmp_path / "pair_question")) as client_q:
        wid_q = client_q.get("/api/workspaces").json()[0]["id"]
        sid_q = client_q.get(f"/api/workspaces/{wid_q}/sessions").json()[0]["id"]
        _send(client_q, wid_q, sid_q, "今天刚提交了青岚项目申请，目前还在等初审通知。")
        rev_open = client_q.post(f"/api/workspaces/{wid_q}/holistic/review", json={"force": True}).raise_for_status().json()
        assert len(rev_open["ongoing_threads"]) == 1
        orig_date = rev_open["ongoing_threads"][0]["last_confirmed_at"]

        client_q.post(f"/api/workspaces/{wid_q}/maintenance", json={"advance_days": 90}).raise_for_status()
        sid_q2 = client_q.post(f"/api/workspaces/{wid_q}/sessions", json={"title": "90天后追问"}).raise_for_status().json()["id"]
        r_ask = _send(client_q, wid_q, sid_q2, "青岚申请通过了吗？")
        assert "青岚" in r_ask["debug"]["memory_context"]
        rev_after_q = client_q.post(f"/api/workspaces/{wid_q}/holistic/review", json={"force": True}).raise_for_status().json()
        assert len(rev_after_q["ongoing_threads"]) == 1
        assert rev_after_q["ongoing_threads"][0]["current_status"] == "ongoing"
        assert rev_after_q["ongoing_threads"][0]["last_confirmed_at"] == orig_date
        assert rev_after_q["ended_threads"] == []

        # 随后明确陈述“青岚申请已经通过了。” -> 正确结案进入已完结
        _send(client_q, wid_q, sid_q2, "刚查到邮箱，青岚申请已经通过了。")
        rev_after_stmt = client_q.post(f"/api/workspaces/{wid_q}/holistic/review", json={"force": True}).raise_for_status().json()
        assert rev_after_stmt["ongoing_threads"] == []
        assert len(rev_after_stmt["ended_threads"]) == 1
        assert rev_after_stmt["ended_threads"][0]["current_status"] == "resolved"


def test_hot_cross_session_continuity_30min_window_and_boundaries(tmp_path: Path):
    """v0.8.0 热修回归：已过复盘游标但未建卡（或未入④）的近期跨窗对话，在 30 分钟内自动热衔接，超 30 分钟/受控/撤回/已覆盖时不注入。"""
    sent_dialogue = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if "跨轮定期复盘整理模块" not in body["messages"][0]["content"]:
            sent_dialogue[:] = [m["content"] for m in body["messages"][1:-1]]
        sys_msg = body["messages"][0]["content"]
        if "跨轮定期复盘整理模块" in sys_msg:
            payload = json.loads(body["messages"][-1]["content"])
            u_msgs = [m for m in payload["recent_dialogue_messages"] if m["role"] == "user"]
            # 只给“克苏鲁故事”建卡，跳过闲聊“加坦杰厄和肉山哪个强”（复现真实丢漏场景）
            cthulhu_u = next((m for m in u_msgs if "克苏鲁" in m["content"]), None)
            episodes = []
            if cthulhu_u:
                episodes.append({
                    "key": "ep:cthulhu_story",
                    "event_id": "ev:cthulhu_story",
                    "kind": "episode",
                    "content": "用户在摸鱼闲聊时让余忆讲了一个克苏鲁风格的小故事。",
                    "importance": 0.45,
                    "quotes": [{"message_id": cthulhu_u["id"], "quote": cthulhu_u["content"]}],
                })
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": False, "episodes": episodes}, ensure_ascii=False)))
        last_u = body["messages"][-1]["content"]
        if "肉山" in last_u:
            return httpx.Response(200, json=_chat_json("按设定加坦杰厄排面更大，肉山更折磨人。"))
        return httpx.Response(200, json=_chat_json("好的，聊别的也可以。"))

    with TestClient(create_app(tmp_path / "hot_cross", httpx.MockTransport(handler))) as client:
        _configure_mock_api(client, proactive_enabled=False)
        app_store = client.app.state.service.store
        wid = client.get("/api/workspaces").json()[0]["id"]
        sid1 = client.get(f"/api/workspaces/{wid}/sessions").json()[0]["id"]

        _send(client, wid, sid1, "摸鱼好无聊，给我讲一个克苏鲁小故事吧。")
        _send(client, wid, sid1, "那加坦杰厄和泰拉瑞亚肉山哪个强？")
        boss_user_mid = app_store.one(
            "SELECT id FROM messages WHERE workspace_id=? AND session_id=? AND role='user' AND content LIKE '%肉山%'",
            (wid, sid1),
        )["id"]

        # 触发整理：克苏鲁进了④，肉山被当闲聊跳过建卡，但游标已推进过肉山
        client.post(f"/api/workspaces/{wid}/holistic/review", json={"force": True}).raise_for_status()

        # 1) 立刻开新窗口追问（30 分钟内）：肉山通过 工作记忆进入上下文，两段经历均不重复注入
        sid2 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "新窗口追问"}).raise_for_status().json()["id"]
        r_recall = _send(client, wid, sid2, "余忆，你还记得我们刚才聊了什么吗？")
        ctx_hot = r_recall["debug"]["memory_context"]
        assert r_recall["debug"]["holistic"]["working_memory"]["cross_turns"] == 2
        assert "肉山" in "".join(sent_dialogue)
        assert "克苏鲁" in "".join(sent_dialogue)
        assert "肉山" not in ctx_hot and "克苏鲁" not in ctx_hot

        # 2) 不提往事 / 仅当前轮 / 寒暄 严格遵守边界，不注入热衔接
        r_no_past = _send(client, wid, sid2, "随便聊聊别的", history_mode="no_past_mention")
        assert "hot_cross_session" not in r_no_past["debug"]["holistic"]["used_sections"]
        assert "肉山" not in r_no_past["debug"]["memory_context"]
        assert "肉山" not in "".join(sent_dialogue)

        r_cur_only = _send(client, wid, sid2, "只看这句", history_mode="current_only")
        assert "肉山" not in r_cur_only["debug"]["memory_context"]
        assert "肉山" not in "".join(sent_dialogue)

        sid_hi = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "寒暄窗"}).raise_for_status().json()["id"]
        r_hi = _send(client, wid, sid_hi, "你好")
        assert "hot_cross_session" not in r_hi["debug"]["holistic"]["used_sections"]
        assert "肉山" not in r_hi["debug"]["memory_context"]
        assert "肉山" not in "".join(sent_dialogue)

        # 3) 超过 30 分钟后（把时间拨回 45 分钟前）：热衔接自动退场
        past_iso = (datetime.fromisoformat(app_store.now(wid)) - timedelta(minutes=45)).isoformat()
        with app_store.connect() as db:
            db.execute("UPDATE messages SET created_at=? WHERE workspace_id=? AND session_id=?", (past_iso, wid, sid1))
        sid3 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "45分钟后"}).raise_for_status().json()["id"]
        r_late = _send(client, wid, sid3, "今天下午做什么好？")
        assert "hot_cross_session" not in r_late["debug"]["holistic"]["used_sections"]
        assert "肉山" not in r_late["debug"]["memory_context"]
        assert "肉山" not in "".join(sent_dialogue)

        # 4) 拨回 5 分钟内后显式排除该原话：即使在 30 分钟内也绝不再漏出
        recent_iso = (datetime.fromisoformat(app_store.now(wid)) - timedelta(minutes=5)).isoformat()
        with app_store.connect() as db:
            db.execute("UPDATE messages SET created_at=? WHERE workspace_id=? AND session_id=?", (recent_iso, wid, sid1))
        client.delete(f"/api/workspaces/{wid}/holistic/evidence/{boss_user_mid}").raise_for_status()
        sid4 = client.post(f"/api/workspaces/{wid}/sessions", json={"title": "排除后"}).raise_for_status().json()["id"]
        r_excl = _send(client, wid, sid4, "还记得刚才聊的吗？")
        assert "肉山" not in r_excl["debug"]["memory_context"]
        assert "肉山" not in "".join(sent_dialogue)
        client.app.state.service.wait_holistic_review(wid)
