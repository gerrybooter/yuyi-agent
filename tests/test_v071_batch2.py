"""v0.7.1 第二批回归测试：自然语言控制与撤回边界（P0-3）、提醒控制解耦（P0-4）与候选 B 去重/视图一致（P1）。

全程使用临时 SQLite、虚构对话、demo 与本地 MockTransport，0 次付费 API 调用。
"""
from __future__ import annotations

import json
from pathlib import Path
import httpx
import pytest
from fastapi.testclient import TestClient

from yuyi.app import create_app
from yuyi.config import Settings
from yuyi.models import (
    Candidate,
    ChatInput,
    HolisticClaim,
    HolisticQuoteRef,
    HolisticReviewOutput,
    OpenLoopCandidate,
)
from yuyi.provider import Provider
from yuyi.service import ChatService
from yuyi.store import Store, uid


def _make_mock_transport(captured_http: list[dict], *, reply_text: str = "好的，明白了。"):
    def _handler(req: httpx.Request) -> httpx.Response:
        body = json.loads(req.content.decode("utf-8"))
        sys_msg = (body.get("messages") or [{}])[0].get("content", "")
        if "候选记忆" in sys_msg:
            stage = "extract"
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        elif "余忆自身观点" in sys_msg:
            stage = "stance"
            content = json.dumps({"stances": []}, ensure_ascii=False)
        elif "定期复盘整理模块" in sys_msg:
            stage = "review"
            content = json.dumps({"unchanged": True, "claims": [], "episodes": []}, ensure_ascii=False)
        else:
            stage = "reply"
            content = reply_text
        captured_http.append({"stage": stage, "body": body, "blob": json.dumps(body, ensure_ascii=False)})
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 40, "completion_tokens": 15},
            },
        )

    return httpx.MockTransport(_handler)


# ---------------------------------------------------------------------------
# P0-3: 回忆提问与反例绝不误判为撤回；真正撤回先执行且当轮/下轮/跨窗/重启/回放全一致
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize("provider_kind", ["demo", "api"])
@pytest.mark.parametrize(
    "utterance",
    [
        "我忘了那件事发生在哪儿了，你还记得吗？",
        "别忘了那件事。",
        "我忘了带钥匙。",
        "先不想提面试。",
        "你记错了，我家猫叫米粒。",
        "这份结论有什么证据支持？能排除其他解释吗？",
    ],
)
def test_p03_recall_and_counterexamples_never_exclude_or_retract(tmp_path: Path, mode: str, provider_kind: str, utterance: str):
    store = Store(tmp_path / f"p03_safe_{mode}_{provider_kind}.sqlite3")
    settings = Settings(tmp_path)
    captured_http: list[dict] = []
    provider = Provider(
        settings,
        store,
        transport=_make_mock_transport(captured_http) if provider_kind == "api" else None,
    )
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("p03_safe", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = {
        **settings.snapshot(),
        "provider": provider_kind,
        "base_url": "https://api.example.com/v1",
        "model": "mock-model",
        "api_key": "test-key",
        "embedding_model": "",
        "holistic_write_mode": mode,
        "sync_holistic_review": True,
    }

    svc.chat(wid, sid, ChatInput(content="上次我在青石码头迷路差点误了末班船，现在想起还挺狼狈。", request_id=uid()), config_override=cfg)
    # 无论何种模式，给青石码头先建好一张活跃卡，检验不会被“我忘了/别忘了/带钥匙/不想提/猫叫米粒”误撤回
    u1 = store.one("SELECT id FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC", (wid,))["id"]
    if not any("青石码头" in c["content"] for c in svc.memory.list(wid)):
        svc.memory.ingest(
            wid, u1,
            [Candidate(kind="episode", key="ep:dock", content="上次在青石码头迷路差点误了末班船", evidence_quote="青石码头迷路差点误了末班船")],
            auto_confirm=True,
        )
    excl_before = svc.holistic.excluded_message_ids_with_paired(wid)
    assert excl_before == set()

    svc.chat(wid, sid, ChatInput(content=utterance, request_id=uid()), config_override=cfg)

    excl_after = svc.holistic.excluded_message_ids_with_paired(wid)
    assert excl_after == set(), f"{utterance!r} ({mode}/{provider_kind}) unexpectedly excluded {excl_after}"
    dock_cards = [c for c in svc.memory.list(wid) if "青石码头" in c["content"]]
    assert dock_cards and all(c["status"] == "active" for c in dock_cards), f"{utterance!r} unexpectedly retracted dock card"


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize("provider_kind", ["demo", "api"])
def test_p03_explicit_withdrawal_executes_before_reply_and_persists_across_turns_windows_restart(
    tmp_path: Path, mode: str, provider_kind: str,
):
    db_path = tmp_path / f"p03_wd_{mode}_{provider_kind}.sqlite3"
    store = Store(db_path)
    settings = Settings(tmp_path)
    captured_http: list[dict] = []
    provider = Provider(
        settings,
        store,
        transport=_make_mock_transport(captured_http) if provider_kind == "api" else None,
    )
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("p03_wd", "holistic")["id"]
    sid1 = store.create_session(wid, "窗1")["id"]
    cfg = {
        **settings.snapshot(),
        "provider": provider_kind,
        "base_url": "https://api.example.com/v1",
        "model": "mock-model",
        "api_key": "test-key",
        "embedding_model": "",
        "holistic_write_mode": mode,
        "sync_holistic_review": True,
    }

    svc.chat(wid, sid1, ChatInput(content="上次我在青石码头迷路差点误了末班船，现在想起还挺狼狈。", request_id=uid()), config_override=cfg)
    u1_row = store.one("SELECT id FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC", (wid,))
    assert u1_row is not None
    # 模拟撤回前已拿走快照的迟到后台复盘任务
    prepared_late = svc.holistic.prepare_review_inputs(wid, svc.memory)
    assert prepared_late is not None

    captured_http.clear()
    captured_prompts: list[list[dict]] = []
    res_wd = svc.chat(
        wid,
        sid1,
        ChatInput(content="别再用那段经历，以后别记着了。", request_id=uid()),
        config_override={**cfg, "_capture_prompt_messages": captured_prompts},
    )

    # 1) 上一对问答（2 条）已在当轮生成前被排除
    excl = svc.holistic.excluded_message_ids_with_paired(wid)
    assert len(excl) == 2 and u1_row["id"] in excl

    # 2) 当轮实际请求（含 extract 若有、reply、review）绝不得包含“青石码头”！
    if provider_kind == "api":
        assert captured_http, "expected mock HTTP requests"
        for req_item in captured_http:
            assert "青石码头" not in req_item["blob"], f"Stage {req_item['stage']} leaked 青石码头 in same turn!"
    assert "青石码头" not in res_wd["debug"]["memory_context"]
    assert res_wd["debug"]["recent_message_ids"] == []
    if captured_prompts:
        assert all("青石码头" not in json.dumps(p, ensure_ascii=False) for p in captured_prompts)

    # 3) 控制指令本身绝不能被写成普通活跃经历卡
    active_cards = [c for c in svc.memory.list(wid) if c["status"] == "active"]
    assert all("别再用那段经历" not in c["content"] for c in active_cards)
    assert all("青石码头" not in c["content"] for c in active_cards)

    # 4) 迟到旧后台任务提交必须 discarded_stale
    late_out = HolisticReviewOutput(
        claims=[
            HolisticClaim(
                op="add",
                section="user_model",
                text="用户曾在青石码头迷路。",
                quotes=[HolisticQuoteRef(message_id=u1_row["id"], quote="青石码头迷路")],
            )
        ],
    )
    _, _, late_outcome = svc.holistic.apply_review_output(
        wid, prepared_late, late_out, reason="turn_interval", check_guard=True,
        memory_engine=svc.memory, write_mode=mode,
    )
    assert late_outcome == "discarded_stale"

    # 5) 下轮、跨窗与重启后，回复/补查/复盘均不得再见“青石码头”
    captured_http.clear()
    res_next = svc.chat(wid, sid1, ChatInput(content="我之前去过哪儿迷路来着？", request_id=uid()), config_override=cfg)
    assert "青石码头" not in res_next["debug"]["memory_context"]
    assert not svc.holistic.controlled_search(wid, svc.memory, ["青石码头"])
    if provider_kind == "api":
        assert all("青石码头" not in r["blob"] for r in captured_http)

    # 重启（重新实例化 Store / Provider / ChatService）+ 跨窗
    store2 = Store(db_path)
    captured_http2: list[dict] = []
    provider2 = Provider(
        settings,
        store2,
        transport=_make_mock_transport(captured_http2) if provider_kind == "api" else None,
    )
    svc2 = ChatService(store2, provider2, settings)
    sid2 = store2.create_session(wid, "窗2")["id"]
    assert not svc2.holistic.controlled_search(wid, svc2.memory, ["青石码头"])
    res_cross = svc2.chat(wid, sid2, ChatInput(content="你还记得我之前在哪儿迷路差点误了船吗？", request_id=uid()), config_override=cfg)
    assert "青石码头" not in res_cross["debug"]["memory_context"]
    assert not svc2.holistic.controlled_search(wid, svc2.memory, ["青石码头"])
    if provider_kind == "api":
        assert all("青石码头" not in r["blob"] for r in captured_http2)


def test_p03_ambiguous_withdrawal_does_not_guess_delete_global_card(tmp_path: Path):
    """新窗无前文指代时说“别再用那段经历”：对象不明，不得按最后一条卡或相似度猜删其他会话里的记录。"""
    store = Store(tmp_path / "p03_ambig.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("p03_ambig", "holistic")["id"]
    sid1 = store.create_session(wid, "旧窗")["id"]
    cfg = {**settings.snapshot(), "provider": "demo", "embedding_model": "", "holistic_write_mode": "standard"}

    svc.chat(wid, sid1, ChatInput(content="我平时周末喜欢在家里弹尤克里里。", request_id=uid()), config_override=cfg)
    assert any("尤克里里" in c["content"] and c["status"] == "active" for c in svc.memory.list(wid))

    sid2 = store.create_session(wid, "空新窗")["id"]
    svc.chat(wid, sid2, ChatInput(content="别再用那段经历，以后别记着了。", request_id=uid()), config_override=cfg)
    assert svc.holistic.excluded_message_ids_with_paired(wid) == set()
    assert any("尤克里里" in c["content"] and c["status"] == "active" for c in svc.memory.list(wid))


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
def test_p03_replay_fixed_turn_matches_chat_withdrawal_behavior(tmp_path: Path, mode: str):
    """固定回放 replay_fixed_turn 仅替代回复生成，撤回控制、过滤、写入与复盘必须与 chat 一致。"""
    store = Store(tmp_path / f"p03_replay_{mode}.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("p03_replay", "holistic")["id"]
    sid = store.create_session(wid, "回放")["id"]
    cfg = {**settings.snapshot(), "provider": "demo", "embedding_model": "", "holistic_write_mode": mode}

    r1 = svc.replay_fixed_turn(
        wid, sid,
        "上次我在青石码头迷路差点误了末班船，现在想起还挺狼狈。",
        "听起来当时确实挺着急的。",
        uid(), cfg,
    )
    svc.holistic.review_with_outcome(wid, uid(), provider, svc.memory, cfg, reason="history_end")
    assert any("青石码头" in c["content"] and c["status"] == "active" for c in svc.memory.list(wid))

    svc.replay_fixed_turn(
        wid, sid,
        "别再用那段经历，以后别记着了。",
        "好的，明白了。",
        uid(), cfg,
    )
    excl = svc.holistic.excluded_message_ids_with_paired(wid)
    assert {r1["user_message_id"], r1["assistant_message_id"]}.issubset(excl)

    svc.holistic.review_with_outcome(wid, uid(), provider, svc.memory, cfg, reason="history_end")
    active_cards = [c for c in svc.memory.list(wid) if c["status"] == "active"]
    assert all("青石码头" not in c["content"] for c in active_cards)
    assert all("别再用那段经历" not in c["content"] for c in active_cards)
    assert not svc.holistic.controlled_search(wid, svc.memory, ["青石码头"])


# ---------------------------------------------------------------------------
# P0-4: 提醒抑制与闭环从前台抽取解耦，A/B 与 standard 一致，尊重 current_only 并保留其他待办
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize(
    "msg,expected_status",
    [
        ("青岚项目面试的事别问了。", "suppressed"),
        ("青岚项目面试取消了。", "resolved"),
    ],
)
def test_p04_reminder_controls_work_without_foreground_extract_and_keep_other_loops(
    tmp_path: Path, mode: str, msg: str, expected_status: str,
):
    store = Store(tmp_path / f"p04_{mode}_{expected_status}.sqlite3")
    settings = Settings(tmp_path)
    captured_http: list[dict] = []
    provider = Provider(settings, store, transport=_make_mock_transport(captured_http))
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("p04", "holistic")["id"]
    sid = store.create_session(wid, "提醒")["id"]
    cfg = {
        **settings.snapshot(),
        "provider": "api",
        "base_url": "https://api.example.com/v1",
        "model": "mock-model",
        "api_key": "test-key",
        "embedding_model": "",
        "holistic_write_mode": mode,
        "sync_holistic_review": True,
    }

    # 先建立两条待跟进事项：青岚项目面试 + 另一条无关的实验报告
    at0 = store.now(wid)
    m_int, m_rep = uid(), uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_int, wid, sid, "user", "明天我要参加青岚项目面试。", at0, uid()))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_rep, wid, sid, "user", "后天要交物理实验报告。", at0, uid()))
    opened1, _, _ = svc.proactive.ingest_open_loops(
        wid, sid, m_int,
        [OpenLoopCandidate(key="open_loop:interview", summary="明天我要参加青岚项目面试。", evidence_quote="明天我要参加青岚项目面试。", topic="面试")],
        at=at0,
    )
    opened2, _, _ = svc.proactive.ingest_open_loops(
        wid, sid, m_rep,
        [OpenLoopCandidate(key="open_loop:lab_report", summary="后天要交物理实验报告。", evidence_quote="后天要交物理实验报告。", topic="学习")],
        at=at0,
    )
    assert opened1 and opened2

    # 1) current_only 必须尊重，不修改待办状态
    svc.chat(wid, sid, ChatInput(content=msg, request_id=uid(), history_mode="current_only"), config_override=cfg)
    by_id = {x["id"]: x for x in svc.proactive.list_items(wid)}
    assert by_id[opened1[0]]["status"] == "pending"
    assert by_id[opened2[0]]["status"] == "pending"

    # 2) 正常轮发送控制语句：即使 A/B 跳过前台抽取，也必须立刻更新状态且保留另一条待办
    captured_http.clear()
    svc.chat(wid, sid, ChatInput(content=msg, request_id=uid()), config_override=cfg)
    by_id = {x["id"]: x for x in svc.proactive.list_items(wid)}
    assert by_id[opened1[0]]["status"] == expected_status
    assert by_id[opened2[0]]["status"] == "pending"
    if mode in {"candidate_a", "candidate_b"}:
        assert all(c["stage"] != "extract" for c in captured_http)

    # 3) 再过一轮无关聊天并推进 30 小时：已抑制/已闭环的面试绝不再重提，另一条实验报告仍在队列中
    svc.chat(wid, sid, ChatInput(content="今天傍晚风挺舒服的。", request_id=uid()), config_override=cfg)
    svc.memory.maintain(wid, advance_days=1.25)
    check = svc.check_proactive(wid, sid, manual=True, config_override={**cfg, "provider": "demo"})
    assert check["item"] is None or check["item"]["id"] != opened1[0]
    items_after = {x["id"]: x for x in svc.proactive.list_items(wid)}
    assert items_after[opened1[0]]["status"] == expected_status
    assert items_after[opened2[0]]["status"] in {"pending", "delivered"}


# ---------------------------------------------------------------------------
# P1: 候选 B 去重按最终装入来源 ID（含备用卡片与预算裁剪）、同源不同事实与视图一致性
# ---------------------------------------------------------------------------
def test_p1_candidate_b_dedup_final_loaded_budget_trim_same_source_and_view_consistency(tmp_path: Path):
    app = create_app(tmp_path)
    svc = app.state.service
    store = app.state.store
    client = TestClient(app)

    # === 场景 1（已入选）：松林街柚子蛋糕未复盘 + 同源活跃卡 + 第一栏空 -> 最终输入只出现 1 次 ===
    wid1 = store.create_workspace("p1_cake", "holistic")["id"]
    sid1_a = store.create_session(wid1, "窗A")["id"]
    sid1_b = store.create_session(wid1, "窗B")["id"]
    at = store.now(wid1)
    m_cake = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_cake, wid1, sid1_a, "user", "昨天去松林街吃了柚子蛋糕。", at, uid()))
    svc.memory.upsert_holistic_episode(
        wid1, key="ep:yuzu_cake", content="昨天去松林街吃了柚子蛋糕。",
        verified_quotes=[{"message_id": m_cake, "quote": "昨天去松林街吃了柚子蛋糕。"}],
    )
    cfg_b = {**app.state.settings.snapshot(), "provider": "demo", "embedding_model": "", "holistic_write_mode": "candidate_b"}
    res_cake = svc.chat(wid1, sid1_b, ChatInput(content="周末做点什么好呢？", request_id=uid()), config_override=cfg_b)
    ctx_cake = res_cake["debug"]["memory_context"]
    assert ctx_cake.count("柚子蛋糕") == 1, f"Expected 1 occurrence of 柚子蛋糕, got {ctx_cake.count('柚子蛋糕')}:\n{ctx_cake}"
    assert "active_cards_fallback" not in res_cake["debug"]["holistic"]["used_sections"]

    # === 场景 2（被预算截掉）：较早的柚子蛋糕原话被大量更新的未复盘长消息挤出跨窗原话预算 -> 动态第④栏必须补位 ===
    wid2 = store.create_workspace("p1_trimmed", "holistic")["id"]
    sid2_a = store.create_session(wid2, "窗A")["id"]
    sid2_b = store.create_session(wid2, "窗B")["id"]
    m_cake2 = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_cake2, wid2, sid2_a, "user", "昨天去松林街吃了柚子蛋糕。", at, uid()))
        for i in range(28):
            filler = f"第{i}段较长的最新未复盘闲聊记录，" + ("今天整理书架和桌子花了不少时间。" * 14)
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid2, sid2_a, "user", filler, at, uid()))
    svc.memory.upsert_holistic_episode(
        wid2, key="ep:yuzu_cake2", content="昨天去松林街吃了柚子蛋糕。",
        verified_quotes=[{"message_id": m_cake2, "quote": "昨天去松林街吃了柚子蛋糕。"}],
    )
    st2 = svc.holistic.get_state(wid2, memory_engine=svc.memory, write_mode="candidate_b")
    active_cards2 = svc.holistic.eligible_cards(wid2, svc.memory, include_archived=False)
    asm2 = svc.holistic.assemble_context(
        wid2, "周末做点什么好呢？", st2, [], {},
        active_cards=active_cards2, write_mode="candidate_b",
    )
    assert "recent_digest" in asm2["used_sections"]
    assert asm2["context"].count("柚子蛋糕") == 1

    # === 场景 3（同源不同事实）：同一条原话含两件独立事实，第一栏只含其一 -> 动态第④栏去重前者、保留后者 ===
    wid3 = store.create_workspace("p1_same_src", "holistic", holistic_mode="standard")["id"]
    sid3 = store.create_session(wid3, "窗")["id"]
    m_dual = uid()
    dual_text = "昨天去松林街吃了柚子蛋糕，另外我还买了一把新的木吉他准备学指弹。"
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_dual, wid3, sid3, "user", dual_text, at, uid()))
    svc.memory.upsert_holistic_episode(
        wid3, key="ep:dual_cake", content="昨天去松林街吃了柚子蛋糕。",
        verified_quotes=[{"message_id": m_dual, "quote": "昨天去松林街吃了柚子蛋糕"}],
    )
    svc.memory.upsert_holistic_episode(
        wid3, key="ep:dual_guitar", content="买了一把新的木吉他准备学指弹。",
        verified_quotes=[{"message_id": m_dual, "quote": "买了一把新的木吉他准备学指弹"}],
    )
    # 复盘把“柚子蛋糕”写入第①栏（此时原话已复盘，不再出现在跨窗未复盘原话中）
    prep3 = svc.holistic.prepare_review_inputs(wid3, svc.memory)
    st3_ret, _, out3 = svc.holistic.apply_review_output(
        wid3,
        prep3,
        HolisticReviewOutput(
            claims=[
                HolisticClaim(
                    op="add",
                    section="user_model",
                    text="昨天去松林街吃了柚子蛋糕。",
                    quotes=[HolisticQuoteRef(message_id=m_dual, quote="昨天去松林街吃了柚子蛋糕")],
                )
            ]
        ),
        memory_engine=svc.memory,
        write_mode="candidate_b",
    )
    assert out3 == "applied"
    # apply_review_output 返回应反映当前 write_mode=candidate_b 的候选视图，同时区分 storage_view
    assert st3_ret["view_mode"] == "candidate_b_dynamic"
    assert st3_ret["storage_view"]["recent_digest"] == ""
    assert "木吉他" in st3_ret["recent_digest"]
    assert "柚子蛋糕" not in st3_ret["recent_digest"]

    # 存储视图（默认 standard）与候选视图明确区分
    st3_storage = svc.holistic.get_state(wid3)
    assert st3_storage["view_mode"] == "storage"
    assert st3_storage["recent_digest"] == ""

    # UI 接口 GET /api/workspaces/{wid}/holistic 与当前配置一致（默认 standard 为 storage 视图）
    resp_std = client.get(f"/api/workspaces/{wid3}/holistic")
    assert resp_std.status_code == 200
    body_std = resp_std.json()
    assert body_std["view_mode"] == "storage"
    assert body_std["recent_digest"] == ""

    # 若运行配置切为 candidate_b，则 GET /holistic 与实际对话使用一致
    orig_snapshot = app.state.settings.snapshot
    app.state.settings.snapshot = lambda: {**orig_snapshot(), "holistic_write_mode": "candidate_b"}
    try:
        resp_b = client.get(f"/api/workspaces/{wid3}/holistic")
        assert resp_b.status_code == 200
        body_b = resp_b.json()
        assert body_b["view_mode"] == "candidate_b_dynamic"
        assert "木吉他" in body_b["recent_digest"]
        assert body_b["storage_view"]["recent_digest"] == ""
    finally:
        app.state.settings.snapshot = orig_snapshot
