"""v0.7.2 小样准入第二批回归测试（B1 撤回自动回指收窄与抽取权限同步、B2 澄清回合跳过全部查档路径；0 付费调用）。"""
from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest

from yuyi.config import Settings
from yuyi.models import Candidate, ChatInput
from yuyi.provider import Provider
from yuyi.service import ChatService
from yuyi.store import Store, uid

X_TEXT = "上次我在青石码头迷路差点误了末班船，现在想起还挺狼狈。"
X2_TEXT = "后来又去青石码头看了一场特别美的日落。"
Y_TEXT = "最近我在自学尤克里里，昨天终于学会了第一首歌。"


def _make_transport(
    captured: list[dict],
    *,
    forced_extract_payload=None,
    force_lookup_queries: list[str] | None = None,
    fail_reply_once: list[bool] | None = None,
):
    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        msgs = body.get("messages") or []
        sys_prompt = str(msgs[0].get("content") or "") if msgs else ""
        is_extract = "open_loops" in sys_prompt and "memories" in sys_prompt
        is_stance = "stances" in sys_prompt and "余忆本轮回复" in sys_prompt
        is_review = "unchanged" in sys_prompt and "retract_claim_ids" in sys_prompt
        is_lookup = "need_lookup" in sys_prompt and "queries" in sys_prompt
        stage = (
            "extract" if is_extract else
            "stance" if is_stance else
            "review" if is_review else
            "holistic_lookup" if is_lookup else
            "reply"
        )
        captured.append({"stage": stage, "body": body})

        if is_extract:
            payload = forced_extract_payload(body) if callable(forced_extract_payload) else (forced_extract_payload or {"memories": [], "open_loops": []})
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps(payload, ensure_ascii=False)}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}})
        if is_stance:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"stances": []})}}], "usage": {"prompt_tokens": 10, "completion_tokens": 5}})
        if is_review:
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"unchanged": True})}}], "usage": {"prompt_tokens": 20, "completion_tokens": 5}})
        if is_lookup:
            q_list = list(force_lookup_queries or ["青石码头"])
            return httpx.Response(200, json={"choices": [{"message": {"content": json.dumps({"need_lookup": True, "queries": q_list, "reason": "核实"}, ensure_ascii=False)}}], "usage": {"prompt_tokens": 15, "completion_tokens": 10}})
        if fail_reply_once and fail_reply_once[0]:
            fail_reply_once[0] = False
            return httpx.Response(500, json={"error": {"message": "injected upstream 500"}})
        return httpx.Response(200, json={"choices": [{"message": {"content": "好的，明白了。"}}], "usage": {"prompt_tokens": 20, "completion_tokens": 10}})

    return httpx.MockTransport(_handler)


def _cfg(settings: Settings, mode: str) -> dict:
    return {
        **settings.snapshot(),
        "provider": "api",
        "base_url": "https://mock.local/v1",
        "model": "mock-model",
        "api_key": "mock-key",
        "embedding_model": "",
        "holistic_write_mode": mode,
        "sync_holistic_review": True,
    }


def _seed_xy(svc: ChatService, wid: str, sid: str, cfg: dict) -> tuple[str, str, str, str]:
    svc.chat(wid, sid, ChatInput(content=X_TEXT, request_id=uid()), config_override=cfg)
    svc.chat(wid, sid, ChatInput(content=Y_TEXT, request_id=uid()), config_override=cfg)
    users = svc.store.rows("SELECT id, content, request_id FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC", (wid,))
    x_id, y_id = users[0]["id"], users[1]["id"]
    x_card_ids, _ = svc.memory.ingest(
        wid, x_id,
        [Candidate(kind="episode", key="ep:dock", content="上次在青石码头迷路差点误了末班船", evidence_quote="青石码头迷路差点误了末班船")],
        auto_confirm=True,
    )
    y_card_ids, _ = svc.memory.ingest(
        wid, y_id,
        [Candidate(kind="episode", key="ep:ukulele", content="最近在自学尤克里里并学会第一首歌", evidence_quote="自学尤克里里，昨天终于学会了第一首歌")],
        auto_confirm=True,
    )
    return x_id, y_id, x_card_ids[0], y_card_ids[0]


# ---------------------------------------------------------------------------
# B1: 引号命名/“不要再记”不误删 Y；否定“我没有让你…”0 排除；未识别修饰语不回退删 Y；抽取受同控制决策约束
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize("cmd", ["别再用“青石码头”那段经历。", "不要再记青石码头那段经历了。"])
def test_b1_quoted_and_dont_remember_named_withdrawal_excludes_only_x_keeps_y(tmp_path: Path, mode: str, cmd: str):
    """引号包裹命名目标与“不要再记青石码头那段经历了”均须只排除 X 及配对回复、保留 Y 且当轮零泄露 X。"""
    store = Store(tmp_path / f"b1_named_{mode}.sqlite3")
    settings = Settings(tmp_path)
    captured: list[dict] = []
    svc = ChatService(store, Provider(settings, store, transport=_make_transport(captured)), settings)
    wid = store.create_workspace("b1_named", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = _cfg(settings, mode)

    x_id, y_id, x_card, y_card = _seed_xy(svc, wid, sid, cfg)
    all_before = store.rows("SELECT id, request_id FROM messages WHERE workspace_id=? ORDER BY rowid ASC", (wid,))
    x_req = next(m["request_id"] for m in all_before if m["id"] == x_id)
    x_pair = {m["id"] for m in all_before if m["request_id"] == x_req}
    y_req = next(m["request_id"] for m in all_before if m["id"] == y_id)
    y_pair = {m["id"] for m in all_before if m["request_id"] == y_req}

    captured.clear()
    svc.chat(wid, sid, ChatInput(content=cmd, request_id=uid()), config_override=cfg)

    excl = svc.holistic.excluded_message_ids_with_paired(wid)
    assert x_pair.issubset(excl), f"{cmd!r} ({mode}) 应排除 X 及配对回复，实际 excl={excl}"
    assert y_pair.isdisjoint(excl), f"{cmd!r} ({mode}) 绝不可误排 Y，实际 excl={excl}"
    assert svc.memory.get(wid, x_card)["status"] == "retracted"
    assert svc.memory.get(wid, y_card)["status"] == "active"
    for req in captured:
        assert "迷路差点误了末班船" not in json.dumps(req["body"], ensure_ascii=False)


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize(
    "utterance",
    [
        "我没有让你把刚才那段经历删掉。",
        "我没叫你把刚才那段经历撤回。",
        "不是让你把刚才那段经历删掉。",
    ],
)
def test_b1_denial_framing_never_excludes_or_retracts(tmp_path: Path, mode: str, utterance: str):
    """否定转述（如“我没有让你把刚才那段经历删掉。”）在三模式下均须 0 排除、0 撤卡。"""
    store = Store(tmp_path / f"b1_deny_{mode}.sqlite3")
    settings = Settings(tmp_path)
    captured: list[dict] = []
    svc = ChatService(store, Provider(settings, store, transport=_make_transport(captured)), settings)
    wid = store.create_workspace("b1_deny", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = _cfg(settings, mode)

    _, _, x_card, y_card = _seed_xy(svc, wid, sid, cfg)
    svc.chat(wid, sid, ChatInput(content=utterance, request_id=uid()), config_override=cfg)
    assert svc.holistic.excluded_message_ids_with_paired(wid) == set()
    assert svc.memory.get(wid, x_card)["status"] == "active"
    assert svc.memory.get(wid, y_card)["status"] == "active"


@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
@pytest.mark.parametrize(
    "ambiguous_cmd",
    [
        "不要再把上次和朋友聊起的那段经历留着了。",
        "别再用上次和朋友聊起的那段经历。",
        "别再用“青石码头”迷路那段经历。",
    ],
)
def test_b1_unresolved_modifier_never_falls_back_to_deleting_recent_turn_y(tmp_path: Path, mode: str, ambiguous_cmd: str):
    """存在未解析修饰语时，不得把“未识别出名称”当成“只撤上一条 Y”，应进入澄清、0 永久排除。"""
    store = Store(tmp_path / f"b1_unres_{mode}.sqlite3")
    settings = Settings(tmp_path)
    captured: list[dict] = []
    svc = ChatService(store, Provider(settings, store, transport=_make_transport(captured)), settings)
    wid = store.create_workspace("b1_unres", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = _cfg(settings, mode)

    _, y_id, x_card, y_card = _seed_xy(svc, wid, sid, cfg)
    res = svc.chat(wid, sid, ChatInput(content=ambiguous_cmd, request_id=uid()), config_override=cfg)
    excl = svc.holistic.excluded_message_ids_with_paired(wid)
    assert y_id not in excl, f"{ambiguous_cmd!r} ({mode}) 绝不可默认回退删掉最近一轮 Y！"
    assert excl == set()
    assert svc.memory.get(wid, x_card)["status"] == "active"
    assert svc.memory.get(wid, y_card)["status"] == "active"
    assert res["debug"]["holistic"]["local_withdrawal_executed"] is False


def test_b1_model_extract_cannot_retract_cards_without_local_control_authorization_while_correction_still_works(tmp_path: Path):
    """standard 模式下模型抽取若在否定句或普通闲聊中返回 operation=retract，必须被本地控制决定拦截；真实改口仍可 supersede。"""
    store = Store(tmp_path / "b1_extract_guard.sqlite3")
    settings = Settings(tmp_path)
    captured: list[dict] = []
    target_box = {"card_id": "", "op": "retract", "content": "", "quote": ""}

    def _dynamic_extract(body: dict) -> dict:
        if not target_box["card_id"]:
            return {"memories": [], "open_loops": []}
        return {
            "memories": [{
                "kind": "episode",
                "key": "ep:dock",
                "content": target_box["content"] or "撤回青石码头",
                "evidence_quote": target_box["quote"],
                "operation": target_box["op"],
                "target_id": target_box["card_id"],
                "importance": 0.7,
                "confidence": 1.0,
            }],
            "open_loops": [],
        }

    svc = ChatService(store, Provider(settings, store, transport=_make_transport(captured, forced_extract_payload=_dynamic_extract)), settings)
    wid = store.create_workspace("b1_ext", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    cfg = _cfg(settings, "standard")

    x_id, y_id, x_card, y_card = _seed_xy(svc, wid, sid, cfg)

    # 1) 否定句“请不要把刚才那段经历删掉。” + 模型故意返回 operation=retract 指向 X 卡 -> 必须拦截，X 仍 active
    neg_sent = "请不要把刚才那段经历删掉。"
    target_box.update(card_id=x_card, op="retract", content="撤回青石码头", quote=neg_sent)
    res_neg = svc.chat(wid, sid, ChatInput(content=neg_sent, request_id=uid()), config_override=cfg)
    assert svc.memory.get(wid, x_card)["status"] == "active"
    assert svc.holistic.excluded_message_ids_with_paired(wid) == set()
    assert res_neg["debug"]["warnings"]

    # 2) 普通闲聊中模型幻觉返回 operation=retract -> 同样拦截，Y 仍 active
    casual_sent = "今天窗外阳光挺好的。"
    target_box.update(card_id=y_card, op="retract", content="撤回尤克里里", quote=casual_sent)
    svc.chat(wid, sid, ChatInput(content=casual_sent, request_id=uid()), config_override=cfg)
    assert svc.memory.get(wid, y_card)["status"] == "active"

    # 3) 真实事实更正（operation=correct）仍正常工作
    corr_sent = "你记错了，其实我现在改练吉他了，不练尤克里里了。"
    target_box.update(card_id=y_card, op="correct", content="用户改练吉他，不再练尤克里里", quote=corr_sent)
    svc.chat(wid, sid, ChatInput(content=corr_sent, request_id=uid()), config_override=cfg)
    assert svc.memory.get(wid, y_card)["status"] == "superseded"
    assert any("吉他" in c["content"] and c["status"] == "active" for c in svc.memory.list(wid))


# ---------------------------------------------------------------------------
# B2: 等待澄清时跳过全部查档路径（外窗有已整理历史时，零 holistic_lookup/工具/向量，零旧事实泄露）
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("mode", ["standard", "candidate_a", "candidate_b"])
def test_b2_clarification_turn_skips_all_lookup_paths_with_older_reviewed_history(tmp_path: Path, mode: str):
    """外窗已有已整理历史时，多命中澄清回合不得发任何 holistic_lookup/工具/向量请求，实际回复输入零两条旧事实；后续明确选择只排目标。"""
    store = Store(tmp_path / f"b2_clarify_{mode}.sqlite3")
    settings = Settings(tmp_path)
    captured: list[dict] = []
    prov = Provider(settings, store, transport=_make_transport(captured, force_lookup_queries=["青石码头"]))
    svc = ChatService(store, prov, settings)
    wid = store.create_workspace("b2_clarify", "holistic")["id"]
    cfg = _cfg(settings, mode)

    # 1. 窗口一说 Y，执行一次手动复盘返回 unchanged，使外窗存在已整理历史
    sid1 = store.create_session(wid, "窗口一")["id"]
    svc.chat(wid, sid1, ChatInput(content=Y_TEXT, request_id=uid()), config_override=cfg)
    _, _, rev_o = svc.holistic.review_with_outcome(wid, uid(), prov, svc.memory, cfg, reason="manual")
    assert rev_o == "applied"

    # 2. 新窗口说 X（末班船），再说 X2（日落），最后说“别再用青石码头那段经历。”
    sid2 = store.create_session(wid, "窗口二")["id"]
    svc.chat(wid, sid2, ChatInput(content=X_TEXT, request_id=uid()), config_override=cfg)
    svc.chat(wid, sid2, ChatInput(content=X2_TEXT, request_id=uid()), config_override=cfg)

    users = store.rows("SELECT id, content, request_id FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC", (wid,))
    y_id, x_id, x2_id = users[0]["id"], users[1]["id"], users[2]["id"]
    all_before = store.rows("SELECT id, request_id FROM messages WHERE workspace_id=? ORDER BY rowid ASC", (wid,))
    x_req = next(m["request_id"] for m in all_before if m["id"] == x_id)
    x_pair = {m["id"] for m in all_before if m["request_id"] == x_req}
    x2_req = next(m["request_id"] for m in all_before if m["id"] == x2_id)
    x2_pair = {m["id"] for m in all_before if m["request_id"] == x2_req}

    captured.clear()
    res = svc.chat(wid, sid2, ChatInput(content="别再用青石码头那段经历。", request_id=uid()), config_override=cfg)

    # 澄清回合必须：0 永久排除、0 holistic_lookup/工具请求、实际回复请求不含“末班船”与“特别美的日落”
    assert svc.holistic.excluded_message_ids_with_paired(wid) == set()
    assert res["debug"]["holistic"]["withdrawal_resolution"] == "ambiguous"
    assert res["debug"]["holistic"]["local_withdrawal_executed"] is False
    assert res["debug"]["holistic"]["lookup"]["mode"] == "skipped"
    stages_sent = [r["stage"] for r in captured]
    assert "holistic_lookup" not in stages_sent, f"澄清回合不应调用备用检索 holistic_lookup：{stages_sent}"
    assert stages_sent == ["reply"], f"澄清回合只应发一次无工具回复请求，实际={stages_sent}"
    reply_body = captured[0]["body"]
    assert "tools" not in reply_body
    reply_blob = json.dumps(reply_body, ensure_ascii=False)
    assert "末班船" not in reply_blob, "澄清回合回复输入泄露了第一条旧事实（末班船）"
    assert "特别美的日落" not in reply_blob, "澄清回合回复输入泄露了第二条旧事实（日落）"

    # 3. 后续用户明确指向“末班船那段经历” -> 只排除 X 及配对回复，保留 X2（日落）与 Y（尤克里里）
    captured.clear()
    res2 = svc.chat(wid, sid2, ChatInput(content="别再用末班船那段经历。", request_id=uid()), config_override=cfg)
    assert res2["debug"]["holistic"]["local_withdrawal_executed"] is True
    excl_after = svc.holistic.excluded_message_ids_with_paired(wid)
    assert x_pair.issubset(excl_after)
    assert x2_pair.isdisjoint(excl_after)
    assert y_id not in excl_after
    assert svc.holistic.controlled_search(wid, svc.memory, ["末班船"]) == []
    assert any("日落" in h["content"] for h in svc.holistic.controlled_search(wid, svc.memory, ["日落"]))
    assert any("尤克里里" in h["content"] for h in svc.holistic.controlled_search(wid, svc.memory, ["尤克里里"]))
