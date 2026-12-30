"""v0.7.0 候选 A（移走普通轮前台抽卡与立场抽取 + 后台成对问答分段与持久化待续尾段）回归测试（零付费调用）。"""
from __future__ import annotations

import json
from pathlib import Path
import httpx

from yuyi.config import Settings
from yuyi.holistic import HolisticEngine, MAX_PENDING_TAIL_MESSAGES
from yuyi.memory import MemoryEngine
from yuyi.models import (
    ChatInput,
    HolisticClaim,
    HolisticEpisodeProposal,
    HolisticQuoteRef,
    HolisticReviewOutput,
)
from yuyi.provider import Provider, ProviderError
from yuyi.service import ChatService
from yuyi.store import Store, uid


def _make_mock_api_transport(call_log: list[dict]):
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        body = json.loads(request.content.decode("utf-8"))
        if path.endswith("/embeddings"):
            call_log.append({"endpoint": "embeddings", "inputs": body.get("input")})
            vecs = [[0.1, 0.2, 0.3, 0.4] for _ in (body.get("input") or [])]
            return httpx.Response(200, json={"data": [{"embedding": v, "index": i} for i, v in enumerate(vecs)]})
        sys_msg = (body.get("messages") or [{}])[0].get("content", "")
        if "候选记忆" in sys_msg:
            call_log.append({"endpoint": "extract"})
            content = json.dumps({"memories": [], "open_loops": []}, ensure_ascii=False)
        elif "余忆自身观点" in sys_msg:
            call_log.append({"endpoint": "stance"})
            content = json.dumps({"stances": []}, ensure_ascii=False)
        elif "定期复盘整理模块" in sys_msg:
            call_log.append({"endpoint": "holistic_review"})
            content = json.dumps({"unchanged": True, "claims": [], "episodes": []}, ensure_ascii=False)
        else:
            call_log.append({"endpoint": "reply"})
            content = "我觉得今天微风正好，挺适合散步透气，这个节奏我很喜欢。"
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"role": "assistant", "content": content}}],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            },
        )

    return httpx.MockTransport(handler)


def test_normal_turn_front_path_slimming_and_no_stance_checkpoint(tmp_path: Path):
    """验证普通轮：standard 跑 extract+stance，no_stance 仅关 stance，candidate_a 仅 1 次前台生成且照常触发复盘计数。"""
    results = {}
    for mode in ("standard", "no_stance", "candidate_a"):
        d = tmp_path / mode
        d.mkdir()
        call_log: list[dict] = []
        store = Store(d / "test.sqlite3")
        settings = Settings(d)
        provider = Provider(settings, store, transport=_make_mock_api_transport(call_log))
        svc = ChatService(store, provider, settings)
        wid = store.create_workspace(mode, "holistic")["id"]
        sid = store.create_session(wid, "测试")["id"]
        cfg = {
            **settings.snapshot(),
            "provider": "api",
            "api_key": "test-key",
            "model": "mock-model",
            "embedding_model": "mock-emb",
            "holistic_write_mode": mode,
            "sync_holistic_review": True,
        }
        res = svc.chat(wid, sid, ChatInput(content="今天傍晚在河边散步吹风，心情挺放松的。", request_id=uid()), config_override=cfg)
        st = svc.holistic.get_state(wid)
        results[mode] = {
            "endpoints": [c["endpoint"] for c in call_log],
            "turns_since_review": st["turns_since_review"],
            "holistic_dbg": res["debug"]["holistic"],
        }

    # standard: extract + reply + stance
    assert "extract" in results["standard"]["endpoints"]
    assert "stance" in results["standard"]["endpoints"]
    assert results["standard"]["endpoints"].count("reply") == 1

    # no_stance: 保持 extract，仅关闭 stance
    assert "extract" in results["no_stance"]["endpoints"]
    assert "stance" not in results["no_stance"]["endpoints"]

    # candidate_a: 普通轮 1 次前台 reply，0 extract，0 stance，0 embeddings，且照常累加 turns_since_review（不滥用 skip_extract）
    assert results["candidate_a"]["endpoints"] == ["reply"]
    assert results["candidate_a"]["turns_since_review"] == 1
    assert results["candidate_a"]["holistic_dbg"]["foreground_extract_ran"] is False
    assert results["candidate_a"]["holistic_dbg"]["stance_extract_enabled"] is False
    assert results["candidate_a"]["holistic_dbg"]["immediate_correction_triggered"] is False


def test_immediate_coffee_revision_visible_in_new_window_immediately(tmp_path: Path):
    """单测 Codex 要求：“我现在不喝咖啡了”后马上另开窗口问早餐，旧结论不得继续生效，修订跨窗口立即可见。"""
    store = Store(tmp_path / "coffee.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("cand_a_coffee", "holistic")["id"]
    sid1 = store.create_session(wid, "窗口一")["id"]
    cfg = {
        **settings.snapshot(),
        "provider": "demo",
        "embedding_model": "",
        "holistic_write_mode": "candidate_a",
    }

    # 先聊喜欢喝咖啡并完成一次整理（形成旧卡片 + 旧整体认识）
    svc.chat(wid, sid1, ChatInput(content="我平时早上最喜欢喝一杯浅烘手冲咖啡。", request_id=uid()), config_override=cfg)
    svc.holistic.review(wid, uid(), provider, svc.memory, cfg, reason="manual")
    cards_before = [c for c in svc.memory.list(wid) if c["status"] == "active"]
    assert any("咖啡" in c["content"] for c in cards_before)

    # 仅测试“改口后、后台复盘尚未完成前”立刻开新窗口，与“复盘完成后”两种时刻：
    # 1) 发送自然语言改口：必须触发即时纠错路径，立即把旧咖啡卡标 superseded
    rev_res = svc.chat(wid, sid1, ChatInput(content="我现在不喝咖啡了。", request_id=uid()), config_override=cfg)
    assert rev_res["debug"]["holistic"]["immediate_correction_triggered"] is True
    all_cards = svc.memory.list(wid)
    assert any(c["status"] == "superseded" and "手冲咖啡" in c["content"] for c in all_cards)
    assert any(c["status"] == "active" and "不喝咖啡" in c["content"] for c in all_cards)

    # 2) 马上另开新窗口问早餐
    sid2 = store.create_session(wid, "窗口二")["id"]
    captured: list[list[dict]] = []
    probe_res = svc.chat(
        wid,
        sid2,
        ChatInput(content="明天早餐配点什么喝的比较好？", request_id=uid()),
        config_override={**cfg, "_capture_prompt_messages": captured},
    )
    ctx = probe_res["debug"]["memory_context"]
    prompt_blob = "\n".join(m["content"] for m in captured[-1])
    assert "不喝咖啡" in ctx or "不喝咖啡" in prompt_blob
    assert "最喜欢喝一杯浅烘手冲咖啡" not in ctx


def test_natural_withdrawal_invalidates_late_background_review(tmp_path: Path):
    """单测 Codex 要求：“别再用那段经历”之后，之前启动的后台旧复盘任务迟到提交必须作废（discarded_stale）。"""
    store = Store(tmp_path / "withdraw.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("cand_a_withdraw", "holistic")["id"]
    sid = store.create_session(wid, "聊天")["id"]
    cfg = {
        **settings.snapshot(),
        "provider": "demo",
        "embedding_model": "",
        "holistic_write_mode": "candidate_a",
    }

    svc.chat(wid, sid, ChatInput(content="上次我在青石码头迷路差点误了末班船，现在想起还挺狼狈。", request_id=uid()), config_override=cfg)
    # 模拟后台旧复盘在用户撤回前拿走了快照 prepared
    prepared_old = svc.holistic.prepare_review_inputs(wid, svc.memory)
    assert prepared_old is not None
    old_msg = [m for m in prepared_old["target_msgs"] if m["role"] == "user"][0]
    late_output = HolisticReviewOutput(
        claims=[
            HolisticClaim(
                op="add",
                section="user_model",
                text="用户曾在青石码头迷路差点误了末班船。",
                quotes=[HolisticQuoteRef(message_id=old_msg["id"], quote="青石码头迷路差点误了末班船")],
            )
        ],
    )

    # 此时用户说“别再用那段经历”
    w_res = svc.chat(wid, sid, ChatInput(content="别再用那段经历，以后别记着了。", request_id=uid()), config_override=cfg)
    assert w_res["debug"]["holistic"]["immediate_correction_triggered"] is True

    # 迟到的后台旧任务现在回来提交：必须被守卫判作 discarded_stale，绝不可写回旧经历
    _, _, outcome = svc.holistic.apply_review_output(
        wid, prepared_old, late_output, reason="turn_interval", check_guard=True,
        memory_engine=svc.memory, write_mode="candidate_a",
    )
    assert outcome == "discarded_stale"
    st = svc.holistic.get_state(wid)
    assert all("青石码头" not in c["text"] for c in st["claims"])


def test_paired_qa_segmentation_boardgame_and_ongoing_application(tmp_path: Path):
    """验证成对问答分段：三国杀两连问合为 1 条经历、晚饭切题留作待续尾段；助手回复不能作用户偏好证据；申请聊完不判现实结束。"""
    store = Store(tmp_path / "seg.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    cfg = {**settings.snapshot(), "provider": "demo", "embedding_model": "", "holistic_write_mode": "candidate_a"}

    # 场景 1：三国杀两连问 + 晚饭切题
    wid1 = store.create_workspace("sgs", "holistic")["id"]
    sid1 = store.create_session(wid1, "三国杀")["id"]
    r1 = svc.replay_fixed_turn(
        wid1, sid1,
        "最近我自己开始学玩三国杀，问你一下，“无中生有”这张锦囊牌具体有什么作用？",
        "无中生有是回合内直接从牌堆摸两张牌，属于纯过牌收益。",
        uid(), cfg,
    )
    r2 = svc.replay_fixed_turn(
        wid1, sid1,
        "那“顺手牵羊”呢？我老记混它的距离限制。",
        "顺手牵羊只能对距离为 1 的角色用，可以拿走对方一张牌。",
        uid(), cfg,
    )
    r3 = svc.replay_fixed_turn(
        wid1, sid1,
        "懂了！先不聊牌了，今晚突然想吃番茄牛腩拌面。",
        "番茄牛腩拌面挺香的，热乎乎吃着舒服。",
        uid(), cfg,
    )
    # 触发一次常规 turn_interval 复盘
    st1, _, out1 = svc.holistic.review_with_outcome(wid1, uid(), provider, svc.memory, cfg, reason="turn_interval")
    assert out1 == "applied"
    eps1 = [c for c in svc.memory.list(wid1) if c["kind"] == "episode" and c["status"] == "active"]
    # 三国杀两问合并为 1 条完整经历卡，且包含两条用户原话来源
    assert len(eps1) == 1
    srcs = store.rows("SELECT message_id FROM memory_sources WHERE memory_id=?", (eps1[0]["id"],))
    assert {s["message_id"] for s in srcs} == {r1["user_message_id"], r2["user_message_id"]}
    # 晚饭切题的那一对问答（user+assistant）被持久化保留为 pending_tail_message_ids
    assert st1["pending_tail_message_ids"] == [r3["user_message_id"], r3["assistant_message_id"]]

    # 助手回复绝不能作为 episode / user_model 的用户偏好证据
    prep_bad = svc.holistic.prepare_review_inputs(wid1, svc.memory)
    bad_out = HolisticReviewOutput(
        episodes=[
            HolisticEpisodeProposal(
                key="bad_asst_ep",
                content="助手说了顺手牵羊",
                quotes=[HolisticQuoteRef(message_id=r3["assistant_message_id"], quote="番茄牛腩拌面挺香的")],
            )
        ],
    )
    _, bad_w, bad_outcome = svc.holistic.apply_review_output(
        wid1, prep_bad, bad_out, reason="auto", memory_engine=svc.memory, write_mode="candidate_a",
    )
    assert bad_outcome == "rejected"
    assert any("助手来源" in w or "拦截" in w for w in bad_w)

    # 场景 2：等待申请（聊天片段结束 != 现实申请结束）
    wid2 = store.create_workspace("app", "holistic")["id"]
    sid2 = store.create_session(wid2, "申请")["id"]
    svc.replay_fixed_turn(
        wid2, sid2,
        "今天终于把青岚交流项目的申请材料全部提交了，官网说大概要等一两个月才出结果。",
        "交上去就先松口气，等结果期间先正常过日子。",
        uid(), cfg,
    )
    svc.replay_fixed_turn(
        wid2, sid2,
        "嗯，交完以后心里踏实多了，先去煮杯热可可歇会儿。",
        "好好歇一晚。",
        uid(), cfg,
    )
    svc.holistic.review_with_outcome(wid2, uid(), provider, svc.memory, cfg, reason="history_end")
    eps2 = [c for c in svc.memory.list(wid2) if c["kind"] == "episode" and c["status"] == "active"]
    assert len(eps2) == 1
    assert "仍在等待结果" in eps2[0]["content"]
    assert "已经通过" not in eps2[0]["content"]


def test_pending_tail_restart_oversized_40_41_split_failure_and_retry_idempotency(tmp_path: Path):
    """验证短聊离开、跨窗、重启恢复、超长尾段封顶、第 40/41 条跨批成对问答、失败不丢尾段、重试不重复强化。"""
    db_path = tmp_path / "lifecycle_edge.sqlite3"
    store = Store(db_path)
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    cfg = {**settings.snapshot(), "provider": "demo", "embedding_model": "", "holistic_write_mode": "candidate_a"}

    # 1) 短聊离开 + 跨窗可见
    wid_short = store.create_workspace("short", "holistic")["id"]
    sid_s1 = store.create_session(wid_short, "短聊")["id"]
    svc.chat(wid_short, sid_s1, ChatInput(content="我刚买了一台胶片相机打算周末拍街景。", request_id=uid()), config_override=cfg)
    assert svc.holistic.get_state(wid_short)["turns_since_review"] == 1
    sid_s2 = store.create_session(wid_short, "跨窗")["id"]
    r_cross = svc.chat(wid_short, sid_s2, ChatInput(content="周末准备出门逛逛。", request_id=uid()), config_override=cfg)
    assert "胶片相机" in r_cross["debug"]["memory_context"]

    # 2) 待续尾段持久化 + 重启 SQLite 恢复 + 失败不丢尾段 + 手动整理清尾段
    wid_tail = store.create_workspace("tail_restart", "holistic")["id"]
    sid_t = store.create_session(wid_tail, "多话题")["id"]
    svc.replay_fixed_turn(wid_tail, sid_t, "我学三国杀，无中生有什么用？", "摸两张牌。", uid(), cfg)
    svc.replay_fixed_turn(wid_tail, sid_t, "那顺手牵羊的距离呢？", "距离为 1。", uid(), cfg)
    r_dinner = svc.replay_fixed_turn(wid_tail, sid_t, "先不聊牌了，今晚想吃番茄牛腩拌面。", "番茄牛腩面不错。", uid(), cfg)
    st_before_restart, _, _ = svc.holistic.review_with_outcome(wid_tail, uid(), provider, svc.memory, cfg, reason="turn_interval")
    expected_tail = [r_dinner["user_message_id"], r_dinner["assistant_message_id"]]
    assert st_before_restart["pending_tail_message_ids"] == expected_tail
    saved_rowid = st_before_restart["last_reviewed_msg_rowid"]

    # 模拟进程重启：重新打开 SQLite Store 与 HolisticEngine
    store_restarted = Store(db_path)
    holistic_restarted = HolisticEngine(store_restarted)
    mem_restarted = MemoryEngine(store_restarted)
    st_after_restart = holistic_restarted.get_state(wid_tail)
    assert st_after_restart["pending_tail_message_ids"] == expected_tail
    assert st_after_restart["last_reviewed_msg_rowid"] == saved_rowid

    # 模拟失败复盘（假引文导致 rejected）：游标与 pending_tail 必须原样保留、绝不跳过
    prep_fail = holistic_restarted.prepare_review_inputs(wid_tail, mem_restarted)
    assert all(mid in {m["id"] for m in prep_fail["target_msgs"]} for mid in expected_tail)
    fake_fail = HolisticReviewOutput(
        claims=[HolisticClaim(op="add", section="user_model", text="瞎编", quotes=[HolisticQuoteRef(message_id="nope", quote="不存在")])],
    )
    st_failed, _, fail_outcome = holistic_restarted.apply_review_output(
        wid_tail, prep_fail, fake_fail, reason="auto", memory_engine=mem_restarted, write_mode="candidate_a",
    )
    assert fail_outcome == "rejected"
    assert st_failed["pending_tail_message_ids"] == expected_tail
    assert st_failed["last_reviewed_msg_rowid"] == saved_rowid

    # 显式手动整理（manual）：清完待续尾段，且重复提交同一经历卡不重复强化
    st_done, _, ok_out = holistic_restarted.review_with_outcome(wid_tail, uid(), provider, mem_restarted, cfg, reason="manual")
    assert ok_out == "applied"
    assert st_done["pending_tail_message_ids"] == []
    dinner_cards = [c for c in mem_restarted.list(wid_tail) if "番茄牛腩拌面" in c["content"]]
    assert len(dinner_cards) == 1
    strength_before = dinner_cards[0]["strength"]
    half_life_before = dinner_cards[0]["half_life_days"]
    # 幂等重试 upsert_holistic_episode：强度与半衰期不得被重复拉高
    mem_restarted.upsert_holistic_episode(
        wid_tail,
        key=dinner_cards[0]["memory_key"],
        content=dinner_cards[0]["content"],
        verified_quotes=[{"message_id": r_dinner["user_message_id"], "quote": "先不聊牌了，今晚想吃番茄牛腩拌面。"}],
    )
    dinner_after = mem_restarted.get(wid_tail, dinner_cards[0]["id"])
    assert dinner_after["strength"] == strength_before
    assert dinner_after["half_life_days"] == half_life_before

    # 3) 超长尾段保护（> MAX_PENDING_TAIL_MESSAGES 绝不静默丢弃前部，拒绝提交后补查每一对问答的后续归宿）
    wid_big = store_restarted.create_workspace("oversized_tail", "holistic")["id"]
    sid_big = store_restarted.create_session(wid_big, "超长尾")["id"]
    big_pairs = []
    big_msgs = []
    for i in range(8):  # 16 条消息
        req = uid()
        um, am = uid(), uid()
        at = store_restarted.now(wid_big)
        with store_restarted.connect() as db:
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (um, wid_big, sid_big, "user", f"连续讨论第 {i} 轮细节。", at, req))
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (am, wid_big, sid_big, "assistant", f"收到第 {i} 轮。", at, req))
        big_pairs.append((um, am))
        big_msgs.extend([um, am])
    prep_big = holistic_restarted.prepare_review_inputs(wid_big, mem_restarted)
    all_tail_out = HolisticReviewOutput(pending_tail_message_ids=big_msgs)
    st_big, big_w, big_outcome = holistic_restarted.apply_review_output(
        wid_big, prep_big, all_tail_out, reason="turn_interval", memory_engine=mem_restarted, write_mode="candidate_a",
    )
    assert big_outcome == "rejected"
    assert st_big["last_reviewed_msg_rowid"] == 0
    assert st_big["pending_messages"] == 16
    assert any("超出单批上限" in w for w in big_w)
    # 前 3 对明确整理出经历卡，后 5 对（10 条 == MAX_PENDING_TAIL_MESSAGES）留作待续尾段，最后收尾全部 8 对都有归宿
    prep_big2 = holistic_restarted.prepare_review_inputs(wid_big, mem_restarted)
    assert [m["id"] for m in prep_big2["target_msgs"]] == big_msgs
    front_ids = [mid for p in big_pairs[:3] for mid in p]
    tail_ids = [mid for p in big_pairs[3:] for mid in p]
    st_big2, _, out_big2 = holistic_restarted.apply_review_output(
        wid_big, prep_big2,
        HolisticReviewOutput(
            episodes=[
                HolisticEpisodeProposal(
                    key="ep:big_front", event_id="ev:big_front", content="前 3 轮细节讨论。",
                    message_ids=front_ids,
                    quotes=[HolisticQuoteRef(message_id=p[0], quote=f"连续讨论第 {idx} 轮细节。") for idx, p in enumerate(big_pairs[:3])],
                )
            ],
            pending_tail_message_ids=tail_ids,
        ),
        reason="turn_interval", memory_engine=mem_restarted, write_mode="candidate_a",
    )
    assert out_big2 == "applied"
    assert len(st_big2["pending_tail_message_ids"]) == MAX_PENDING_TAIL_MESSAGES
    assert st_big2["last_reviewed_msg_rowid"] > 0
    prep_big3 = holistic_restarted.prepare_review_inputs(wid_big, mem_restarted)
    assert [m["id"] for m in prep_big3["target_msgs"]] == tail_ids
    st_big3, _, out_big3 = holistic_restarted.apply_review_output(
        wid_big, prep_big3, HolisticReviewOutput(unchanged=True),
        reason="manual", memory_engine=mem_restarted, write_mode="candidate_a",
    )
    assert out_big3 == "applied"
    assert st_big3["pending_tail_message_ids"] == []
    assert st_big3["pending_messages"] == 0

    # 4) 第 40/41 条跨批成对问答不得拆散
    wid_40 = store_restarted.create_workspace("split_40_41", "holistic")["id"]
    sid_40 = store_restarted.create_session(wid_40, "长对话")["id"]
    # 先插入 1 条落单消息 + 21 对完整问答（共 43 条），使第 40 条恰好是 user、第 41 条是其配对 assistant！
    at0 = store_restarted.now(wid_40)
    with store_restarted.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid_40, sid_40, "user", "开场打个招呼。", at0, uid()))
        for i in range(21):
            req = uid()
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid_40, sid_40, "user", f"问题 {i}", at0, req))
            db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (uid(), wid_40, sid_40, "assistant", f"回答 {i}", at0, req))
    prep_batch1 = holistic_restarted.prepare_review_inputs(wid_40, mem_restarted)
    assert prep_batch1["has_more_batches"] is True
    # 第 40 条是 user、第 41 条是其配对 assistant → 第一批必须回退为 39 条，绝不把该对问答拆到两批！
    assert len(prep_batch1["target_msgs"]) == 39
    assert prep_batch1["target_msgs"][-1]["role"] == "assistant"
    # 完成第 1 批后，第 2 批开头就是完整的第 40(user) + 第 41(assistant) 对！
    holistic_restarted.apply_review_output(
        wid_40, prep_batch1, HolisticReviewOutput(unchanged=True),
        reason="turn_interval", memory_engine=mem_restarted, write_mode="candidate_a",
    )
    prep_batch2 = holistic_restarted.prepare_review_inputs(wid_40, mem_restarted)
    assert prep_batch2["target_msgs"][0]["role"] == "user"
    assert prep_batch2["target_msgs"][1]["role"] == "assistant"
    assert prep_batch2["target_msgs"][0]["request_id"] == prep_batch2["target_msgs"][1]["request_id"]
