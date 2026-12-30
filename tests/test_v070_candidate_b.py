"""v0.7.0 候选 B（读取期由有效活跃事件动态生成第④栏 + 停写独立第④栏自由摘要 + 旧空间无损只读保留与回退）回归测试（零付费调用）。"""
from __future__ import annotations

from datetime import datetime, timedelta
from pathlib import Path

from yuyi.config import Settings
from yuyi.models import (
    ChatInput,
    HolisticClaim,
    HolisticEpisodeProposal,
    HolisticQuoteRef,
    HolisticReviewOutput,
)
from yuyi.provider import Provider
from yuyi.service import ChatService
from yuyi.store import Store, uid


def test_candidate_b_stops_writing_recent_digest_and_generates_dynamically_from_active_events(tmp_path: Path):
    """验证候选 B：停写独立 recent_digest claims，读取期按日期与当前相关性从活跃事件动态生成第④栏。"""
    store = Store(tmp_path / "cand_b.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("cand_b", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    origin = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda space_id: (origin + timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()
    cfg = {**settings.snapshot(), "provider": "demo", "embedding_model": "", "holistic_write_mode": "candidate_b"}

    # Day 0: 聊青岚申请 + 路过青砖面馆
    svc.replay_fixed_turn(
        wid, sid,
        "今天提交了青岚交流项目的申请材料，官网说要等一两个月出结果。",
        "交上去就先松口气。",
        uid(), cfg,
    )
    svc.replay_fixed_turn(
        wid, sid,
        "另外下班路过巷口那家青砖面馆买了碗葱油拌面，味道还行。",
        "顺路吃碗热面挺方便。",
        uid(), cfg,
    )
    svc.holistic.review_with_outcome(wid, uid(), provider, svc.memory, cfg, reason="history_end")

    # 1) 数据库中不得写入新的 recent_digest 独立结构化条目
    raw_row = store.one("SELECT recent_digest, claims_json FROM holistic_state WHERE workspace_id=?", (wid,))
    assert raw_row["recent_digest"] == ""
    assert all(c.get("section") != "recent_digest" for c in svc.holistic.get_state(wid)["all_claims"])

    # 即使模型在 candidate_b 下尝试强行输出 recent_digest claim，服务端也会忽略写入
    msg0 = store.rows("SELECT id, content FROM messages WHERE workspace_id=? AND role='user' ORDER BY rowid ASC", (wid,))[0]
    prep = svc.holistic.prepare_review_inputs(wid, svc.memory)
    forced_rd = HolisticReviewOutput(
        claims=[
            HolisticClaim(
                op="add",
                section="recent_digest",
                text="模型擅自写的独立第④栏自由摘要。",
                quotes=[HolisticQuoteRef(message_id=msg0["id"], quote="青岚交流项目的申请材料")],
            )
        ],
    )
    svc.holistic.apply_review_output(wid, prep, forced_rd, reason="auto", memory_engine=svc.memory, write_mode="candidate_b")
    assert all(c.get("section") != "recent_digest" for c in svc.holistic.get_state(wid)["all_claims"])

    # 2) 读取期动态生成第④栏：Day 1 活跃事件均可见，且与当前查询相关性排序
    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=1 WHERE id=?", (wid,))
    svc.memory.maintain(wid)
    st_b = svc.holistic.get_state(wid, memory_engine=svc.memory, write_mode="candidate_b", query="青砖面馆的葱油面怎么样")
    assert st_b["recent_digest_mode"] == "dynamic_events"
    assert "青砖面馆" in st_b["recent_digest"]
    # v0.8.0: 青岚进入「还在跟进的事」，青砖面馆在「最近发生」中按相关性排第一且不重复
    assert "青岚" in st_b["recent_digest"]
    assert st_b["ongoing_threads"] and any("青岚" in t["last_confirmed_fact"] for t in st_b["ongoing_threads"])
    assert st_b["recent_events"] and "青砖面馆" in st_b["recent_events"][0]["content"]
    assert "【还在跟进的事】" in st_b["recent_digest"] and "【最近发生】" in st_b["recent_digest"]

    # 实际对话拼装上下文包含动态第④栏标题，且不重复输出 active_cards_fallback
    sid2 = store.create_session(wid, "新窗")["id"]
    res = svc.chat(wid, sid2, ChatInput(content="晚饭随便聊点什么好？", request_id=uid()), config_override=cfg)
    assert res["debug"]["holistic"]["recent_digest_mode"] == "dynamic_events"
    assert "由有效事件动态生成" in res["debug"]["memory_context"]
    assert "active_cards_fallback" not in res["debug"]["holistic"]["used_sections"]


def test_candidate_b_day90_archive_fades_section4_while_preserving_sections_1_to_3(tmp_path: Path):
    """验证 Day 90 事件归档后：动态第④栏自动清零淡出，第①～③栏保持完整，显式追问仍能翻回归档原话。"""
    store = Store(tmp_path / "cand_b_day90.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("cand_b_90", "holistic")["id"]
    sid = store.create_session(wid, "Day0")["id"]
    origin = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda space_id: (origin + timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()
    cfg = {**settings.snapshot(), "provider": "demo", "embedding_model": "", "holistic_write_mode": "candidate_b"}

    svc.replay_fixed_turn(
        wid, sid,
        "今天下班路过巷口青砖面馆打包了葱油拌面，我平时聊东西很在意推导逻辑与反例。",
        "收到，先记住你重视推导和反例。",
        uid(), cfg,
    )
    svc.holistic.review_with_outcome(wid, uid(), provider, svc.memory, cfg, reason="history_end")

    # Day 1：活跃事件在动态第④栏可见
    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=1 WHERE id=?", (wid,))
    svc.memory.maintain(wid)
    st_d1 = svc.holistic.get_state(wid, memory_engine=svc.memory, write_mode="candidate_b")
    assert "青砖面馆" in st_d1["recent_digest"]
    assert st_d1["user_model"]

    # Day 90：事件自然归档 -> 动态第④栏自动为空，但①～③栏长期认识不消失，且追问仍能查回青砖面馆
    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=90 WHERE id=?", (wid,))
    svc.memory.maintain(wid)
    st_d90 = svc.holistic.get_state(wid, memory_engine=svc.memory, write_mode="candidate_b")
    assert st_d90["recent_digest"] == ""
    assert st_d90["user_model"] != ""
    assert st_d90["relationship_model"] != ""
    assert st_d90["self_model"] != ""

    sid_q = store.create_session(wid, "Day90")["id"]
    casual = svc.chat(wid, sid_q, ChatInput(content="今天天气真暖和。", request_id=uid()), config_override=cfg)
    assert "青砖面馆" not in casual["debug"]["memory_context"]

    recall = svc.chat(wid, sid_q, ChatInput(content="你还记得我之前在巷口哪家面馆买的葱油拌面吗？", request_id=uid()), config_override=cfg)
    hits = (recall["debug"]["holistic"].get("lookup") or {}).get("hits") or []
    assert any("青砖面馆" in (h.get("content") or "") for h in hits)


def test_candidate_b_deduplicates_against_user_model_and_unreviewed_verbatim(tmp_path: Path):
    """验证候选 B 避免同一份经历在①、④与未复盘原话中反复出现。"""
    store = Store(tmp_path / "cand_b_dedup.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("cand_b_dedup", "holistic")["id"]
    sid = store.create_session(wid, "对话")["id"]
    at = store.now(wid)
    m_um, m_unrev = uid(), uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_um, wid, sid, "user", "我喜欢研究日本古典推理小说。", at, uid()))
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m_unrev, wid, sid, "user", "昨晚去河滨公园夜跑了五公里。", at, uid()))

    # 建立两张活跃卡：一张与①高度重合，一张来源还在未复盘跨窗原话里
    c1 = svc.memory.upsert_holistic_episode(
        wid, key="ep:mystery", content="我喜欢研究日本古典推理小说。",
        verified_quotes=[{"message_id": m_um, "quote": "我喜欢研究日本古典推理小说。"}],
    )
    c2 = svc.memory.upsert_holistic_episode(
        wid, key="ep:run", content="昨晚去河滨公园夜跑了五公里。",
        verified_quotes=[{"message_id": m_unrev, "quote": "昨晚去河滨公园夜跑了五公里。"}],
    )
    assert c1 and c2
    active_cards = svc.holistic.eligible_cards(wid, svc.memory, include_archived=False)
    fake_um_claims = [{
        "section": "user_model",
        "text": "我喜欢研究日本古典推理小说。",
        "active_in_prompt": True,
        "card_ids": [c1["id"]],
        "quotes": [{"message_id": m_um, "quote": "我喜欢研究日本古典推理小说。"}],
    }]
    dyn = svc.holistic.build_dynamic_recent_digest(
        wid, active_cards, active_claims=fake_um_claims, unreviewed_message_ids={m_unrev},
    )
    assert dyn["text"] == ""
    reasons = {item["card_id"]: item["reason"] for item in dyn["dedup_skipped"]}
    assert reasons[c1["id"]] == "user_model"
    assert reasons[c2["id"]] == "unreviewed_verbatim"


def test_candidate_b_preserves_legacy_recent_digest_readonly_and_supports_clean_rollback(tmp_path: Path):
    """验证旧空间切入候选 B 不静默清空原第④栏文本，切回 standard / candidate_a 无损恢复。"""
    store = Store(tmp_path / "cand_b_legacy.sqlite3")
    settings = Settings(tmp_path)
    provider = Provider(settings, store)
    svc = ChatService(store, provider, settings)
    wid = store.create_workspace("legacy_ws", "holistic")["id"]
    sid = store.create_session(wid, "旧对话")["id"]
    at = store.now(wid)
    m1 = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m1, wid, sid, "user", "上个月去京都看枫叶。", at, uid()))
        db.execute(
            """INSERT OR REPLACE INTO holistic_state(
                workspace_id,user_model,relationship_model,self_model,recent_digest,
                evidence_json,claims_json,structured_sections_json,pending_tail_json,
                last_reviewed_msg_rowid,turns_since_review,dirty,version,updated_at
            ) VALUES(?,?,?,?,?,?,?,?,?,1,0,0,1,?)""",
            (
                wid, "旧版用户认识", "旧版关系认识", "旧版自我认识", "旧版未转换近期概括：上个月去京都看枫叶。",
                f'[{{"section":"recent_digest","message_id":"{m1}","quote":"上个月去京都看枫叶。"}}]',
                "[]", "[]", "[]", at,
            ),
        )

    # 切入候选 B 读取：旧版未转换第④栏只读保留，不被静默清空
    st_b = svc.holistic.get_state(wid, memory_engine=svc.memory, write_mode="candidate_b")
    assert st_b["legacy_recent_digest_preserved"] is True
    assert "京都看枫叶" in st_b["recent_digest"]

    # 即使在 candidate_b 下运行一次复盘，数据库里的旧 recent_digest 列仍只读保留
    m2 = uid()
    with store.connect() as db:
        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)", (m2, wid, sid, "user", "今天喝了杯乌龙茶。", at, uid()))
    svc.holistic.review_with_outcome(
        wid, uid(), provider, svc.memory,
        {**settings.snapshot(), "provider": "demo", "holistic_write_mode": "candidate_b"},
        reason="manual",
    )
    # 回退到 standard（或 candidate_a）：原旧第④栏内容仍在，无损回退
    st_rollback = svc.holistic.get_state(wid, write_mode="standard")
    assert "京都看枫叶" in st_rollback["recent_digest"]
