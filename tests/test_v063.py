"""v0.6.3 独立回归测试：覆盖 Codex v0.6.2 复审全部四组缺陷（A–D）与性能全表扫描收敛。

验收清单：
- A1: 正文/标题含同形字符 `[N4]` 且预算末端截断时，许可集合严格来自实际装入的结构化条目，绝不放行 N4；
- A2: N1 为当轮短别名，绑定稳定 claim_id 与版本；重排/覆写/删源后调用旧 N1 必须明确拒绝，绝不按同名编号取新内容；跨空间同名编号隔离；
- A3: 显式 card_ids 必须有该条原话与引文支撑，错误关联无关活跃卡时拒绝绑定并记告警，不影响 cup 卡归档淡出；
- B1: 两张水彩小卡合并为一张经历卡后，第 90 天合并卡自然归档，第①栏长期认识仍保留；真实改口/显式撤回仍严格阻断；
- B2: 1/4/5/40/41 轮停聊 × 1/15/90 天回访（含跨窗未复盘与同窗长间隔），比较问候、无关闲聊、直接追问与延续话题的进入路径；
- C: 长消息命中开头、中部、末尾及句尾“刚才说反了”，按命中位置返回带消息 ID 与片段范围的上下文；无逐字原话时不把卡片摘要标成原话；
- D1: “我的表弟爱篮球”仅引“爱篮球”写“用户喜欢篮球”自动降级为 inference 并记告警；模型改写概括标为 model_summary，绝不冒充 user_confirmed；
- D2: 每条认识带稳定 claim_id；增量复盘只回 1 条新认识时保留同栏原有两条认识；显式 retract_claim_ids / replace_sections / clear_sections 可审计；
- Perf: 纯“你好”关闭抽取时，messages 全表读取次数收敛为每轮 ≤ 1 次（修复原 6 次重复全扫）。
"""
from __future__ import annotations

import sqlite3
from pathlib import Path

from yuyi.app import create_app
from yuyi.holistic import HolisticEngine
from yuyi.memory import MemoryEngine
from yuyi.models import Candidate, ChatInput, HolisticReviewOutput, MemoryEdit
from yuyi.store import Store, uid, utcnow


def _add_msg(store: Store, wid: str, sid: str, text: str, role: str = "user", req_id: str | None = None) -> str:
    mid = uid()
    at = store.now(wid)
    with store.connect() as db:
        db.execute(
            "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
            (mid, wid, sid, role, text, at, req_id or uid()),
        )
    return mid


def _put_card(mem: MemoryEngine, wid: str, mid: str, key: str, text: str, imp: float = 0.25, kind: str = "episode") -> str:
    ids, _ = mem.ingest(
        wid,
        mid,
        [Candidate(kind=kind, key=key, content=text, evidence_quote=text, importance=imp)],
    )
    return ids[0]


def _make_claim(mid: str, quote: str, sec: str = "user_model", txt: str = "", cards=(), basis: str = "") -> dict:
    return dict(
        section=sec,
        text=txt or quote,
        basis=basis,
        quotes=[dict(message_id=mid, quote=quote)],
        card_ids=list(cards),
    )


def _apply(h: HolisticEngine, m: MemoryEngine, wid: str, claims: list[dict], episodes=None, **extra):
    prepared = h.prepare_review_inputs(wid, m)
    out = HolisticReviewOutput(claims=claims, episodes=episodes or [], **extra)
    return h.apply_review_output(wid, prepared, out, memory_engine=m)


# ---------------------------------------------------------------------------
# A1: 正文恰有 [N4] 且预算截断 -> 绝不能通过正则反扫给 N4 放权
# ---------------------------------------------------------------------------
def test_a1_literal_note_tag_in_body_cannot_grant_permission(tmp_path: Path):
    s = Store(tmp_path / "a1.db")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("A1", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    ids = [
        _add_msg(s, wid, sid, x)
        for x in [
            "我把试卷编号记作[N4]。",
            "明早学写生。",
            "我周四去爬山。",
            "我的第四条素材是白桦。",
        ]
    ]
    titles = ["试卷编号[N4]", "写生", "爬山", "白桦"]
    quotes = ["试卷编号记作[N4]", "写生", "爬山", "白桦"]
    _apply(
        h,
        m,
        wid,
        [_make_claim(i, q, txt=t + "木" * 480) for i, q, t in zip(ids, quotes, titles)],
    )

    st = h.get_state(wid)
    assembled = h.assemble_context(
        wid, "今天天气不错", st, [], {}, active_cards=h.eligible_cards(wid, m, include_archived=False),
    )
    # 第 4 条白桦超出 user_model 1500 字符上限，实际未装入上下文
    assert "白桦" not in assembled["context"]
    assert "试卷编号[N4]" in assembled["context"]
    # 即使正文含 [N4]，许可集合与别名映射都绝不能包含 N4
    assert "N4" not in assembled["rendered_note_ids"]
    assert "N4" not in assembled["note_alias_map"]
    assert set(assembled["rendered_note_ids"]) == {"N1", "N2", "N3"}

    hits, rej = h.resolve_note_ids(
        wid,
        ["N4"],
        allowed_note_ids=set(assembled["rendered_note_ids"]),
        note_alias_map=assembled["note_alias_map"],
    )
    assert hits == []
    assert rej == ["N4"]


# ---------------------------------------------------------------------------
# A2: N1 为本轮短别名绑定稳定 claim_id -> 重排/换内容/删源/跨空间均严格拒绝
# ---------------------------------------------------------------------------
def test_a2_alias_bound_to_stable_claim_id_rejects_reordered_and_cross_space(tmp_path: Path):
    s = Store(tmp_path / "a2.db")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid_a = s.create_workspace("A2-A", "holistic")["id"]
    sid_a = s.create_session(wid_a)["id"]
    wid_b = s.create_workspace("A2-B", "holistic")["id"]
    sid_b = s.create_session(wid_b)["id"]

    m_blue = _add_msg(s, wid_a, sid_a, "我平时特别喜欢湖蓝色。")
    m_eng = _add_msg(s, wid_a, sid_a, "我打算系统练习英语口语。")
    m_b = _add_msg(s, wid_b, sid_b, "空间B秘密暗号是松果。")

    _apply(h, m, wid_a, [_make_claim(m_blue, "我平时特别喜欢湖蓝色。", txt="喜欢湖蓝色")])
    _apply(h, m, wid_b, [_make_claim(m_b, "空间B秘密暗号是松果。", txt="空间B暗号松果")])

    st_a1 = h.get_state(wid_a)
    asm_a1 = h.assemble_context(wid_a, "聊点颜色", st_a1, [], {})
    assert asm_a1["rendered_note_ids"] == ["N1"]
    blue_claim_id = asm_a1["note_alias_map"]["N1"]["claim_id"]
    assert blue_claim_id.startswith("clm_")

    # 跨空间同名编号隔离：用空间 A 的别名映射去查空间 B -> 拒绝
    hits_cross, rej_cross = h.resolve_note_ids(
        wid_b,
        ["N1"],
        allowed_note_ids={"N1"},
        note_alias_map=asm_a1["note_alias_map"],
    )
    assert hits_cross == []
    assert rej_cross == ["N1"]

    # 工具调用前发生复盘重排：用显式 replace_sections 把 N1 换成英语偏好（新 claim_id）
    _apply(
        h,
        m,
        wid_a,
        [_make_claim(m_eng, "我打算系统练习英语口语。", txt="想练英语口语")],
        replace_sections=["user_model"],
    )
    st_a2 = h.get_state(wid_a)
    assert st_a2["claims"][0]["id"] == "N1"
    assert st_a2["claims"][0]["claim_id"] != blue_claim_id
    assert "英语" in st_a2["claims"][0]["text"]

    # 用上轮绑定“湖蓝色”的 N1 别名映射去查 -> 必须拒绝，绝不能取回“英语口语”
    hits_stale, rej_stale = h.resolve_note_ids(
        wid_a,
        ["N1"],
        allowed_note_ids=set(asm_a1["rendered_note_ids"]),
        note_alias_map=asm_a1["note_alias_map"],
    )
    assert hits_stale == []
    assert rej_stale == ["N1"]

    # 工具前刚删/排除来源 -> 实时校验立即拒绝
    asm_a2 = h.assemble_context(wid_a, "练英语吗", st_a2, [], {})
    h.exclude_evidence(wid_a, m_eng)
    hits_excl, rej_excl = h.resolve_note_ids(
        wid_a,
        ["N1"],
        allowed_note_ids=set(asm_a2["rendered_note_ids"]),
        note_alias_map=asm_a2["note_alias_map"],
    )
    assert hits_excl == []
    assert rej_excl == ["N1"]


# ---------------------------------------------------------------------------
# A3: 显式 card_ids 误连无关活跃卡 -> 拒绝错误绑定并记告警，水杯卡归档后如期淡出
# ---------------------------------------------------------------------------
def test_a3_explicit_card_id_requires_matching_quote_evidence(tmp_path: Path):
    s = Store(tmp_path / "a3.db")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("A3", "holistic", holistic_mode="standard")["id"]
    sid = s.create_session(wid)["id"]

    x = _add_msg(s, wid, sid, "今天买了红色水杯。")
    y = _add_msg(s, wid, sid, "我在社区练琴。")
    u = _put_card(m, wid, x, "cup", "买了红色水杯", imp=0.25)
    v = _put_card(m, wid, y, "piano", "社区练琴", imp=1.0)

    _, warnings, outcome = _apply(
        h,
        m,
        wid,
        [_make_claim(x, "买了红色水杯", sec="recent_digest", txt="最近买了红色水杯", cards=[v])],
    )
    assert outcome == "applied"
    assert any("显式 card_id" in w for w in warnings)

    st0 = h.get_state(wid)
    assert st0["all_claims"][0]["card_ids"] == [u]
    assert v not in st0["all_claims"][0]["card_ids"]

    m.maintain(wid, 18)
    st18 = h.get_state(wid)
    statuses = {c["memory_key"]: c["status"] for c in m.list(wid)}
    assert statuses["cup"] == "archived"
    assert statuses["piano"] == "active"
    assert st18["recent_digest"] == ""
    assert len(st18["faded_claims"]) == 1


# ---------------------------------------------------------------------------
# B1: 合并归并 superseded 卡在第 90 天自然归档 -> ①栏长期认识保留；真实改口/撤回仍阻断
# ---------------------------------------------------------------------------
def test_b1_merged_card_archive_preserves_long_term_while_real_correction_and_retract_block(tmp_path: Path):
    s = Store(tmp_path / "b1.db")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("B1", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    x = _add_msg(s, wid, sid, "我喜欢练水彩。")
    y = _add_msg(s, wid, sid, "今天终于画好了星空。")
    _put_card(m, wid, x, "w1", "练水彩", imp=0.25)
    _put_card(m, wid, y, "w2", "画好了星空", imp=0.25)

    claims = [
        _make_claim(x, "练水彩", sec="user_model", txt="喜欢练水彩"),
        _make_claim(y, "画好了星空", sec="user_model", txt="画过星空"),
        _make_claim(y, "画好了星空", sec="recent_digest", txt="最近画好了星空"),
    ]
    episodes = [
        dict(
            key="art",
            kind="episode",
            content="练过水彩，画过星空",
            importance=0.25,
            quotes=[dict(message_id=x, quote="练水彩"), dict(message_id=y, quote="画好了星空")],
        )
    ]
    _apply(h, m, wid, claims, episodes=episodes)
    assert "喜欢练水彩" in h.get_state(wid)["user_model"]
    assert "画过星空" in h.get_state(wid)["user_model"]

    m.maintain(wid, 90)
    st90 = h.get_state(wid)
    # 合并卡自然归档：第①栏两条长期认识必须保留，第④栏短期动态自然退场
    assert "喜欢练水彩" in st90["user_model"]
    assert "画过星空" in st90["user_model"]
    assert st90["recent_digest"] == ""
    assert len([c for c in st90["claims"] if c["section"] == "user_model"]) == 2

    # 显式撤回合并卡 -> 最高优先，立即阻断依赖它的认识
    art_card = [c for c in m.list(wid) if c["memory_key"] == "art"][0]
    with s.connect() as db:
        db.execute("UPDATE memories SET status='retracted' WHERE id=?", (art_card["id"],))
    st_retracted = h.get_state(wid)
    assert st_retracted["user_model"] == ""

    # 独立验证：真实用户改口（非归并 superseded）仍严格阻断旧认识，不能整体放开 superseded 过滤
    wid2 = s.create_workspace("B1-correct", "holistic")["id"]
    sid2 = s.create_session(wid2)["id"]
    m_old = _add_msg(s, wid2, sid2, "我平时只喝黑咖啡。")
    old_cid = _put_card(m, wid2, m_old, "coffee", "平时只喝黑咖啡", imp=0.6, kind="fact")
    _apply(h, m, wid2, [_make_claim(m_old, "平时只喝黑咖啡", sec="user_model", txt="平时只喝黑咖啡")])
    m_new = _add_msg(s, wid2, sid2, "纠正一下，我现在改喝乌龙茶了。")
    m.ingest(
        wid2,
        m_new,
        [Candidate(kind="fact", key="coffee", content="现在改喝乌龙茶了", evidence_quote="现在改喝乌龙茶了",
                   importance=0.7, operation="correct", target_id=old_cid)],
    )
    # 即使之后新卡也归档，旧的“只喝黑咖啡”认识也不能复活
    m.maintain(wid2, 90)
    assert "黑咖啡" not in h.get_state(wid2)["user_model"]


# ---------------------------------------------------------------------------
# B2: 1/4/5/40/41 轮停聊 × 1/15/90 天回访（跨窗未复盘 + 同窗长间隔）
# ---------------------------------------------------------------------------
def test_b2_unreviewed_freshness_and_same_session_long_gap_matrix(tmp_path: Path):
    svc = create_app(tmp_path).state.service

    # 1) 单轮未复盘：第 1 天能接上，第 15 / 90 天闲聊不漏入，直接追问能找回，且仍排队待复盘
    ws1 = svc.store.create_workspace("B2-1turn", "holistic")["id"]
    s1 = svc.store.create_session(ws1)["id"]
    m_shop = _add_msg(svc.store, ws1, s1, "我上周发现门口那家老书店搬走了。")
    _put_card(svc.memory, ws1, m_shop, "shop", "门口那家老书店搬走了", imp=0.25)

    # v0.9.0：未复盘不再让一天前的对话自动进入无关闲聊，原话仍能查回
    svc.memory.maintain(ws1, 1)
    st1 = svc.holistic.get_state(ws1)
    asm1 = svc.holistic.assemble_context(ws1, "今天天气不错", st1, [], {})
    assert "cross_recent_verbatim" not in asm1["used_sections"]
    assert "老书店" not in asm1["context"]
    assert svc.holistic.has_older_history(ws1, st1, [], svc.memory)[0]
    assert svc.holistic.controlled_search(ws1, svc.memory, ["老书店"])

    # Day 15 & Day 90：casual 卡已归档 -> 新窗口无关闲聊与寒暄均不再塞入旧原话
    for delta in (14, 75):
        svc.memory.maintain(ws1, delta)
        st = svc.holistic.get_state(ws1)
        assert st["pending_messages"] >= 1  # 仍排队待复盘，未静默跳过
        asm_hi = svc.holistic.assemble_context(ws1, "你好", st, [], {})
        assert "老书店" not in asm_hi["context"]
        asm_casual = svc.holistic.assemble_context(ws1, "今天天气不错", st, [], {})
        assert "cross_recent_verbatim" not in asm_casual["used_sections"]
        assert "老书店" not in asm_casual["context"]
        # 但 has_older_history 必须为 True，且直接追问能查回原话
        has_older, _ = svc.holistic.has_older_history(ws1, st, [], svc.memory)
        assert has_older is True
        hits = svc.holistic.controlled_search(ws1, svc.memory, ["老书店"])
        assert any("老书店" in item["content"] for item in hits)

    # 2) 同窗口长间隔（Day 0 聊完，Day 90 在同一个 session 说无关闲聊 vs 直接追问）
    ws_same = svc.store.create_workspace("B2-same-win", "holistic")["id"]
    s_same = svc.store.create_session(ws_same)["id"]
    svc.chat(ws_same, s_same, ChatInput(content="今天买了本冷门植物图鉴。", request_id="same-day0-01"))
    svc.memory.maintain(ws_same, 90)
    res_casual = svc.chat(ws_same, s_same, ChatInput(content="今天天气不错", request_id="same-day90-casual"))
    assert res_casual["debug"]["holistic"]["stale_window_dropped"] >= 1
    assert res_casual["debug"]["context_breakdown"]["current_window"]["messages"] == 0
    assert "植物图鉴" not in res_casual["debug"]["memory_context"]
    # 直接追问仍能查回
    res_recall = svc.chat(ws_same, s_same, ChatInput(content="我之前买的植物图鉴叫什么来着？", request_id="same-day90-recall"))
    assert any("植物图鉴" in h["content"] for h in res_recall["debug"]["holistic"]["lookup"].get("hits", []))

    # 3) 停聊轮次覆盖 4、5、40、41 轮：确认稳定偏好在第 90 天仍生效，未复盘旧琐事不混入日常
    for turn_count in (4, 5, 40, 41):
        w_n = svc.store.create_workspace(f"B2-{turn_count}", "holistic")["id"]
        s_n = svc.store.create_session(w_n)["id"]
        m_pref = _add_msg(svc.store, w_n, s_n, "以后讨论问题请直接先说结论，再给依据。")
        _put_card(svc.memory, w_n, m_pref, "pref:direct", "以后讨论问题请直接先说结论，再给依据。", imp=0.9, kind="habit")
        for i in range(1, turn_count):
            mid_i = _add_msg(svc.store, w_n, s_n, f"第{i}轮随手记一件日常杂事编号{i}。")
            _put_card(svc.memory, w_n, mid_i, f"misc_{i}", f"日常杂事编号{i}", imp=0.25)
        if turn_count >= 5:
            # 模拟已完成至少一轮复盘并保留稳定偏好
            _apply(
                svc.holistic,
                svc.memory,
                w_n,
                [_make_claim(m_pref, "以后讨论问题请直接先说结论，再给依据。", sec="user_model", txt="偏好先说结论再给依据")],
            )
            if turn_count == 41:
                # 超过单批 40 条后，第 41 条仍留在待复盘队列中
                assert svc.holistic.get_state(w_n)["batch_pending"] is True

        svc.memory.maintain(w_n, 90)
        st_n = svc.holistic.get_state(w_n)
        asm_n = svc.holistic.assemble_context(w_n, "今天风挺大", st_n, [], {})
        assert "cross_recent_verbatim" not in asm_n["used_sections"]
        if turn_count >= 5:
            assert "先说结论" in asm_n["context"]


# ---------------------------------------------------------------------------
# C: 长消息命中开头/中部/末尾及句尾“刚才说反了”；无原话不把卡片摘要标原话
# ---------------------------------------------------------------------------
def test_c_long_message_snippet_positions_reversal_and_card_summary_honesty(tmp_path: Path):
    s = Store(tmp_path / "c.db")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("C", "holistic")["id"]
    sid = s.create_session(wid)["id"]

    pad = "这是一段用于拉长聊天记录长度的日常背景铺垫文字，记录当天走过几条街区和天气变化。" * 10
    m_start = _add_msg(s, wid, sid, f"我没有去过云杉茶馆，只是路过门口。{pad}")
    m_mid = _add_msg(s, wid, sid, f"{pad[:240]}其实不是我，是我室友收藏了琥珀唱片。{pad[:240]}")
    m_end = _add_msg(s, wid, sid, f"{pad}最后在老城转弯才找到了青石巷。")
    m_rev = _add_msg(s, wid, sid, f"我周六打算先去城西的青铜美术馆。{pad}哦对了，刚才说反了，是周日去城东不是周六去城西。")

    # 开头命中
    h_start = h.controlled_search(wid, m, ["云杉茶馆"])
    raw_start = [x for x in h_start if x["message_id"] == m_start][0]
    assert "我没有去过云杉茶馆" in raw_start["content"]
    assert raw_start["is_verbatim"] is True
    assert raw_start["span"][0] == 0

    # 中部命中（保留前置主语“是我室友”和否定“不是我”）
    h_mid = h.controlled_search(wid, m, ["琥珀唱片"])
    raw_mid = [x for x in h_mid if x["message_id"] == m_mid][0]
    assert "琥珀唱片" in raw_mid["content"]
    assert "不是我" in raw_mid["content"] or "室友" in raw_mid["content"]
    assert raw_mid["span"][0] > 0

    # 末尾命中（原 [:240] 截断会完全丢失“青石巷”）
    h_end = h.controlled_search(wid, m, ["青石巷"])
    raw_end = [x for x in h_end if x["message_id"] == m_end][0]
    assert "青石巷" in raw_end["content"]
    assert raw_end["span"][1] == raw_end["total_len"]

    # 开头命中 + 句尾“刚才说反了”修正词保留
    h_rev = h.controlled_search(wid, m, ["青铜美术馆"])
    raw_rev = [x for x in h_rev if x["message_id"] == m_rev][0]
    assert "青铜美术馆" in raw_rev["content"]
    assert "刚才说反了" in raw_rev["content"]
    assert raw_rev["tail_correction"] is True

    formatted_raw = h.format_lookup_hits([raw_end])
    assert f"msg:{m_end[:8]}" in formatted_raw
    assert "片段" in formatted_raw

    # 找不到逐字原话时（如用户手改了卡片正文导致 attach_recall_quotes 跳过旧原话）-> 不得标成“原话”
    m_edit = _add_msg(s, wid, sid, "原话提到旧的纸质笔记方法。")
    cid_edit = _put_card(m, wid, m_edit, "note_method", "旧的纸质笔记方法", imp=0.6, kind="fact")
    m.edit(wid, cid_edit, MemoryEdit(content="用户已修订为双栏电子纲要法", importance=0.6, status="active"))
    h_card = h.controlled_search(wid, m, ["双栏电子纲要法"])
    card_hit = [x for x in h_card if x["id"] == cid_edit][0]
    assert card_hit["is_verbatim"] is False
    formatted_card = h.format_lookup_hits([card_hit])
    assert "摘要" in formatted_card
    assert "未找到逐字原话" in formatted_card


# ---------------------------------------------------------------------------
# D1 & D2: 保守 basis 标注 + 稳定 claim_id 增量不静默覆盖旧条目 + 审计记录
# ---------------------------------------------------------------------------
def test_d_conservative_basis_and_non_destructive_claim_lifecycle(tmp_path: Path):
    s = Store(tmp_path / "d.db")
    h, m = HolisticEngine(s), MemoryEngine(s)
    wid = s.create_workspace("D", "holistic", holistic_mode="standard")["id"]
    sid = s.create_session(wid)["id"]

    # D1: “我的表弟爱篮球”只引“爱篮球”写“用户喜欢篮球” -> 降级为 inference 并告警，绝不是 user_fact/user_confirmed
    m_cousin = _add_msg(s, wid, sid, "我的表弟爱篮球。")
    st_c, warns_c, _ = _apply(
        h, m, wid, [_make_claim(m_cousin, "爱篮球", txt="用户喜欢篮球", basis="user_fact")],
    )
    assert st_c["claims"][0]["basis"] == "inference"
    assert st_c["claims"][0]["quote_fragment_warning"] is True
    assert any("截断了同分句主语或否定" in w for w in warns_c)

    # D1: 正常改写概括 -> model_summary；近乎原话 -> user_quote；模型自称 user_confirmed 会被降级
    m_tea = _add_msg(s, wid, sid, "我晚上不喝浓茶。")
    st_t, _, _ = _apply(
        h,
        m,
        wid,
        [
            _make_claim(m_tea, "我晚上不喝浓茶。", txt="用户晚间避免浓茶", basis="user_confirmed"),
            _make_claim(m_tea, "我晚上不喝浓茶。", txt="我晚上不喝浓茶。", sec="recent_digest"),
        ],
        replace_sections=["user_model", "recent_digest"],
    )
    um_claim = [c for c in st_t["claims"] if c["section"] == "user_model"][0]
    rd_claim = [c for c in st_t["claims"] if c["section"] == "recent_digest"][0]
    assert um_claim["basis"] == "model_summary"
    assert rd_claim["basis"] == "user_quote"

    # D2: 同一分区原有两条认识，增量复盘仅返回 1 条新认识 -> 原有两条必须保留，不静默消失
    wid2 = s.create_workspace("D2", "holistic")["id"]
    sid2 = s.create_session(wid2)["id"]
    x = _add_msg(s, wid2, sid2, "我喜欢做陶瓷，住在山谷。")
    _apply(
        h,
        m,
        wid2,
        [
            _make_claim(x, "做陶瓷", txt="喜欢做陶瓷"),
            _make_claim(x, "住在山谷", txt="住在山谷"),
        ],
    )
    before_claims = h.get_state(wid2)["claims"]
    assert len(before_claims) == 2
    old_cids = {c["text"]: c["claim_id"] for c in before_claims}

    y = _add_msg(s, wid2, sid2, "新工作是会计。")
    _apply(h, m, wid2, [_make_claim(y, "会计", txt="新工作是会计")])
    after_st = h.get_state(wid2)
    after_texts = {c["text"] for c in after_st["claims"]}
    assert after_texts == {"喜欢做陶瓷", "住在山谷", "新工作是会计"}
    # 旧条目保留原始稳定 claim_id
    after_cids = {c["text"]: c["claim_id"] for c in after_st["claims"]}
    assert after_cids["喜欢做陶瓷"] == old_cids["喜欢做陶瓷"]
    assert after_cids["住在山谷"] == old_cids["住在山谷"]

    # 显式 retract_claim_ids 精准撤回其中一条，并在 memory_changes 中可审计
    _apply(h, m, wid2, [], retract_claim_ids=[old_cids["住在山谷"]])
    retracted_texts = {c["text"] for c in h.get_state(wid2)["claims"]}
    assert retracted_texts == {"喜欢做陶瓷", "新工作是会计"}
    audit_row = s.one(
        "SELECT after_json FROM memory_changes WHERE workspace_id=? AND action='holistic_reviewed' ORDER BY rowid DESC LIMIT 1",
        (wid2,),
    )
    assert old_cids["住在山谷"] in audit_row["after_json"]


# ---------------------------------------------------------------------------
# Perf: 纯“你好”（关闭抽取）不再每轮 6 次全表扫描 messages
# ---------------------------------------------------------------------------
def test_perf_minimal_greeting_avoids_redundant_message_table_scans(tmp_path: Path):
    svc = create_app(tmp_path).state.service
    wid = svc.store.create_workspace("Perf", "holistic")["id"]
    sid = svc.store.create_session(wid)["id"]
    with svc.store.connect() as db:
        for i in range(120):
            db.execute(
                "INSERT INTO messages VALUES(?,?,?,?,?,?,?)",
                (uid(), wid, sid, "user" if i % 2 == 0 else "assistant", f"历史消息内容 {i}", utcnow(), uid()),
            )

    full_scans = []
    orig_connect = svc.store.connect

    class _CountingConn:
        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            conn = self._inner.__enter__()
            conn.set_trace_callback(
                lambda sql: full_scans.append(sql)
                if "FROM messages WHERE workspace_id=" in sql and "ORDER BY rowid ASC" in sql
                else None
            )
            return conn

        def __exit__(self, *exc):
            return self._inner.__exit__(*exc)

    svc.store.connect = lambda: _CountingConn(orig_connect())
    try:
        res = svc.chat(
            wid,
            sid,
            ChatInput(content="你好", request_id="perf-hello-001"),
            skip_extract=True,
        )
        assert res["debug"]["holistic"]["scene_tier"] == "minimal"
    finally:
        svc.store.connect = orig_connect

    # 修复前每轮触发 6 次相同全表扫描；单快照收敛后仅执行 1 次
    assert len(full_scans) <= 1, f"Expected <=1 full message scan on greeting, got {len(full_scans)}"
