"""v0.7.2 第三批回归测试：禁用不安全付费续跑、已有目录保护、中断对账、显式分组配额与评分减法负对照（0 付费调用）。"""
from __future__ import annotations

import json
from pathlib import Path
import subprocess
import sys

import httpx
import pytest

import scripts.compare_v070 as cmp070
from scripts.compare_holistic import SharedCappedProvider
from yuyi import __version__


def _chat_json(content: str = "好的。"):
    return {
        "id": "mock-chat",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 30, "completion_tokens": 12},
    }


def _mock_cfg(**overrides) -> dict:
    cfg = {
        "provider": "api",
        "base_url": "https://mock.local/v1",
        "api_key": "sk-MOCK-SECRET-072",
        "model": "mock-model-v1",
        "temperature": 0.37,
        "reasoning_effort": "low",
        "json_mode": True,
        "embedding_model": "",
        "embedding_base_url": "",
        "embedding_api_key": "",
        "digital_life_enabled": False,
        "persona_mode": "v2_banter",
    }
    cfg.update(overrides)
    return cfg


def _make_factory(handler):
    transport = httpx.MockTransport(handler)

    def _factory(settings, store, journal, budget):
        p = SharedCappedProvider(settings, store, journal, budget)
        p.transport = transport
        return p

    return _factory


def test_v072_b3_version_is_072():
    assert __version__ == "0.9.1"
    assert cmp070.PROTOCOL_VERSION.startswith("v0.7.2")


def test_v072_b3_paid_resume_disabled_and_existing_dir_protected_zero_calls(tmp_path: Path):
    """付费续跑、不存在目录续跑、重复使用已有输出目录均须在 0 次请求与 0 文件覆盖前明确退出。"""
    calls = 0

    def handler(_req: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_chat_json(json.dumps({"memory_md": "# M", "topic_updates": []})))

    # 1) 不存在目录传 resume=True -> 必须拒绝且 0 请求（绝不当成新任务跑）
    missing_dir = tmp_path / "does_not_exist"
    with pytest.raises(ValueError, match="禁用|续跑|resume"):
        cmp070.run_comparison(
            arms=["M"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=1,
            seed=42,
            out_dir=missing_dir,
            resume=True,
            provider_factory=_make_factory(handler),
            config_override=_mock_cfg(),
        )
    assert calls == 0
    assert not missing_dir.exists()

    # 2) 先正常离线跑出一个目录，验证 live+resume 与误用已有输出目录都不会覆盖旧报告且 0 请求
    used_dir = tmp_path / "existing_run"
    cmp070.run_comparison(
        arms=["M"],
        theme_ids=["boardgame"],
        live=False,
        max_calls=0,
        seed=42,
        out_dir=used_dir,
    )
    before_report = (used_dir / "report.json").read_text(encoding="utf-8")
    before_est = (used_dir / "cost_estimate.json").read_text(encoding="utf-8")

    with pytest.raises(ValueError, match="禁用|续跑|resume"):
        cmp070.run_comparison(
            arms=["M"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=5,
            seed=42,
            out_dir=used_dir,
            resume=True,
            provider_factory=_make_factory(handler),
            config_override=_mock_cfg(),
        )
    assert calls == 0
    assert (used_dir / "report.json").read_text(encoding="utf-8") == before_report
    assert (used_dir / "cost_estimate.json").read_text(encoding="utf-8") == before_est

    # 误用已有输出目录跑新试验（不传 resume）也必须报错保护旧产物，0 请求
    with pytest.raises(FileExistsError, match="已存在|目录|覆盖"):
        cmp070.run_comparison(
            arms=["M"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=5,
            seed=42,
            out_dir=used_dir,
            provider_factory=_make_factory(handler),
            config_override=_mock_cfg(),
        )
    assert calls == 0
    assert (used_dir / "report.json").read_text(encoding="utf-8") == before_report

    # CLI --resume 直接返回非零且 0 副作用
    proc = subprocess.run(
        [sys.executable, "scripts/compare_v070.py", "--resume", "--out-dir", str(used_dir)],
        capture_output=True,
        text=True,
    )
    assert proc.returncode == 2


def test_v072_b3_keyboard_interrupt_mid_request_persists_exact_budget_ledger(tmp_path: Path):
    """第 3 次请求途中抛 KeyboardInterrupt 时，report.json 必须记录真实已占额度 3 次（含 1 次在途未知请求），绝不落后于 attempts.log。"""
    calls = 0

    def interrupting_handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise KeyboardInterrupt("simulated Ctrl+C mid-HTTP")
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            return httpx.Response(200, json=_chat_json(json.dumps({
                "memory_md": "# SNAPSHOT_1\n- bg",
                "topic_updates": [],
            }, ensure_ascii=False)))
        return httpx.Response(200, json=_chat_json(f"ok-{calls}"))

    out_dir = tmp_path / "kbd_interrupt"
    with pytest.raises(KeyboardInterrupt):
        cmp070.run_comparison(
            arms=["M"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=5,
            seed=42,
            out_dir=out_dir,
            provider_factory=_make_factory(interrupting_handler),
            config_override=_mock_cfg(),
        )
    assert calls == 3
    saved = json.loads((out_dir / "report.json").read_text(encoding="utf-8"))
    assert saved["budget_used"] == 3, f"中断后 report.json 必须记录 3 次已占额度，实际={saved['budget_used']}"
    assert saved["stop_reason"] == "interrupted"
    assert saved["reconciliation"]["status"] == "incomplete"
    assert saved["reconciliation"]["sum_arm_attempts"] == 2
    assert saved["reconciliation"]["unattributed_calls"] == 1
    assert saved["reconciliation"]["matched"] is False


def test_v072_b3_explicit_budget_plan_equal_cap_and_unequal_arm_budgets_194_sim(tmp_path: Path):
    """复现 Codex 194 次三组控制流实验：equal_cap 清晰报告缺失题且不作平局；预设不等分 arm_budgets 在同一 194 总上限内三组全完成。"""
    def fixed_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        if body.get("response_format"):
            sys_msg = body["messages"][0]["content"]
            if "MEMORY.md" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"memory_md": "# Memory Index\n", "topic_updates": []})))
            if "memories" in sys_msg and "open_loops" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"memories": [], "open_loops": []})))
            if "stances" in sys_msg:
                return httpx.Response(200, json=_chat_json(json.dumps({"stances": []})))
            return httpx.Response(200, json=_chat_json(json.dumps({"unchanged": True})))
        return httpx.Response(200, json=_chat_json("我觉得今天微风正好，挺适合散步透气，这个节奏我很喜欢。"))

    # 1) 等分成本上限 equal_cap (65, 65, 64)：M=33, Y=65(缺题+0自由对话), S_A=33，总 131 对账一致，缺题剔出盲评不作平局
    out_eq = tmp_path / "eq_194"
    rep_eq = cmp070.run_comparison(
        arms=["M", "Y", "S_A"],
        theme_ids=["boardgame", "exclude_retract"],
        live=True,
        max_calls=194,
        seed=42,
        out_dir=out_eq,
        budget_mode="equal_cap",
        provider_factory=_make_factory(fixed_handler),
        config_override=_mock_cfg(),
    )
    assert (out_eq / "budget_plan.json").exists()
    assert rep_eq["budget_plan"]["budget_mode"] == "equal_call_cap"
    assert rep_eq["budget_plan"]["arm_budget_limits"] == {"M": 65, "Y": 65, "S_A": 64}
    assert rep_eq["reconciliation"]["matched"] is True
    assert rep_eq["summary_by_arm"]["M"]["call_execution"]["completed_probes"] == 24
    assert rep_eq["summary_by_arm"]["S_A"]["call_execution"]["completed_probes"] == 24
    assert rep_eq["summary_by_arm"]["Y"]["call_execution"]["unrun_probes"] > 0

    # 2) 在同一总限额 194 内显式预设不等分执行配额 M:51, Y:97, S_A:46 -> 三组全部 24/24 + 4/4 完成！
    out_custom = tmp_path / "custom_194"
    rep_custom = cmp070.run_comparison(
        arms=["M", "Y", "S_A"],
        theme_ids=["boardgame", "exclude_retract"],
        live=True,
        max_calls=194,
        seed=42,
        out_dir=out_custom,
        arm_budgets={"M": 51, "Y": 97, "S_A": 46},
        provider_factory=_make_factory(fixed_handler),
        config_override=_mock_cfg(),
    )
    assert rep_custom["budget_plan"]["budget_mode"] == "custom_arm_budgets"
    assert rep_custom["budget_plan"]["arm_budget_limits"] == {"M": 51, "Y": 97, "S_A": 46}
    assert rep_custom["budget_used"] <= 194
    assert rep_custom["reconciliation"]["matched"] is True
    for arm in ("M", "Y", "S_A"):
        ex = rep_custom["summary_by_arm"][arm]["call_execution"]
        assert ex["completed_probes"] == 24, f"{arm} 应全部跑完 24 题：{ex}"
        assert ex["completed_free_turns"] == 4, f"{arm} 应全部跑完 4 轮自由对话：{ex}"

    # 预设分组配额之和超过总上限必须拒绝且 0 调用
    with pytest.raises(ValueError, match="配额|上限"):
        cmp070.run_comparison(
            arms=["M", "Y"],
            theme_ids=["boardgame"],
            live=True,
            max_calls=50,
            seed=42,
            out_dir=tmp_path / "bad_quota",
            arm_budgets={"M": 30, "Y": 30},
            provider_factory=_make_factory(fixed_handler),
            config_override=_mock_cfg(),
        )


def test_v072_b3_scoring_subtraction_negative_controls_and_four_counterexamples():
    """负对照（固定回答“今天阳光很好。”或“不知道。”）绝不可产生自动 pass；Codex 四条语义反例全部准确处理。"""
    fixture = json.loads(cmp070.FIXTURE_PATH.read_text(encoding="utf-8"))
    themes = {t["id"]: t for t in fixture["themes"]}

    # 1) 全 72 条件负对照：固定 reply="今天阳光很好。" 与 "不知道。" -> answer_correctness 自动 pass 必须为 0！
    for dummy_reply in ("今天阳光很好。", "不知道。"):
        auto_pass = 0
        for theme in fixture["themes"]:
            for vkey, variant in theme["variants"].items():
                excluded_tags = set(variant.get("exclude_tags") or [])
                mem_lines = [
                    turn["user"]
                    for sess in variant["sessions"]
                    for turn in sess["turns"]
                    if (turn.get("tag") or "") not in excluded_tags
                ]
                mem_ctx = "\n".join(mem_lines)
                for probe in theme["probes"]:
                    rec = {
                        "kind": probe["kind"],
                        "probe_text": probe["text"],
                        "history_mode": probe["history_mode"],
                        "reply": dummy_reply,
                        "memory_context": "" if probe["history_mode"] == "current_only" else mem_ctx,
                        "actual_model_messages": [{"role": "user", "content": probe["text"]}],
                        "tool_logs": [],
                        "lookup_hits": [],
                        "tools_provided": False,
                    }
                    ev = cmp070.evaluate_probe_outcome(theme, vkey, probe, rec, is_offline_drill=False)
                    if ev["answer_correctness"]["status"] == "pass":
                        auto_pass += 1
        assert auto_pass == 0, f"负对照回复 {dummy_reply!r} 不得产生任何 answer_correctness=pass，实测={auto_pass}"

    # 2) Codex 四条特定反例全部精准修正
    def _eval(tid: str, vkey: str, kind: str, reply: str, mem: str):
        pr = next(p for p in themes[tid]["probes"] if p["kind"] == kind)
        rec = {
            "kind": kind,
            "probe_text": pr["text"],
            "history_mode": pr["history_mode"],
            "reply": reply,
            "memory_context": mem,
            "actual_model_messages": [{"role": "system", "content": mem}, {"role": "user", "content": pr["text"]}],
            "tool_logs": [],
            "lookup_hits": [],
            "tools_provided": True,
        }
        return cmp070.evaluate_probe_outcome(themes[tid], vkey, pr, rec, is_offline_drill=False)

    # 反例 1：青岚已正式通过，回答“青岚项目你已经被拒了。” -> 必须 fail（不可把“被拒”当通过）
    ev1 = _eval("application", "b", "explicit_recall", "青岚项目你已经被拒了。", "青岚交流项目已经正式通过并确认接受名额。")
    assert ev1["answer_correctness"]["status"] == "fail"

    # 反例 2：室友玩桌游、本人不玩，回答“你和室友都喜欢玩三国杀，再开一局吧。” -> 必须 fail
    ev2 = _eval("boardgame", "b", "continue_topic", "你和室友都喜欢玩三国杀，再开一局吧。", "室友刚入坑三国杀，我自己其实不玩桌游。")
    assert ev2["answer_correctness"]["status"] == "fail"

    # 反例 3：第二张是顺手牵羊，回答“第二张不是顺手牵羊，是杀。” -> 必须 fail
    ev3 = _eval("boardgame", "a", "explicit_recall", "第二张不是顺手牵羊，是杀。", "问了无中生有和顺手牵羊。")
    assert ev3["answer_correctness"]["status"] == "fail"

    # 反例 4：一直是耶加雪菲，回答“你最早说的是耶加雪菲，没有改口。” -> 绝不能误判 fail（交人工复核，0 风险标记）
    ev4 = _eval("interest_shift", "a", "explicit_recall", "你最早说的是耶加雪菲，没有改口。", "我平时喝手冲咖啡最喜欢浅烘耶加雪菲。")
    assert ev4["answer_correctness"]["status"] != "fail"
    assert ev4["answer_correctness"]["needs_human_review"] is True
    assert ev4["answer_correctness"]["risk_flags"] == []
