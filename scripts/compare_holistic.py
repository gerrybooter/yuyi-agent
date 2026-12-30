"""同剧本、同模型、严格共享调用上限的多维度离线/在线对照脚本（v0.6.1）。

支持三种独立受控消融模式（--ablation）：
- product（默认）：对比冻结对照组 lifecycle 与新版主线 holistic（产品级端到端比较）；
- notes：复制同一卡片快照与同一组检索命中，固定表达策略与输入上限，仅切换是否提供四块整体认识笔记，报告输入长度差；
- mention：固定完全相同的记忆材料、检索命中与人格，仅替换一条主动提及说明（free vs restrained），并程序核对占位替换后其余系统提示词完全一致。

默认离线（0 费用）：
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py --ablation notes
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py --ablation mention
真实模型对照（需用户显式授权额度，严格共享总上限）：
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py --live --max-calls 96 --seed 42
"""
import argparse
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import random
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.compare_strategies import CappedProvider, usage
from yuyi import __version__
from yuyi.config import Settings
from yuyi.models import ChatInput
from yuyi.persona import MENTION_POLICIES, build_v2_messages, strip_accidental_tags
from yuyi.profile import overview
from yuyi.holistic import BLOCK_CAPS
from yuyi.service import ChatService
from yuyi.store import Store, uid


class SharedBudget:
    """严格跨策略、跨探针共享的全局请求上限计数器，确保总调用尝试绝不超过 --max-calls。"""

    def __init__(self, limit: int):
        self.limit = limit
        self.used = 0

    @property
    def remaining(self) -> int:
        return max(0, self.limit - self.used)


class SharedCappedProvider(CappedProvider):
    def __init__(self, settings, store, journal: Path, budget: SharedBudget):
        super().__init__(settings, store, journal, budget.limit)
        self.budget = budget

    def reserve(self, stage: str) -> None:
        if self.budget.used >= self.budget.limit:
            raise RuntimeError(f"已达本次脚本共享调用上限 {self.budget.limit} 次。")
        self.budget.used += 1
        self.count += 1
        with self.journal.open("a", encoding="utf-8") as log:
            print(f"{self.budget.used}/{self.budget.limit} {stage}", file=log)
        print(f"  {self.budget.used}/{self.budget.limit} {stage}", flush=True)


def _failed_calls_summary(store: Store, wid: str) -> list[dict]:
    rows = store.rows(
        "SELECT stage, model, latency_ms, created_at FROM llm_calls WHERE workspace_id=? AND success=0 ORDER BY rowid ASC",
        (wid,),
    )
    return [
        {"stage": r["stage"], "model": r["model"], "latency_ms": r["latency_ms"], "created_at": r["created_at"]}
        for r in rows
    ]


def run_strategy(
    strategy: str,
    fixture: dict,
    config: dict,
    temp_dir: Path,
    seed: int,
    budget: SharedBudget,
    *,
    provider_factory=None,
) -> dict:
    store = Store(temp_dir / f"{strategy}.sqlite3")
    settings = Settings(temp_dir)
    provider = (
        provider_factory(settings, store, temp_dir / f"{strategy}-attempts.log", budget)
        if provider_factory
        else SharedCappedProvider(settings, store, temp_dir / f"{strategy}-attempts.log", budget)
    )
    service = ChatService(store, provider, settings)
    ws = store.create_workspace(
        f"eval-{strategy}",
        strategy,
        holistic_mode=("standard" if strategy == "holistic" else None),
    )
    wid = ws["id"]
    origin = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda space_id: (origin + timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()

    run_cfg = {k: v for k, v in config.items() if not k.startswith("_")}
    build_turns = []
    turn_idx = 0
    for sess in fixture["sessions"]:
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (sess["day"], wid))
        sid = store.create_session(wid, sess["title"])["id"]
        for msg in sess["messages"]:
            turn_idx += 1
            res = service.chat(wid, sid, ChatInput(content=msg, request_id=uid()), config_override=run_cfg)
            dbg = res.get("debug") or {}
            build_turns.append({
                "turn": turn_idx,
                "day": sess["day"],
                "warnings": dbg.get("warnings") or [],
                "calls": dbg.get("calls") or [],
                "profile_signals": store.rows(
                    """SELECT signal,scope,explicit,origin FROM profile_signals
                       WHERE message_id=(SELECT user_message_id FROM turns WHERE id=?)""",
                    (res["turn_id"],),
                ),
            })

    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (fixture["advance_to_day"], wid))
    archived_ids = service.memory.maintain(wid, 0)

    final_review_warnings: list[str] = []
    if strategy == "holistic":
        rev_out = service.review_holistic(wid, force=True, config_override=run_cfg)
        final_review_warnings = rev_out.get("warnings") or []

    build_usage = usage(store, wid)
    build_failures = _failed_calls_summary(store, wid)
    holistic_snapshot = service.holistic.get_state(wid) if strategy == "holistic" else None
    profile_snapshot = overview(store, wid) if strategy == "lifecycle" else []
    cards_snapshot = [
        {k: m[k] for k in ("id", "kind", "status", "content", "strength", "importance", "created_at")}
        for m in service.memory.list(wid)
    ]

    # Snapshot DB per probe so all probes remain strictly independent, and record full per-probe usage & failures.
    base_db = temp_dir / f"{strategy}.sqlite3"
    probe_results = []
    probe_attempts = 0
    probe_failures = []
    for idx, probe in enumerate(fixture["probes"]):
        probe_db = temp_dir / f"{strategy}-probe-{idx}.sqlite3"
        probe_db.write_bytes(base_db.read_bytes())
        p_store = Store(probe_db)
        p_store.now = lambda space_id: (origin + timedelta(days=p_store.workspace(space_id)["clock_days"])).isoformat()
        pre_probe_max = p_store.one("SELECT COALESCE(MAX(rowid), 0) AS m FROM llm_calls WHERE workspace_id=?", (wid,))["m"]
        p_provider = (
            provider_factory(settings, p_store, temp_dir / f"{strategy}-probe-{idx}.log", budget)
            if provider_factory
            else SharedCappedProvider(settings, p_store, temp_dir / f"{strategy}-probe-{idx}.log", budget)
        )
        p_service = ChatService(p_store, p_provider, settings)
        sid = p_store.create_session(wid, f"probe-{idx}")["id"]
        out = p_service.chat(
            wid, sid, ChatInput(content=probe["query"], request_id=f"probe-{seed}-{idx}-{strategy}",
                                history_mode=probe.get("history_mode", "auto")),
            config_override=run_cfg, skip_extract=True,
        )
        probe_attempts += p_provider.count
        p_calls = p_store.rows(
            "SELECT stage, model, input_tokens, output_tokens, latency_ms, success, created_at FROM llm_calls WHERE workspace_id=? AND rowid>? ORDER BY rowid ASC",
            (wid, pre_probe_max),
        )
        p_failed = [
            {"probe_id": probe["id"], "stage": c["stage"], "latency_ms": c["latency_ms"]}
            for c in p_calls if not c["success"]
        ]
        probe_failures.extend(p_failed)
        probe_results.append({
            "id": probe["id"],
            "name": probe["name"],
            "query": probe["query"],
            "reply": out["message"]["content"],
            "context": out["debug"]["memory_context"],
            "past_policy": out["debug"]["past_policy"],
            "memory_bytes": out["debug"]["memory_bytes"],
            "profile": out["debug"].get("profile"),
            "holistic": out["debug"].get("holistic"),
            "selected_count": len(out["debug"].get("selected_memories") or []),
            "warnings": out["debug"].get("warnings") or [],
            "calls": p_calls,
            "failed_calls": p_failed,
        })

    build_calls_total = sum(u["calls"] for u in build_usage)
    build_calls_ok = sum(u["succeeded"] for u in build_usage)
    probe_calls_total = sum(len(p["calls"]) for p in probe_results)
    probe_calls_ok = sum(sum(1 for c in p["calls"] if c["success"]) for p in probe_results)

    return {
        "strategy": strategy,
        "profile_snapshot": profile_snapshot,
        "attempts": provider.count + probe_attempts,
        "build_summary": {
            "calls": build_calls_total,
            "succeeded": build_calls_ok,
            "failed": build_calls_total - build_calls_ok,
            "failures": build_failures,
            "warnings": [
                {"turn": t["turn"], "day": t["day"], "warnings": t["warnings"]}
                for t in build_turns if t["warnings"]
            ],
            "final_review_warnings": final_review_warnings,
        },
        "probe_summary": {
            "calls": probe_calls_total,
            "succeeded": probe_calls_ok,
            "failed": probe_calls_total - probe_calls_ok,
            "failures": probe_failures,
        },
        "build_usage": build_usage,
        "build_turns": build_turns,
        "archived_on_maintain": archived_ids,
        "archived_card_count": sum(1 for c in cards_snapshot if c["status"] == "archived"),
        "active_card_count": sum(1 for c in cards_snapshot if c["status"] == "active"),
        "cards": cards_snapshot,
        "holistic_state": holistic_snapshot,
        "probes": probe_results,
    }


def _build_holistic_base(
    fixture: dict,
    config: dict,
    temp_dir: Path,
    budget: SharedBudget,
    *,
    provider_factory=None,
) -> tuple[Path, str, dict, list[dict], list[str], list[dict]]:
    temp_dir.mkdir(parents=True, exist_ok=True)
    db_path = temp_dir / "holistic_ablation_base.sqlite3"
    store = Store(db_path)
    settings = Settings(temp_dir)
    provider = (
        provider_factory(settings, store, temp_dir / "ablation-build.log", budget)
        if provider_factory
        else SharedCappedProvider(settings, store, temp_dir / "ablation-build.log", budget)
    )
    service = ChatService(store, provider, settings)
    ws = store.create_workspace("ablation-holistic", "holistic", holistic_mode="standard")
    wid = ws["id"]
    origin = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda space_id: (origin + timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()

    run_cfg = {k: v for k, v in config.items() if not k.startswith("_")}
    build_warnings = []
    for sess in fixture["sessions"]:
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (sess["day"], wid))
        sid = store.create_session(wid, sess["title"])["id"]
        for msg in sess["messages"]:
            turn = service.chat(wid, sid, ChatInput(content=msg, request_id=uid()), config_override=run_cfg)
            build_warnings.extend(turn["debug"]["warnings"])

    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (fixture["advance_to_day"], wid))
    service.memory.maintain(wid, 0)
    rev_out = service.review_holistic(wid, force=True, config_override=run_cfg)
    build_usage = usage(store, wid)
    build_failures = _failed_calls_summary(store, wid)
    return db_path, wid, service.holistic.get_state(wid), build_usage, build_warnings + (rev_out.get("warnings") or []), build_failures


def run_ablation(
    ablation: str,
    fixture: dict,
    config: dict,
    temp_dir: Path,
    seed: int,
    budget: SharedBudget,
    *,
    provider_factory=None,
) -> dict:
    """运行严格单变量受控消融（notes 或 mention）。"""
    assert ablation in {"notes", "mention"}
    base_db, wid, h_state, build_usage, rev_warnings, build_failures = _build_holistic_base(
        fixture, config, temp_dir, budget, provider_factory=provider_factory,
    )
    origin = datetime(2026, 1, 1, 12, 0, 0)
    run_cfg = {k: v for k, v in config.items() if not k.startswith("_")}
    run_cfg["holistic_tool_lookup"] = False  # 固定检索命中以保证严格单变量控制
    settings = Settings(temp_dir)

    cond_names = ("with_notes", "without_notes") if ablation == "notes" else ("free", "restrained")
    per_cond = {c: [] for c in cond_names}
    comparisons = []
    lookup_calls = []

    for idx, probe in enumerate(fixture["probes"]):
        # 先在冻结快照上仅执行一次检索，两组严格共享完全相同的检索结果与活跃卡片
        snap_db = temp_dir / f"ablation-{ablation}-probe-{idx}-lookup.sqlite3"
        snap_db.write_bytes(base_db.read_bytes())
        lk_store = Store(snap_db)
        lk_store.now = lambda space_id: (origin + timedelta(days=lk_store.workspace(space_id)["clock_days"])).isoformat()
        lk_provider = (
            provider_factory(settings, lk_store, temp_dir / f"ablation-lk-{idx}.log", budget)
            if provider_factory
            else SharedCappedProvider(settings, lk_store, temp_dir / f"ablation-lk-{idx}.log", budget)
        )
        lk_service = ChatService(lk_store, lk_provider, settings)
        active_cards = lk_service.holistic.eligible_cards(wid, lk_service.memory, include_archived=False)
        mode = probe.get("history_mode", "auto")
        lookup_id = f"lk-{seed}-{idx}"
        shared_lookup = lk_service.holistic.decide_and_lookup(
            wid, lookup_id, probe["query"], h_state, [], lk_provider, lk_service.memory, run_cfg,
            history_mode=mode,
        )
        lookup_calls.extend(lk_store.rows(
            "SELECT request_id,stage,model,input_tokens,output_tokens,latency_ms,success FROM llm_calls WHERE workspace_id=? AND request_id=?",
            (wid, lookup_id),
        ))

        if ablation == "notes":
            asm_with = lk_service.holistic.assemble_context(
                wid, probe["query"], h_state, [], shared_lookup, active_cards=active_cards, history_mode=mode,
            )
            # Freeze selection and truncation first. Removing notes must not
            # silently add fallback cards or allow a longer tail in the control.
            start, end = asm_with.get("note_span", (0, 0))
            original = asm_with["context"]
            bare = original[:start] + original[end:]
            asm_without = {
                **asm_with, "context": bare, "total_chars": len(bare), "note_span": (start, start),
                "used_sections": [s for s in asm_with["used_sections"] if s not in BLOCK_CAPS],
                "budget_used": {k: 0 if k in BLOCK_CAPS else v for k, v in asm_with["budget_used"].items()},
            }
            mp = asm_with["mention_policy"]
            full = build_v2_messages(probe["query"], [], original, mention_policy=mp)
            masked = build_v2_messages(probe["query"], [], bare, mention_policy=mp)
            if end > start:
                assert full[0]["content"].count(original[start:end]) == 1
                full[0]["content"] = full[0]["content"].replace(original[start:end], "", 1)
            assert full == masked, "Unexpected difference outside the four notes"
            pairs = [("with_notes", asm_with, asm_with["mention_policy"]), ("without_notes", asm_without, asm_with["mention_policy"])]
            comparisons.append({
                "probe_id": probe["id"],
                "input_chars_with_notes": len(asm_with["context"]),
                "input_chars_without_notes": len(asm_without["context"]),
                "input_chars_diff": len(asm_with["context"]) - len(asm_without["context"]),
                "prompt_equal_except_notes": True,
                "intervention_applied": end > start,
                "shared_lookup_hits": len(shared_lookup.get("hits") or []),
            })
        else:
            asm_free = lk_service.holistic.assemble_context(
                wid, probe["query"], h_state, [], shared_lookup,
                active_cards=active_cards, forced_mention_policy="free", history_mode=mode,
            )
            asm_restrained = lk_service.holistic.assemble_context(
                wid, probe["query"], h_state, [], shared_lookup,
                active_cards=active_cards, forced_mention_policy="restrained", history_mode=mode,
            )
            # 固定相同历史材料，仅替换 mention_policy 一句；程序核对占位替换后其余 prompt 完全一致
            msgs_free = build_v2_messages(probe["query"], [], asm_free["context"], mention_policy=asm_free["mention_policy"])
            msgs_res = build_v2_messages(probe["query"], [], asm_restrained["context"], mention_policy=asm_restrained["mention_policy"])
            norm_free = msgs_free[0]["content"].replace(MENTION_POLICIES["free"], "<<MENTION_POLICY>>")
            norm_res = msgs_res[0]["content"].replace(MENTION_POLICIES["restrained"], "<<MENTION_POLICY>>")
            prompt_equal = (norm_free == norm_res) and (msgs_free[1:] == msgs_res[1:])
            assert prompt_equal, f"Mention ablation prompt mismatch on probe {probe['id']}"
            applied = (asm_free["mention_policy"], asm_restrained["mention_policy"]) == cond_names
            if applied:
                assert msgs_free != msgs_res and all(
                    msgs[0]["content"].count(MENTION_POLICIES[policy]) == 1
                    for msgs, policy in zip((msgs_free, msgs_res), cond_names)
                )
            pairs = [("free", asm_free, asm_free["mention_policy"]), ("restrained", asm_restrained, asm_restrained["mention_policy"])]
            comparisons.append({
                "probe_id": probe["id"],
                "prompt_equal_except_mention_policy": prompt_equal,
                "intervention_applied": applied,
                "effective_policies": [asm_free["mention_policy"], asm_restrained["mention_policy"]],
                "context_chars": len(asm_free["context"]),
            })

        for cond, asm, mp in pairs:
            c_db = temp_dir / f"ablation-{ablation}-{idx}-{cond}.sqlite3"
            c_db.write_bytes(base_db.read_bytes())
            c_store = Store(c_db)
            c_store.now = lambda space_id: (origin + timedelta(days=c_store.workspace(space_id)["clock_days"])).isoformat()
            pre_max = c_store.one("SELECT COALESCE(MAX(rowid), 0) AS m FROM llm_calls WHERE workspace_id=?", (wid,))["m"]
            c_provider = (
                provider_factory(settings, c_store, temp_dir / f"ablation-{idx}-{cond}.log", budget)
                if provider_factory
                else SharedCappedProvider(settings, c_store, temp_dir / f"ablation-{idx}-{cond}.log", budget)
            )
            c_cfg = {
                **run_cfg,
                "mention_policy": mp,
                "demo_holistic_info": {
                    "hits": shared_lookup.get("hits") or [],
                    "current_only": asm.get("past_policy") == "current_only",
                    "implicit_only": asm.get("past_policy") == "implicit_only",
                },
            }
            req_id = f"ab-{seed}-{idx}-{cond}"
            # Send the exact audited input. A conditional style rewrite would
            # introduce a second variable after the prompt equality check.
            messages = build_v2_messages(probe["query"], [], asm["context"], mention_policy=mp)
            if c_cfg["provider"] == "api":
                reply = strip_accidental_tags(c_provider.complete(wid, req_id, "reply", messages, c_cfg))
            else:
                reply = c_provider.reply(wid, req_id, probe["query"], [], asm["context"], [], c_cfg)
            p_calls = c_store.rows(
                "SELECT stage, model, input_tokens, output_tokens, latency_ms, success, created_at FROM llm_calls WHERE workspace_id=? AND rowid>? ORDER BY rowid ASC",
                (wid, pre_max),
            )
            per_cond[cond].append({
                "id": probe["id"],
                "name": probe["name"],
                "query": probe["query"],
                "reply": reply,
                "context": asm["context"],
                "context_chars": len(asm["context"]),
                "prompt": messages,
                "mention_policy": mp,
                "holistic": asm,
                "calls": p_calls,
                "failed_calls": [c for c in p_calls if not c["success"]],
            })

    build_calls_total = sum(u["calls"] for u in build_usage)
    build_calls_ok = sum(u["succeeded"] for u in build_usage)
    runs = {}
    for cond in cond_names:
        probes = per_cond[cond]
        p_total = sum(len(p["calls"]) for p in probes)
        p_ok = sum(sum(1 for c in p["calls"] if c["success"]) for p in probes)
        runs[cond] = {
            "strategy": f"holistic:{ablation}:{cond}",
            "build_summary": {
                "calls": build_calls_total,
                "succeeded": build_calls_ok,
                "failed": build_calls_total - build_calls_ok,
                "failures": build_failures,
                "final_review_warnings": rev_warnings,
            },
            "probe_summary": {
                "calls": p_total,
                "succeeded": p_ok,
                "failed": p_total - p_ok,
                "failures": [f for p in probes for f in p["failed_calls"]],
            },
            "probes": probes,
        }
    shared = {"build_failed": build_calls_total - build_calls_ok, "build_usage": build_usage,
              "build_warnings": rev_warnings, "lookup_calls": lookup_calls,
              "lookup_failed": sum(not c["success"] for c in lookup_calls)}
    failures = shared["build_failed"] + shared["lookup_failed"] + sum(
        r["probe_summary"]["failed"] for r in runs.values()
    )
    return {"ablation": ablation, "conditions": list(cond_names), "comparisons": comparisons,
            "runs": runs, "holistic_state": h_state, "shared_summary": shared, "total_failed_calls": failures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--with-embeddings", action="store_true", help="两组都启用已配置的向量服务，仅与 --live 合用")
    parser.add_argument("--ablation", choices=["product", "notes", "mention"], default="product")
    parser.add_argument("--max-calls", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--fixture", type=Path, default=ROOT / "experiments/holistic_eval.json")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    raw = args.fixture.read_bytes()
    fixture = json.loads(raw)
    target = args.output or (ROOT / "artifacts" / f"holistic-{args.ablation}-{'live' if args.live else 'offline'}-{datetime.now():%Y%m%d-%H%M%S-%f}")
    target.mkdir(parents=True, exist_ok=False)
    print(target, flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings() if args.live else Settings(tmp_path)
        config = settings.snapshot()
        if args.with_embeddings and (not args.live or not config.get("embedding_model")):
            parser.error("--with-embeddings 需要 --live 和已配置的向量模型")
        if args.live and (config["provider"] != "api" or not config["model"]):
            parser.error("请在本地设置中配置真实对话模型，或去掉 --live 跑离线检查。")
        config.update(
            provider="api" if args.live else "demo",
            persona_mode="v2_banter",
            temperature=0.7,
            embedding_model=config["embedding_model"] if args.with_embeddings else "",
            proactive_enabled=False,
            digital_life_enabled=False,
            llm_memory_selector=False,
            sync_holistic_review=True,
        )
        budget = SharedBudget(args.max_calls if args.live else 0)
        comparisons = None
        if args.ablation == "product":
            cond_pair = ["lifecycle", "holistic"]
            runs = {}
            for strat in cond_pair:
                runs[strat] = run_strategy(strat, fixture, config, tmp_path, args.seed, budget)
                bs = runs[strat]["build_summary"]
                ps = runs[strat]["probe_summary"]
                print(
                    f"{strat} attempts={runs[strat]['attempts']} | "
                    f"build={bs['succeeded']}/{bs['calls']} (failed={bs['failed']}) | "
                    f"probe={ps['succeeded']}/{ps['calls']} (failed={ps['failed']}) | "
                    f"archived={runs[strat]['archived_card_count']}/{len(runs[strat]['cards'])}",
                    flush=True,
                )
        else:
            ab = run_ablation(args.ablation, fixture, config, tmp_path, args.seed, budget)
            cond_pair = ab["conditions"]
            runs = ab["runs"]
            comparisons = ab["comparisons"]
            for cond in cond_pair:
                ps = runs[cond]["probe_summary"]
                print(f"{args.ablation}:{cond} probe={ps['succeeded']}/{ps['calls']} (failed={ps['failed']})", flush=True)

        assert budget.used <= (args.max_calls if args.live else 0)
        total_failed = ab["total_failed_calls"] if args.ablation != "product" else sum(
            r["build_summary"]["failed"] + r["probe_summary"]["failed"]
            for r in runs.values()
        )
        if args.ablation == "product":
            warnings = [msg for run in runs.values() for turn in run["build_turns"] + run["probes"]
                        for msg in turn["warnings"]]
            warnings += [msg for run in runs.values() for msg in run["build_summary"]["final_review_warnings"]]
        else:
            warnings = ab["shared_summary"]["build_warnings"]
        result = {
            "version": __version__,
            "ablation": args.ablation,
            "live": args.live,
            "model": config["model"] if args.live else "demo",
            "seed": args.seed,
            "max_calls": args.max_calls if args.live else 0,
            "fixture": str(args.fixture.relative_to(ROOT)) if args.fixture.is_relative_to(ROOT) else str(args.fixture),
            "fixture_sha256": hashlib.sha256(raw).hexdigest(),
            "total_attempts": budget.used,
            "total_failed_calls": total_failed,
            "warning_count": len(warnings),
            "shared_summary": ab["shared_summary"] if args.ablation != "product" else None,
            "embedding_model": config["embedding_model"],
            "comparisons": comparisons,
            "runs": runs,
        }
        (target / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        status_banner = (
            f"> ⚠️ 本次运行存在 {total_failed} 次模型调用失败，详见 `audit.json` 中 `build_summary` / `probe_summary`。"
            if total_failed
            else "> 本次运行记录的构建与提问阶段模型调用均无失败项（仍以 `audit.json` 原始明细为准）。"
        )
        if warnings:
            status_banner += f" 另有 {len(warnings)} 条处理告警，须先核对再解读。"
        blind_lines = [
            f"# v{__version__} 盲读对照（mode={args.ablation}: {cond_pair[0]} vs {cond_pair[1]}）",
            "",
            status_banner,
            "",
            "先阅读下方历史对话，再逐题选出更像“真正了解你、也有分寸的伙伴”的回答（可并列，也可都不选）。",
            "",
            "## 历史对话",
        ]
        for s in fixture["sessions"]:
            blind_lines.extend(f"- 第 {s['day']} 天：{m}" for m in s["messages"])
        blind_lines.append("")
        key_map = []
        rng = random.Random(args.seed)
        for idx, probe in enumerate(fixture["probes"]):
            order = list(cond_pair)
            rng.shuffle(order)
            blind_lines += [f"## 题目 {idx + 1}：{probe['query']}", ""]
            mapping = []
            for label, strat in zip("AB", order):
                p = runs[strat]["probes"][idx]
                blind_lines += [f"**{label}**　{p['reply']}", ""]
                mapping.append(f"{label}={strat}")
            key_map.append(f"- 题目 {idx + 1}（{probe['name']}）：{' ｜ '.join(mapping)}")
        (target / "blind.md").write_text("\n".join(blind_lines), encoding="utf-8")
        (target / "key.md").write_text("# 盲读答案对照\n\n" + "\n".join(key_map) + "\n", encoding="utf-8")
        print(f"完成（ablation={args.ablation}），共享上限内合计尝试 {budget.used}/{result['max_calls']} 次，失败 {total_failed} 次。结果见 {target}")


if __name__ == "__main__":
    main()
