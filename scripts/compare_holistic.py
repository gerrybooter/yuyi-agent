"""同剧本、同模型对比 v0.4.0（lifecycle）与 v0.5.0（holistic 整体认识协同）。

默认离线（0 费用，检查上下文、翻库与四块整体认识结构）：
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py
真实模型对照（使用公开合成剧本，不触碰个人聊天库）：
    .\\.venv\\Scripts\\python.exe scripts\\compare_holistic.py --live --max-calls 44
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
from yuyi.service import ChatService
from yuyi.store import Store, uid


def run_strategy(strategy: str, fixture: dict, config: dict, temp_dir: Path, seed: int) -> dict:
    store = Store(temp_dir / f"{strategy}.sqlite3")
    settings = Settings(temp_dir)
    provider = CappedProvider(settings, store, temp_dir / f"{strategy}-attempts.log", config["_max_calls"])
    service = ChatService(store, provider, settings)
    ws = store.create_workspace(f"eval-{strategy}", strategy)
    wid = ws["id"]
    origin = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda space_id: (origin + timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()

    run_cfg = {k: v for k, v in config.items() if not k.startswith("_")}
    for sess in fixture["sessions"]:
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (sess["day"], wid))
        sid = store.create_session(wid, sess["title"])["id"]
        for msg in sess["messages"]:
            service.chat(wid, sid, ChatInput(content=msg, request_id=uid()), config_override=run_cfg)

    if strategy == "holistic":
        service.review_holistic(wid, force=True, config_override=run_cfg)

    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (fixture["advance_to_day"], wid))
    service.memory.maintain(wid, 0)

    holistic_snapshot = service.holistic.get_state(wid) if strategy == "holistic" else None
    cards_snapshot = [
        {k: m[k] for k in ("id", "kind", "status", "content", "strength", "importance")}
        for m in service.memory.list(wid)
    ]

    # Evaluate each probe in a fresh session (non-mutating: snapshot DB copy per probe so probes stay independent)
    base_db = temp_dir / f"{strategy}.sqlite3"
    probe_results = []
    for idx, probe in enumerate(fixture["probes"]):
        probe_db = temp_dir / f"{strategy}-probe-{idx}.sqlite3"
        probe_db.write_bytes(base_db.read_bytes())
        p_store = Store(probe_db)
        p_store.now = lambda space_id: (origin + timedelta(days=p_store.workspace(space_id)["clock_days"])).isoformat()
        p_provider = CappedProvider(settings, p_store, temp_dir / f"{strategy}-probe-{idx}.log", max(1, config["_max_calls"] - provider.count))
        p_service = ChatService(p_store, p_provider, settings)
        sid = p_store.create_session(wid, f"probe-{idx}")["id"]
        out = p_service.chat(
            wid, sid, ChatInput(content=probe["query"], request_id=f"probe-{seed}-{idx}-{strategy}"),
            config_override=run_cfg, skip_extract=True,
        )
        provider.count += p_provider.count
        probe_results.append({
            "id": probe["id"],
            "name": probe["name"],
            "query": probe["query"],
            "reply": out["message"]["content"],
            "context": out["debug"]["memory_context"],
            "memory_bytes": out["debug"]["memory_bytes"],
            "profile": out["debug"].get("profile"),
            "holistic": out["debug"].get("holistic"),
            "selected_count": len(out["debug"].get("selected_memories") or []),
            "warnings": out["debug"].get("warnings") or [],
        })

    return {
        "strategy": strategy,
        "attempts": provider.count,
        "build_usage": usage(store, wid),
        "cards": cards_snapshot,
        "holistic_state": holistic_snapshot,
        "probes": probe_results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    parser.add_argument("--max-calls", type=int, default=44)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()

    raw = (ROOT / "experiments/holistic_eval.json").read_bytes()
    fixture = json.loads(raw)
    target = args.output or (ROOT / "artifacts" / f"holistic-{'live' if args.live else 'offline'}-{datetime.now():%Y%m%d-%H%M%S-%f}")
    target.mkdir(parents=True, exist_ok=False)
    print(target, flush=True)

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        settings = Settings() if args.live else Settings(tmp_path)
        config = settings.snapshot()
        if args.live and (config["provider"] != "api" or not config["model"]):
            parser.error("请在本地设置中配置真实对话模型，或去掉 --live 跑离线检查。")
        config.update(
            provider="api" if args.live else "demo",
            persona_mode="v2_banter",
            temperature=0.7,
            embedding_model="",
            proactive_enabled=False,
            digital_life_enabled=False,
            llm_memory_selector=False,
            _max_calls=args.max_calls if args.live else 0,
        )
        per_strategy_cap = (args.max_calls // 2) if args.live else 0
        runs = {}
        for strat in ("lifecycle", "holistic"):
            cfg = {**config, "_max_calls": per_strategy_cap + (4 if strat == "holistic" and args.live else 0)}
            runs[strat] = run_strategy(strat, fixture, cfg, tmp_path, args.seed)
            print(strat, "attempts:", runs[strat]["attempts"], flush=True)

        result = {
            "version": __version__,
            "live": args.live,
            "model": config["model"] if args.live else "demo",
            "seed": args.seed,
            "fixture_sha256": hashlib.sha256(raw).hexdigest(),
            "total_attempts": sum(r["attempts"] for r in runs.values()),
            "runs": runs,
        }
        (target / "audit.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")

        blind_lines = [
            "# v0.4.0（lifecycle）vs v0.5.0（holistic）同剧本盲读对比",
            "",
            "先阅读下方五天历史，再逐题选出你觉得更像“真正了解你的伙伴”的回答（可并列，也可都不选）。",
            "",
            "## 历史对话",
        ]
        for s in fixture["sessions"]:
            blind_lines.extend(f"- 第 {s['day']} 天：{m}" for m in s["messages"])
        blind_lines.append("")
        key_map = []
        rng = random.Random(args.seed)
        for idx, probe in enumerate(fixture["probes"]):
            order = ["lifecycle", "holistic"]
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
        print(f"完成，合计尝试 {result['total_attempts']} 次。结果见 {target}")


if __name__ == "__main__":
    main()
