"""多会话对比脚本：比较整理摘要、无淡化检索与生命周期。

默认使用本地规则演示（0 模型调用，检查流程与上下文差异）：
    .\\.venv\\Scripts\\python.exe scripts\\compare_strategies.py
使用 --episode-fade binary 可重放原归档截断策略。

连接已保存的真实模型（如 DeepSeek）生成盲读对比表：
    .\\.venv\\Scripts\\python.exe scripts\\compare_strategies.py --live
"""
import argparse
import hashlib
import json
import random
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from yuyi.config import Settings
from yuyi.memory import CONTEXT_BYTES, format_memory_for_reply, pack, relevance
from yuyi.models import ChatInput
from yuyi.provider import Provider
from yuyi.persona import PERSONA_VERSIONS
from yuyi.service import ChatService
from yuyi.store import Store, uid

CONDITIONS = (
    ("summary", "B2：整理摘要（类 .md 快照）"),
    ("flat_retrieval", "A：无淡化基础检索"),
    ("lifecycle", "C：生命周期"),
)


def run_condition(
    cond_key: str, traj: dict, base_config: dict, temp_dir: Path,
    *, smooth_episode_fade: bool, seed: int,
) -> dict:
    store = Store(temp_dir / f"{traj['id']}-{cond_key}.sqlite3")
    settings = Settings(temp_dir)
    provider = Provider(settings, store)
    service = ChatService(store, provider, settings)

    ws_strategy = "summary" if cond_key == "summary" else "lifecycle"
    workspace = store.create_workspace(f"{traj['id']}-{cond_key}", ws_strategy)
    wid = workspace["id"]
    origin = datetime(2026, 1, 1, 12, 0, 0)
    store.now = lambda space_id: (origin + timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()

    config = dict(base_config)
    for sess_spec in traj["sessions"]:
        with store.connect() as db:
            db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (sess_spec["day"], wid))
        sess = store.create_session(wid, sess_spec["title"])
        for msg_text in sess_spec["messages"]:
            # 各组的历史回放沿用原准入规则，渐退只应用于冻结历史之后的探针。
            service.chat(
                wid, sess["id"], ChatInput(content=msg_text, request_id=uid()),
                config_override=config, smooth_episode_fade=False,
            )
            if cond_key == "flat_retrieval":
                # 恢复为活跃记录，并移除巩固印象，保留无淡化对照的定义。
                with store.connect() as db:
                    db.execute("UPDATE memories SET status='active' WHERE workspace_id=? AND status='archived'", (wid,))
                    db.execute("DELETE FROM memories WHERE workspace_id=? AND kind='impression'", (wid,))

    # 推进至测试探针日；探针本身在独立临时连接上只读运行，绝不污染历史记忆
    with store.connect() as db:
        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?", (traj["advance_to_day"], wid))
    if cond_key == "lifecycle":
        service.memory.maintain(wid, 0)

    probe_outputs = []
    use_embed = config.get("provider") == "api" and bool((config.get("embedding_model") or "").strip())
    for index, probe in enumerate(traj["probes"]):
        query = probe["query"]
        query_emb = None
        if use_embed and cond_key in {"flat_retrieval", "lifecycle"}:
            try:
                vecs = provider.embed(wid, uid(), [query], config)
                query_emb = vecs[0] if vecs else None
            except Exception:
                query_emb = None
        if cond_key == "summary":
            records = [m for m in service.memory.list(wid) if m["status"] == "active"]
            ws_row = store.workspace(wid)
            if ws_row["summary_dirty"]:
                records.sort(key=lambda m: (m["kind"] in {"habit", "impression"}, m["importance"], m["updated_at"]), reverse=True)
                _, summary_records = pack(records, budget=18000)
                context = provider.summarize(wid, uid(), summary_records, config)[:CONTEXT_BYTES]
                with store.connect() as db:
                    db.execute("UPDATE workspaces SET summary=?,summary_dirty=0 WHERE id=?", (context, wid))
            else:
                context = ws_row["summary"]
            selected = [m for m in records if m["content"] in context] if config["provider"] == "demo" else []
        elif cond_key == "flat_retrieval":
            memories = [
                m for m in service.memory.list(wid)
                if m["status"] in {"active", "archived"} and m["kind"] not in {"impression", "agent_stance"}
            ]
            scored = []
            for m in memories:
                rel = relevance(query, m, query_embedding=query_emb)
                if rel >= 0.13:
                    m["relevance"] = round(rel, 4)
                    scored.append(m)
            scored.sort(key=lambda m: m["relevance"], reverse=True)
            context, selected = pack(scored, budget=CONTEXT_BYTES)
        else:
            probe_seed = f"{seed}:{traj['id']}:{index}" if smooth_episode_fade else None
            _, selected = service.memory.retrieve(
                wid, query, budget=CONTEXT_BYTES, query_embedding=query_emb, episode_admission_seed=probe_seed,
            )
            context = format_memory_for_reply(selected, budget=CONTEXT_BYTES)

        reply_text = provider.reply(wid, uid(), query, [], context, selected, config)
        probe_outputs.append({
            "probe_name": probe["name"],
            "query": query,
            "context_bytes": len(context.encode("utf-8")),
            "context": context,
            "reply": reply_text,
        })

    usage = store.one("SELECT COUNT(*) AS calls, COALESCE(SUM(input_tokens),0) AS in_tok, COALESCE(SUM(output_tokens),0) AS out_tok FROM llm_calls WHERE workspace_id=?", (wid,))
    mem_counts = {r["status"]: r["count"] for r in store.rows("SELECT status, COUNT(*) AS count FROM memories WHERE workspace_id=? GROUP BY status", (wid,))}
    return {"condition": cond_key, "usage": usage, "memory_counts": mem_counts, "probes": probe_outputs}


def main():
    parser = argparse.ArgumentParser(description="比较整理摘要、无淡化检索与生命周期策略。")
    parser.add_argument("--live", action="store_true", help="使用本机已保存的真实 API 模型运行（会产生少量 API 调用）")
    parser.add_argument("--persona", choices=PERSONA_VERSIONS, default=None, help="覆盖对话性格与回复模式")
    parser.add_argument("--temperature", default=None, help="覆盖对话采样温度（数字如 0.7，或 default 表示跟随服务端默认）")
    parser.add_argument("--episode-fade", choices=("smooth", "binary"), default="smooth", help="采用概率淡出或原归档截断")
    parser.add_argument("--seed", type=int, default=42, help="盲读标签与记忆准入抽样的种子")
    args = parser.parse_args()

    real_settings = Settings().snapshot()
    if args.persona:
        real_settings["persona_mode"] = args.persona
    if args.temperature is not None:
        raw_temp = str(args.temperature).strip().lower()
        if raw_temp in {"default", "none", "null"}:
            real_settings["temperature"] = None
        else:
            temp_val = round(float(raw_temp), 2)
            if not (0.0 <= temp_val <= 2.0):
                raise SystemExit("--temperature 必须在 0.0 到 2.0 之间，或填 default。")
            real_settings["temperature"] = temp_val
    if args.live:
        if real_settings.get("provider") != "api" or not real_settings.get("model"):
            raise SystemExit("尚未在余忆中配置真实 API 模型。请先启动余忆在左下角完成模型设置，或去掉 --live 先跑规则检查。")
        config = real_settings
        temp_desc = config.get("temperature") if config.get("temperature") is not None else "服务端默认"
        mode_title = f"真实模型调用（模型：{config['model']}，temperature：{temp_desc}）"
    else:
        config = {**real_settings, "provider": "demo", "embedding_model": ""}
        mode_title = "本地规则演示（0 模型调用，仅核验注入上下文差异）"

    fixture_path = ROOT / "experiments" / "companion_trajectories.json"
    raw = fixture_path.read_bytes()
    fixture = json.loads(raw)
    out_dir = ROOT / "artifacts"
    out_dir.mkdir(exist_ok=True)

    rng = random.Random(args.seed)
    smooth_episode_fade = args.episode_fade == "smooth"
    fade_label = "单次经历概率淡出" if smooth_episode_fade else "原归档截断"
    conditions = [
        (key, f"{label}（{fade_label}）" if key == "lifecycle" else label)
        for key, label in CONDITIONS
    ]
    all_runs = {}
    with tempfile.TemporaryDirectory(prefix="compare-", dir=out_dir) as temp_str:
        temp_dir = Path(temp_str)
        for traj in fixture["trajectories"]:
            all_runs[traj["id"]] = {
                cond_key: run_condition(
                    cond_key, traj, config, temp_dir,
                    smooth_episode_fade=smooth_episode_fade, seed=args.seed,
                )
                for cond_key, _ in conditions
            }

    md_lines = [
        "# 余忆策略对比报告（整理摘要 vs. 无淡化检索 vs. 生命周期）",
        "",
        f"- 运行模式：{mode_title}",
        f"- 生命周期探针准入：{fade_label}，随机种子 `{args.seed}`",
        f"- 轨迹文件哈希：`{hashlib.sha256(raw).hexdigest()[:16]}`",
        f"- 统一跨会话记忆预算：`{CONTEXT_BYTES}` UTF-8 字节",
        "",
    ]
    key_map_lines = ["## 附录：盲读编号对应表（建议先看上方盲读完再核对）", ""]

    for traj in fixture["trajectories"]:
        tid = traj["id"]
        md_lines += [f"## 轨迹：{traj['title']}（测试日：第 {traj['advance_to_day']} 天）", ""]
        for cond_key, cond_label in conditions:
            run_data = all_runs[tid][cond_key]
            u = run_data["usage"]
            mc = run_data["memory_counts"]
            md_lines.append(f"- **{cond_label}**：活跃记忆 {mc.get('active', 0)} 条，归档 {mc.get('archived', 0)} 条；累计模型调用 {u['calls']} 次（输入 {u['in_tok']} / 输出 {u['out_tok']} tokens）")
        md_lines.append("")

        num_probes = len(traj["probes"])
        for p_idx in range(num_probes):
            probe_info = traj["probes"][p_idx]
            md_lines += [f"### 探针 {p_idx + 1}：{probe_info['name']}", f"> **用户输入**：{probe_info['query']}", ""]
            shuffled = list(conditions)
            rng.shuffle(shuffled)
            labels = ["候选甲", "候选乙", "候选丙"]
            mapping_desc = []
            for label, (cond_key, cond_name) in zip(labels, shuffled):
                p_out = all_runs[tid][cond_key]["probes"][p_idx]
                mapping_desc.append(f"{label}={cond_name}")
                md_lines += [
                    f"#### {label}（注入 {p_out['context_bytes']} 字节）",
                    f"- **助手回复**：{p_out['reply']}",
                    "<details><summary>展开查看本轮注入的记忆上下文</summary>",
                    "",
                    "```text",
                    p_out["context"] or "（未注入跨会话记忆）",
                    "```",
                    "</details>",
                    "",
                ]
            key_map_lines.append(f"- {traj['title']} · 探针 {p_idx + 1}：{' ｜ '.join(mapping_desc)}")

    md_lines += ["---", "", *key_map_lines, ""]
    report_path = out_dir / ("strategy-comparison.md" if smooth_episode_fade else "strategy-comparison-binary.md")
    report_path.write_text("\n".join(md_lines), encoding="utf-8")
    print(f"对比完成（{mode_title}），报告已生成：{report_path}")


if __name__ == "__main__":
    main()
