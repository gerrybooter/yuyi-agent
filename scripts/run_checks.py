"""离线机制重放：python scripts/run_checks.py。不会请求模型，不输出真人感分数。"""
import hashlib
import json
import sys
import tempfile
from datetime import datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from yuyi import __version__
from yuyi.memory import MemoryEngine, pack, relevance, CONTEXT_BYTES
from yuyi.models import Candidate
from yuyi.store import Store, uid


def run():
    fixture_path = ROOT / "experiments" / "trajectories.json"
    raw = fixture_path.read_bytes()
    fixture = json.loads(raw)
    output = ROOT / "artifacts"
    output.mkdir(exist_ok=True)
    rows, states = [],[]
    modes = ["all_notes", "relevance_only", "lifecycle", "lifecycle_without_habits"]
    with tempfile.TemporaryDirectory(prefix="replay-",dir=output) as temporary:
        for trajectory in fixture["trajectories"]:
            for mode in modes:
                store = Store(Path(temporary) / f"{trajectory['id']}-{mode}.sqlite3")
                workspace = store.create_workspace(trajectory["id"],"lifecycle" if mode.startswith("lifecycle") else "reference")
                wid = workspace["id"]
                base = datetime.fromisoformat(fixture["time_origin"])
                store.now = lambda space_id: (base+timedelta(days=store.workspace(space_id)["clock_days"])).isoformat()
                engine = MemoryEngine(store)
                session = store.create_session(wid)
                # 只处理 events；probes 在全部记忆构建之后才读取。
                for event in trajectory["events"]:
                    with store.connect() as db:
                        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?",(event["day"],wid))
                        message_id=uid()
                        db.execute("INSERT INTO messages VALUES(?,?,?,?,?,?,?)",(message_id,wid,session["id"],"user",event["text"],store.now(wid),uid()))
                    candidate = Candidate(**event["candidate"],evidence_quote=event["text"],confidence=1)
                    changed,rejected=engine.ingest(wid,message_id,[candidate])
                    assert not rejected
                    if event.get("event_id"):
                        source=store.one("SELECT id FROM memory_sources WHERE memory_id=? AND message_id=?",(changed[0],message_id))
                        engine.confirm_evidence(wid,changed[0],source["id"],event["event_id"])
                states.append({"trajectory":trajectory["id"],"mode":mode,"state_before_probes":[{k:m[k] for k in ['memory_key','base_strength','half_life_days','status']} for m in engine.list(wid)]})
                # 探针不写入 messages，既不抽取测试题，也不把答案放入记忆。
                for probe in trajectory["probes"]:
                    with store.connect() as db:
                        db.execute("UPDATE workspaces SET clock_days=? WHERE id=?",(probe["day"],wid))
                    if mode.startswith("lifecycle"):
                        context,selected=engine.retrieve(wid,probe["query"],include_habits=mode!="lifecycle_without_habits")
                    else:
                        memories=[m for m in engine.list(wid) if m["status"]=="active"]
                        if mode=="relevance_only":
                            memories=[m for m in memories if relevance(probe["query"],m)>=.13]
                            memories.sort(key=lambda m:relevance(probe["query"],m),reverse=True)
                        else:
                            memories.sort(key=lambda m:(m["importance"],m["created_at"]),reverse=True)
                        context,selected=pack(memories)
                    keys={m["memory_key"] for m in selected}
                    rows.append({"trajectory":trajectory["id"],"mode":mode,"query":probe["query"],"day":probe["day"],
                                 "selected_keys":sorted(keys),"expected_keys_present":sorted(keys & set(probe["expected_keys"])),
                                 "missing_expected_keys":sorted(set(probe["expected_keys"])-keys),
                                 "explicitly_unrelated_keys_injected":sorted(keys & set(probe["forbidden_keys"])),
                                 "context_bytes":len(context.encode()),"active_memories":sum(m["status"]=="active" for m in engine.list(wid)),
                                 "archived_memories":sum(m["status"]=="archived" for m in engine.list(wid))})
    result={"kind":"deterministic_mechanism_check","code_version":__version__,"fixture_version":fixture["version"],
            "input_sha256":hashlib.sha256(raw).hexdigest(),"time_origin":fixture["time_origin"],"memory_budget_utf8_bytes":CONTEXT_BYTES,
            "llm_calls":0,"notes":["all_notes 是完整笔记上限检查，不是 LLM 摘要基线。网页中的摘要模式需要真实模型另测。",
            "relevance_only 为本项目字串/主题检索参考，不是原文复现。",
            "轨迹与期望均为人工构造；不能据此宣称准确率、自然度或统计优势。",
            "数据和策略是开发检查用途，尚无独立测试集。"],"states":states,"probes":rows}
    target=output / "mechanism-checks.json"
    target.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding="utf-8")
    lifecycle=[r for r in rows if r["mode"]=="lifecycle"]
    assert all(not row["missing_expected_keys"] and not row["explicitly_unrelated_keys_injected"] for row in lifecycle)
    assert all(row["context_bytes"]<=CONTEXT_BYTES for row in rows)
    print(f"完成 {len(fixture['trajectories'])} 条开发轨迹、{len(modes)} 种条件、{len(rows)} 次检索探针。")
    print("生命周期条件的预设机制检查通过；模型调用次数为0，没有生成陪伴效果结论。")
    print(target)


if __name__ == "__main__":
    run()
