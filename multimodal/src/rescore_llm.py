"""用 LLM judge 重打分 MemLens 容量地图的所有预测"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from judge_eval import call_judge, build_prompt, API_KEY

DATA = "/root/autodl-tmp/memory-curator-mm/data/memlens"
RUNS = "/root/autodl-tmp/memory-curator-mm/runs/memlens"
JUDGE_MODEL = "qwen3.5-plus"

qs = {q["question_id"]: q for q in json.load(open(f"{DATA}/dataset_32k.json"))}
CONDS = ["noctx", "text_only", "full", "oracle_txt", "oracle_img"]


def rescore(cond):
    path = f"{RUNS}/{cond}_n60.jsonl"
    recs = [json.loads(l) for l in open(path)]
    prompts = [build_prompt(qs[r["qid"]]).replace("{pred}", r["pred"]) for r in recs]
    with ThreadPoolExecutor(6) as ex:
        outs = list(ex.map(lambda p: call_judge(JUDGE_MODEL, p), prompts))
    for r, (score, _) in zip(recs, outs):
        r["llm_score"] = score
    with open(f"{RUNS}/{cond}_n60_judged.jsonl", "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return cond, recs


t0 = time.time()
results = {}
with ThreadPoolExecutor(5) as ex:
    for cond, recs in ex.map(rescore, CONDS):
        results[cond] = recs
print(f"judged in {time.time()-t0:.0f}s\n")

print(f"{'cond':12s} {'substring':>10s} {'llm_judge':>10s}   IE    KU    MSR   TR")
print("-" * 70)
for cond in CONDS:
    recs = results[cond]
    sub = sum(r["score"] for r in recs) / len(recs)
    llm = sum(r["llm_score"] for r in recs if r["llm_score"] >= 0) / len(recs)
    by_t = {}
    for r in recs:
        by_t.setdefault(r["qtype"], []).append(r["llm_score"])
    row = f"{cond:12s} {sub:10.3f} {llm:10.3f}  "
    for t in ["information_extraction", "knowledge_update", "multi_session_reasoning", "temporal_reasoning"]:
        v = by_t.get(t, [0])
        row += f"{sum(v)/len(v):.2f}  "
    print(row)

# 不一致样本
print("\n=== substring 与 llm_judge 不一致的样本 ===")
for cond in CONDS:
    diff = [r for r in results[cond] if r["score"] != r["llm_score"]]
    if diff:
        print(f"\n{cond}: {len(diff)} 处")
        for r in diff[:3]:
            print(f"  [{r['qtype'][:12]}] sub={r['score']} llm={r['llm_score']} gold={r['gold'][:40]!r} pred={r['pred'][:50]!r}")
print("\nRESCORE_LLM_DONE")
