"""路 B：分析"纯视觉答案"的题——词匹配找不到含答案词的 state 的题长什么样"""
import json
import sys

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from mm_eval import DATA
from mm_state_oracle import find_evidence_states, answer_terms

questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))

N = 50
found, not_found = [], []
for q in questions[:N]:
    traj_ids = haystack.get(q["id"], [])
    top, cov = find_evidence_states(q, traj_ids)
    terms = answer_terms(q["answer"])
    rec = {"qid": q["id"], "type": q["question_type"], "domain": q["domain"],
           "q": q["question"][:150].replace("\n", " "),
           "answer": q["answer"][:80], "coverage": cov, "terms": terms}
    (found if cov >= 0.99 else not_found).append(rec)

print(f"=== 词匹配覆盖率分布 (n={N}) ===")
full = sum(1 for q in questions[:N]
           if find_evidence_states(q, haystack.get(q["id"], []))[1] >= 0.99)
partial = sum(1 for q in questions[:N]
              if 0 < find_evidence_states(q, haystack.get(q["id"], []))[1] < 0.99)
zero = N - full - partial
print(f"  全覆盖 (1.0):   {full}")
print(f"  部分覆盖 (0-1): {partial}")
print(f"  零覆盖:         {zero}")

print(f"\n=== 按题型分布 ===")
by_type = {}
for r in found + not_found:
    by_type.setdefault(r["type"], [0, 0])
    by_type[r["type"]][0 if r["coverage"] >= 0.99 else 1] += 1
for t, (f, nf) in sorted(by_type.items()):
    print(f"  {t:25s} 找到={f} 找不到={nf}")

print(f"\n=== 词匹配找不到的题（前 15 道）===")
for r in not_found[:15]:
    print(f"\n[{r['qid']}] {r['type']} / {r['domain']}  coverage={r['coverage']:.2f}")
    print(f"  Q: {r['q']}")
    print(f"  A: {r['answer']}")
    print(f"  匹配词: {r['terms']}")

# 判断：答案词是否出现在任何 state 的 accessibility_tree 里（全文搜）
print(f"\n=== 全文搜索：答案词是否在 100 条轨迹的任何 a11y tree 里 ===")
trajs = {t["id"]: t for t in (json.loads(l) for l in open(f"{DATA}/trajectories.jsonl"))}
in_text, visual_only = 0, 0
for r in not_found:
    q = next(x for x in questions if x["id"] == r["qid"])
    terms = answer_terms(q["answer"])
    hit = False
    for tid in haystack.get(q["id"], []):
        t = trajs.get(tid)
        if not t:
            continue
        for s in t["states"]:
            txt = ((s.get("thought") or "") + (s.get("accessibility_tree") or "")).lower()
            if all(w in txt for w in terms):
                hit = True
                break
        if hit:
            break
    if hit:
        in_text += 1
    else:
        visual_only += 1
print(f"  答案词全在 a11y tree 里（只是 top-20 没排上）: {in_text}")
print(f"  答案词不全在任何 a11y tree 里（纯视觉答案）:   {visual_only}")

json.dump({"found": found, "not_found": not_found},
          open("/root/autodl-tmp/memory-curator-mm/runs/visual_only_analysis.json", "w"),
          ensure_ascii=False, indent=2)
print("\nANALYSIS_B_DONE")
