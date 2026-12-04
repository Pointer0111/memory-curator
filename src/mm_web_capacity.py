"""web 域容量地图补充：同一批 web 题上跑三个对照
  A. state_oracle 纯文本（无截图）—— 文本证据的基线
  B. state_oracle + 截图 —— 已有 0.260，这次作为对照重跑确认
  C. no_context_web —— web 域零知识
三者差距 = 视觉证据的边际贡献 + 证据定位的边际贡献
"""
import json
import os
import sys
import time

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from mm_eval import DATA, SCREENSHOT_DIR, call_api_vl, extract_boxed
from mm_state_oracle import find_evidence_states
from mm_rescore import official_eval
from mm_subsets import subset_web

questions = subset_web()[:50]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))


def build(q, with_images):
    traj_ids = haystack.get(q["id"], [])
    top, cov = find_evidence_states(q, traj_ids)
    if not top:
        return None, [], 0
    parts, images = [], []
    for c, tid, s in top:
        part = f"--- Step {s.get('step')} | URL: {s.get('url', '')[:100]} ---\n"
        if s.get("thought"):
            part += f"Thought: {s['thought'][:400]}\n"
        if s.get("accessibility_tree"):
            part += f"Page:\n{s['accessibility_tree'][:3000]}\n"
        parts.append(part)
        if with_images and s.get("screenshot"):
            p = os.path.join(SCREENSHOT_DIR, s["screenshot"])
            if os.path.exists(p) and len(images) < 8:
                images.append(p)
    return "\n".join(parts)[:30000], images, cov


def run(cond, with_images, with_evidence):
    results = []
    t0 = time.time()
    for qi, q in enumerate(questions):
        if with_evidence:
            evidence, images, cov = build(q, with_images)
            if evidence is None:
                results.append({"qid": q["id"], "question_type": q["question_type"], "score": 0, "coverage": 0})
                continue
        else:
            evidence, images, cov = "No evidence available.", [], 0
        prompt = (f"Answer based on the evidence. Be concise. "
                  f"If not in evidence, output \\boxed{{UNKNOWN}}.\n\n"
                  f"Evidence:\n{evidence}\n\nQuestion: {q['question']}\n\nFinal answer in \\boxed{{}}:")
        ans = call_api_vl("qwen3-vl-plus", prompt, images, max_tokens=2048)
        score = official_eval(extract_boxed(ans), q["answer"], q.get("eval_function", ""))
        results.append({"qid": q["id"], "question_type": q["question_type"],
                        "score": score, "coverage": cov, "pred": extract_boxed(ans)[:60]})
        if (qi + 1) % 10 == 0:
            print(f"[{cond} {qi+1}/50] avg={sum(r['score'] for r in results)/len(results):.3f} ({time.time()-t0:.0f}s)", flush=True)
    avg = sum(r["score"] for r in results) / len(results)
    print(f"\n=== {cond} (n=50) === Overall: {avg:.3f}")
    by_type = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r["score"])
    for t, ss in sorted(by_type.items()):
        print(f"  {t:25s} {sum(ss)/len(ss):.3f} (n={len(ss)})")
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/web_{cond}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"{cond.upper()}_DONE")


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "txt":
        run("oracle_txt", False, True)
    elif which == "noctx":
        run("noctx", False, False)
