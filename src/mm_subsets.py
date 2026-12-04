"""路 1 + 路 3 并行：在 LME-V2 的不同子集上重跑 state_oracle+截图
路 1：web 域全部题
路 3：enterprise 域中 static-environment + dynamic-environment + procedure（排除 -abs 和多选题）
多选题识别：答案是单个字母 A-Z
"""
import json
import re
import sys
import time

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from mm_eval import DATA, SCREENSHOT_DIR, call_api_vl, extract_boxed
from mm_state_oracle import find_evidence_states
from mm_rescore import official_eval

questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))


def is_mcq(answer):
    return bool(re.fullmatch(r"\s*[A-Z]\s*", answer))


def subset_web():
    return [q for q in questions if q["domain"] == "web"]


def subset_memory_q():
    ok_types = {"static-environment", "dynamic-environment", "procedure", "errors-gotchas"}
    return [q for q in questions if q["domain"] == "enterprise"
            and q["question_type"] in ok_types and not is_mcq(q["answer"])]


def run(qs, tag, n):
    qs = qs[:n]
    results = []
    t0 = time.time()
    for qi, q in enumerate(qs):
        traj_ids = haystack.get(q["id"], [])
        top, cov = find_evidence_states(q, traj_ids)
        if not top:
            results.append({"qid": q["id"], "question_type": q["question_type"],
                            "score": 0, "coverage": 0})
            continue
        parts, images = [], []
        for c, tid, s in top:
            part = f"--- Step {s.get('step')} | URL: {s.get('url', '')[:100]} ---\n"
            if s.get("thought"):
                part += f"Thought: {s['thought'][:400]}\n"
            if s.get("accessibility_tree"):
                part += f"Page:\n{s['accessibility_tree'][:3000]}\n"
            parts.append(part)
            p = os.path.join(SCREENSHOT_DIR, s["screenshot"]) if s.get("screenshot") else None
            if p and os.path.exists(p) and len(images) < 8:
                images.append(p)
        evidence = "\n".join(parts)[:30000]
        prompt = (f"Answer based on the page evidence. Be concise. "
                  f"If not in evidence, output \\boxed{{UNKNOWN}}.\n\n"
                  f"Evidence:\n{evidence}\n\nQuestion: {q['question']}\n\nFinal answer in \\boxed{{}}:")
        ans = call_api_vl("qwen3-vl-plus", prompt, images, max_tokens=2048)
        score = official_eval(extract_boxed(ans), q["answer"], q.get("eval_function", ""))
        results.append({"qid": q["id"], "question_type": q["question_type"],
                        "score": score, "coverage": cov,
                        "pred": extract_boxed(ans)[:60], "gold": q["answer"][:60]})
        if (qi + 1) % 10 == 0:
            print(f"[{tag} {qi+1}/{len(qs)}] avg={sum(r['score'] for r in results)/len(results):.3f} ({time.time()-t0:.0f}s)", flush=True)

    avg = sum(r["score"] for r in results) / max(len(results), 1)
    cov_full = sum(1 for r in results if r.get("coverage", 0) >= 0.99) / max(len(results), 1)
    print(f"\n=== {tag} (n={len(results)}) ===")
    print(f"Overall: {avg:.3f} | 词匹配全覆盖率: {cov_full:.2f}")
    by_type = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r["score"])
    for t, ss in sorted(by_type.items()):
        print(f"  {t:25s} {sum(ss)/len(ss):.3f} (n={len(ss)})")
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/{tag}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"{tag.upper()}_DONE")


import os
if __name__ == "__main__":
    which = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 50
    if which == "web":
        run(subset_web(), "web_domain", n)
    elif which == "memq":
        run(subset_memory_q(), "memory_q", n)
