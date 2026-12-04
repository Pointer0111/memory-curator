"""Oracle + API 强读取端：分离轨迹选择质量和读取端能力"""
import json
import os
import sys
import time

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from mm_eval import DATA, SCREENSHOT_DIR, call_api_vl, extract_boxed
from mm_oracle import find_gold_trajectory, build_oracle_evidence, get_traj_screenshots
from mm_rescore import official_eval

questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))
trajs = {t["id"]: t for t in (json.loads(l) for l in open(f"{DATA}/trajectories.jsonl"))}

N = 50
results = []

for qi, q in enumerate(questions[:N]):
    qid = q["id"]
    traj_ids = haystack.get(qid, [])
    gold_tid, match_score = find_gold_trajectory(q, traj_ids)

    if gold_tid is None or gold_tid not in trajs:
        results.append({"qid": qid, "cond": "oracle_api", "pred": "UNKNOWN",
                       "gold": q["answer"], "score": 0, "match_score": 0})
        continue

    traj = trajs[gold_tid]
    evidence = build_oracle_evidence(traj)
    images = get_traj_screenshots(traj, max_imgs=5)

    # API 强读取端
    prompt = (f"You are an experienced colleague. Answer the question based on the evidence. "
              f"Be concise - state your final answer immediately. "
              f"If you don't know, output \\boxed{{UNKNOWN}}.\n\n"
              f"Evidence:\n{evidence}\n\nQuestion: {q['question']}\n\n"
              f"Final answer in \\boxed{{}}:")
    answer_text = call_api_vl("qwen3-vl-plus", prompt, images, max_tokens=2048)
    pred = extract_boxed(answer_text)
    score = official_eval(pred, q["answer"], q.get("eval_function", ""))

    results.append({
        "qid": qid, "cond": "oracle_api", "domain": q["domain"],
        "question_type": q["question_type"],
        "pred": pred, "gold": q["answer"], "score": score,
        "match_score": match_score, "n_images": len(images),
    })

    if (qi + 1) % 5 == 0:
        avg = sum(r["score"] for r in results) / len(results)
        print(f"[{qi+1}/{N}] avg={avg:.3f}", flush=True)

avg = sum(r["score"] for r in results) / len(results)
by_type = {}
for r in results:
    by_type.setdefault(r["question_type"], []).append(r["score"])

print(f"\n=== oracle_api (qwen3.5-omni-plus reader, n={N}) ===")
print(f"Overall: {avg:.3f}")
for t, scores in sorted(by_type.items()):
    print(f"  {t:25s} {sum(scores)/len(scores):.3f} (n={len(scores)})")

with open("/root/autodl-tmp/memory-curator-mm/runs/oracle_api_n50.jsonl", "w") as f:
    for r in results:
        f.write(json.dumps(r) + "\n")
print("ORACLE_API_DONE")
