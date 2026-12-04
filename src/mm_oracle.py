"""Oracle 条件：用 gold answer 反向匹配轨迹，找到含答案的轨迹直接给 VL 模型。
目的：测 VLM 读取端的性能天花板（排除检索误差）。"""
import json
import os
import re
import sys

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from mm_eval import (DOMAIN_PROMPTS, DATA, SCREENSHOT_DIR, VLLM_URL,
                     call_local_vllm, extract_boxed, eval_answer)

# 加载数据
questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))
trajs = {t["id"]: t for t in (json.loads(l) for l in open(f"{DATA}/trajectories.jsonl"))}


def find_gold_trajectory(q, traj_ids):
    """用 gold answer 的关键词在轨迹文本中匹配"""
    gold_words = set(re.findall(r"\w+", q["answer"].lower()))
    if len(gold_words) < 2:
        gold_words = set(list(re.findall(r"\w+", q["question"].lower()))[:5])

    best_score = 0
    best_tid = None
    for tid in traj_ids:
        if tid not in trajs:
            continue
        t = trajs[tid]
        # 搜索 goal + thought + accessibility_tree
        text = t.get("goal", "").lower()
        for s in t.get("states", [])[:15]:
            if s.get("thought"):
                text += " " + s["thought"].lower()
            if s.get("accessibility_tree"):
                text += " " + s["accessibility_tree"][:3000].lower()

        # 计算金标词覆盖率
        covered = sum(1 for w in gold_words if w in text)
        score = covered / max(len(gold_words), 1)
        if score > best_score:
            best_score = score
            best_tid = tid

    return best_tid, best_score


def build_oracle_evidence(traj):
    """从含答案的轨迹构造完整证据"""
    parts = [f"=== Goal: {traj.get('goal', '')} ==="]
    states = traj.get("states", [])
    for i, s in enumerate(states):
        if s.get("thought"):
            parts.append(f"[Step {i}] Thought: {s['thought'][:300]}")
        if s.get("accessibility_tree"):
            parts.append(f"[Step {i}] Page: {s['accessibility_tree'][:2000]}")
    return "\n".join(parts)[:25000]


def get_traj_screenshots(traj, max_imgs=8):
    paths = []
    for s in traj.get("states", []):
        if s.get("screenshot"):
            p = os.path.join(SCREENSHOT_DIR, s["screenshot"])
            if os.path.exists(p):
                paths.append(p)
        if len(paths) >= max_imgs:
            break
    return paths


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    results = []

    for qi, q in enumerate(questions[:n]):
        qid = q["id"]
        traj_ids = haystack.get(qid, [])
        domain = q["domain"]
        system = DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["web"])

        # 找含答案的轨迹
        gold_tid, match_score = find_gold_trajectory(q, traj_ids)
        if gold_tid is None:
            gold_tid = traj_ids[0] if traj_ids else None
            match_score = 0

        if gold_tid is None or gold_tid not in trajs:
            results.append({"qid": qid, "cond": "oracle", "pred": "UNKNOWN",
                           "gold": q["answer"], "score": 0, "n_images": 0,
                           "match_score": 0, "evidence_chars": 0})
            continue

        traj = trajs[gold_tid]
        evidence = build_oracle_evidence(traj)
        images = get_traj_screenshots(traj, max_imgs=8)

        prompt = f"{system}\n\nEvidence:\n{evidence}\n\nQuestion: {q['question']}\n\nMark your final answer in \\boxed{{}}."
        answer_text = call_local_vllm(prompt, images)
        pred = extract_boxed(answer_text)
        score = eval_answer(pred, q["answer"], q.get("eval_function", ""))

        results.append({
            "qid": qid, "cond": "oracle", "domain": domain,
            "question_type": q["question_type"],
            "pred": pred, "gold": q["answer"], "score": score,
            "match_score": match_score, "gold_tid": gold_tid,
            "n_images": len(images), "evidence_chars": len(evidence),
        })

        if (qi + 1) % 5 == 0:
            avg = sum(r["score"] for r in results) / len(results)
            print(f"[{qi+1}/{n}] avg={avg:.3f}", flush=True)

    # 汇总
    avg = sum(r["score"] for r in results) / len(results)
    by_type = {}
    for r in results:
        t = r["question_type"]
        by_type.setdefault(t, []).append(r["score"])

    print(f"\n=== oracle (n={len(results)}) ===")
    print(f"Overall: {avg:.3f}")
    for t, scores in sorted(by_type.items()):
        print(f"  {t:25s} {sum(scores)/len(scores):.3f} (n={len(scores)})")

    avg_match = sum(r.get("match_score", 0) for r in results) / len(results)
    print(f"Avg trajectory match score: {avg_match:.3f}")

    with open("/root/autodl-tmp/memory-curator-mm/runs/oracle_n50.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("ORACLE_DONE")


if __name__ == "__main__":
    main()
