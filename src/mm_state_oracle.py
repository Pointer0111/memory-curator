"""State 级 oracle：在 100 条轨迹的所有 state 中，找含答案关键词的 state 直接给 VL 模型
目的：测"如果策展器能精准定位到关键 state，读取端能答多少"——这是策展器的真正上限
"""
import json
import os
import re
import sys

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from mm_eval import DATA, SCREENSHOT_DIR, call_api_vl, extract_boxed
from mm_rescore import official_eval

questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))
trajs = {t["id"]: t for t in (json.loads(l) for l in open(f"{DATA}/trajectories.jsonl"))}


def answer_terms(answer):
    """从答案提取关键词（去掉停用词和短词）"""
    words = re.findall(r"[a-zA-Z][a-zA-Z0-9]+", answer.lower())
    stop = {"the", "and", "of", "to", "in", "a", "is", "for", "on", "with", "that",
            "does", "not", "use", "second", "field", "besides"}
    return [w for w in words if w not in stop and len(w) > 2]


def find_evidence_states(q, traj_ids, max_states=8):
    """在所有轨迹的所有 state 中，按答案词覆盖率找最相关的 state"""
    terms = answer_terms(q["answer"])
    if not terms:
        return [], 0
    scored = []
    for tid in traj_ids:
        t = trajs.get(tid)
        if not t:
            continue
        for s in t.get("states", []):
            text = ((s.get("thought") or "") + " " + (s.get("accessibility_tree") or "")).lower()
            # 只在 accessibility_tree 和 thought 里找（这是模型真正能"看到"的）
            covered = sum(1 for w in terms if w in text)
            if covered > 0:
                scored.append((covered / len(terms), tid, s))
    scored.sort(key=lambda x: -x[0])
    top = scored[:max_states]
    best = top[0][0] if top else 0
    return top, best


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    use_images = "--images" in sys.argv
    results = []
    coverage_hist = []

    for qi, q in enumerate(questions[:N]):
        qid = q["id"]
        traj_ids = haystack.get(qid, [])
        top, best_cov = find_evidence_states(q, traj_ids)
        coverage_hist.append(best_cov)

        if not top:
            results.append({"qid": qid, "cond": "state_oracle", "pred": "UNKNOWN",
                            "gold": q["answer"], "score": 0, "coverage": 0,
                            "question_type": q["question_type"],
                            "n_states": 0, "n_images": 0})
            continue

        # 构造证据：每个 state 的 thought + 页面文本 + URL
        parts = []
        images = []
        for cov, tid, s in top:
            part = f"--- Trajectory {tid} | Step {s.get('step')} | URL: {s.get('url', '')[:100]} ---\n"
            if s.get("thought"):
                part += f"Thought: {s['thought'][:400]}\n"
            if s.get("accessibility_tree"):
                part += f"Page content:\n{s['accessibility_tree'][:3000]}\n"
            parts.append(part)
            if use_images and s.get("screenshot"):
                p = os.path.join(SCREENSHOT_DIR, s["screenshot"])
                if os.path.exists(p) and len(images) < 8:
                    images.append(p)
        evidence = "\n".join(parts)[:30000]

        prompt = (f"You are an experienced colleague. Based on the page evidence below, "
                  f"answer the question directly and concisely. "
                  f"If the answer is not in the evidence, output \\boxed{{UNKNOWN}}.\n\n"
                  f"Evidence:\n{evidence}\n\nQuestion: {q['question']}\n\n"
                  f"Final answer in \\boxed{{}}:")
        answer_text = call_api_vl("qwen3-vl-plus", prompt, images, max_tokens=2048)
        pred = extract_boxed(answer_text)
        score = official_eval(pred, q["answer"], q.get("eval_function", ""))

        results.append({
            "qid": qid, "cond": "state_oracle", "question_type": q["question_type"],
            "pred": pred, "gold": q["answer"], "score": score,
            "coverage": best_cov, "n_states": len(top), "n_images": len(images),
        })
        if (qi + 1) % 10 == 0:
            avg = sum(r["score"] for r in results) / len(results)
            print(f"[{qi+1}/{N}] avg={avg:.3f}", flush=True)

    avg = sum(r["score"] for r in results) / len(results)
    by_type = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r["score"])
    cov_ok = sum(1 for c in coverage_hist if c >= 0.99) / len(coverage_hist)

    print(f"\n=== state_oracle (n={N}, images={use_images}) ===")
    print(f"Overall: {avg:.3f}")
    print(f"答案词在 top state 中全覆盖的比例: {cov_ok:.2f}")
    for t, scores in sorted(by_type.items()):
        print(f"  {t:25s} {sum(scores)/len(scores):.3f} (n={len(scores)})")

    tag = "state_oracle_img" if use_images else "state_oracle_txt"
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/{tag}_n{N}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("STATE_ORACLE_DONE")


if __name__ == "__main__":
    main()
