"""VLM 视觉定位器：对比词匹配 vs VLM 看截图，哪个更能找到含答案的 state
两阶段：(1) 词匹配粗筛出 top-20 候选 state；(2) VLM 看截图从候选中选 top-5
对比：纯词匹配 top-5 vs VLM 重排 top-5 的最终答题分数
"""
import base64
import json
import os
import re
import sys
import time

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from mm_eval import DATA, SCREENSHOT_DIR, call_api_vl, extract_boxed, load_api_key
from mm_state_oracle import find_evidence_states, answer_terms
from mm_rescore import official_eval

API_KEY, API_BASE = load_api_key()
questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))
trajs = {t["id"]: t for t in (json.loads(l) for l in open(f"{DATA}/trajectories.jsonl"))}


def img_b64(path):
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode()


def vlm_rerank(question, candidates, top_k=5):
    """给 VLM 问题 + 候选截图，让它选出最可能含答案的 state"""
    content = [{"type": "text", "text":
                f"Question: {question}\n\n"
                f"Below are {len(candidates)} page screenshots from a web agent's history, "
                f"numbered 1 to {len(candidates)}. Select the {top_k} screenshots most likely "
                f"to contain information needed to answer the question. "
                f"Output ONLY a JSON list of {top_k} integers, e.g. [3, 7, 1, 12, 5]."}]
    for i, (cov, tid, s) in enumerate(candidates):
        p = os.path.join(SCREENSHOT_DIR, s["screenshot"]) if s.get("screenshot") else None
        if p and os.path.exists(p):
            content.append({"type": "text", "text": f"Screenshot #{i+1}:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{img_b64(p)}"}})

    body = {"model": "qwen3-vl-plus",
            "messages": [{"role": "user", "content": content}],
            "max_tokens": 200, "temperature": 0}
    try:
        r = requests.post(f"{API_BASE}/chat/completions",
                          headers={"Authorization": f"Bearer {API_KEY}"},
                          json=body, timeout=180)
        r.raise_for_status()
        txt = r.json()["choices"][0]["message"]["content"]
        m = re.search(r"\[[\d,\s]+\]", txt)
        if m:
            idx = [int(x) - 1 for x in re.findall(r"\d+", m.group())]
            return [candidates[i] for i in idx if 0 <= i < len(candidates)][:top_k]
    except Exception as e:
        print(f"  rerank error: {e}", file=sys.stderr)
    return candidates[:top_k]


def answer_with_states(question, q, states, tag):
    parts, images = [], []
    for cov, tid, s in states:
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
    prompt = (f"Answer the question based on the page evidence. Be concise. "
              f"If not in evidence, output \\boxed{{UNKNOWN}}.\n\n"
              f"Evidence:\n{evidence}\n\nQuestion: {question}\n\nFinal answer in \\boxed{{}}:")
    ans = call_api_vl("qwen3-vl-plus", prompt, images, max_tokens=2048)
    pred = extract_boxed(ans)
    return official_eval(pred, q["answer"], q.get("eval_function", "")), pred


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    results = []
    t0 = time.time()
    for qi, q in enumerate(questions[:N]):
        qid = q["id"]
        traj_ids = haystack.get(qid, [])
        # 粗筛：词匹配 top-20
        cands, _ = find_evidence_states(q, traj_ids, max_states=20)
        if not cands:
            results.append({"qid": qid, "question_type": q["question_type"],
                            "lex": 0, "vlm": 0})
            continue
        # 条件 A：词匹配 top-5
        sA, pA = answer_with_states(q["question"], q, cands[:5], "lex")
        # 条件 B：VLM 重排 top-5
        reranked = vlm_rerank(q["question"], cands, top_k=5)
        sB, pB = answer_with_states(q["question"], q, reranked, "vlm")
        results.append({"qid": qid, "question_type": q["question_type"],
                        "lex": sA, "vlm": sB, "pred_lex": pA[:60], "pred_vlm": pB[:60],
                        "gold": q["answer"][:60]})
        if (qi + 1) % 5 == 0:
            la = sum(r["lex"] for r in results) / len(results)
            va = sum(r["vlm"] for r in results) / len(results)
            print(f"[{qi+1}/{N}] lex={la:.3f} vlm={va:.3f} ({time.time()-t0:.0f}s)", flush=True)

    lex = sum(r["lex"] for r in results) / len(results)
    vlm = sum(r["vlm"] for r in results) / len(results)
    win = sum(1 for r in results if r["vlm"] > r["lex"])
    lose = sum(1 for r in results if r["vlm"] < r["lex"])
    print(f"\n=== 视觉定位对比 (n={len(results)}) ===")
    print(f"词匹配 top-5:  {lex:.3f}")
    print(f"VLM 重排 top-5: {vlm:.3f}")
    print(f"VLM 胜/负: {win}/{lose}")
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/vlm_rerank_n{N}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("VLM_RERANK_DONE")


if __name__ == "__main__":
    main()
