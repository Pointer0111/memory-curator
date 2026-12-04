"""路 A：纯视觉检索——VLM 看全部 ~100 张截图直接选 top-5，不经词匹配粗筛
为控制成本：每题从 100 条轨迹各取 1 张关键截图（中间 state），共 ~100 张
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
from mm_rescore import official_eval

API_KEY, API_BASE = load_api_key()
questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))
trajs = {t["id"]: t for t in (json.loads(l) for l in open(f"{DATA}/trajectories.jsonl"))}


def mid_screenshot(tid):
    """每条轨迹取中间 state 的截图"""
    t = trajs.get(tid)
    if not t:
        return None
    states = t.get("states", [])
    if not states:
        return None
    s = states[len(states) // 2]
    p = os.path.join(SCREENSHOT_DIR, s["screenshot"]) if s.get("screenshot") else None
    return (tid, s, p) if p and os.path.exists(p) else None


def vlm_select(question, shots, batch=25, top_k=5):
    """分批看截图（每批 25 张），每批选 top-5，最后合并"""
    picked = []
    for i in range(0, len(shots), batch):
        chunk = shots[i:i + batch]
        content = [{"type": "text", "text":
                    f"Question: {question}\n\n"
                    f"Below are {len(chunk)} page screenshots (numbered 1-{len(chunk)}). "
                    f"Select the {top_k} most likely to contain info needed to answer. "
                    f"Output ONLY a JSON list of integers."}]
        for j, (tid, s, p) in enumerate(chunk):
            with open(p, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            content.append({"type": "text", "text": f"#{j+1}:"})
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
        body = {"model": "qwen3-vl-plus",
                "messages": [{"role": "user", "content": content}],
                "max_tokens": 150, "temperature": 0}
        try:
            r = requests.post(f"{API_BASE}/chat/completions",
                              headers={"Authorization": f"Bearer {API_KEY}"},
                              json=body, timeout=300)
            r.raise_for_status()
            txt = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\[[\d,\s]+\]", txt)
            if m:
                idx = [int(x) - 1 for x in re.findall(r"\d+", m.group())]
                picked.extend(chunk[i] for i in idx if 0 <= i < len(chunk))
        except Exception as e:
            print(f"  batch error: {e}", file=sys.stderr)
    return picked[:top_k]


def main():
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    results = []
    t0 = time.time()
    for qi, q in enumerate(questions[:N]):
        qid = q["id"]
        traj_ids = haystack.get(qid, [])
        shots = [s for s in (mid_screenshot(t) for t in traj_ids) if s]
        picked = vlm_select(q["question"], shots)
        if not picked:
            results.append({"qid": qid, "question_type": q["question_type"],
                            "score": 0, "n_seen": len(shots)})
            continue
        parts, images = [], []
        for tid, s, p in picked:
            part = f"--- Trajectory {tid} | Step {s.get('step')} ---\n"
            if s.get("thought"):
                part += f"Thought: {s['thought'][:400]}\n"
            if s.get("accessibility_tree"):
                part += f"Page:\n{s['accessibility_tree'][:3000]}\n"
            parts.append(part)
            images.append(p)
        evidence = "\n".join(parts)[:30000]
        prompt = (f"Answer based on the page evidence. Be concise. "
                  f"If not in evidence, output \\boxed{{UNKNOWN}}.\n\n"
                  f"Evidence:\n{evidence}\n\nQuestion: {q['question']}\n\nFinal answer in \\boxed{{}}:")
        ans = call_api_vl("qwen3-vl-plus", prompt, images, max_tokens=2048)
        score = official_eval(extract_boxed(ans), q["answer"], q.get("eval_function", ""))
        results.append({"qid": qid, "question_type": q["question_type"],
                        "score": score, "n_seen": len(shots), "pred": extract_boxed(ans)[:60]})
        if (qi + 1) % 5 == 0:
            avg = sum(r["score"] for r in results) / len(results)
            print(f"[{qi+1}/{N}] avg={avg:.3f} ({time.time()-t0:.0f}s)", flush=True)

    avg = sum(r["score"] for r in results) / len(results)
    print(f"\n=== 纯视觉检索 (VLM 看 ~100 张截图选 top-5, n={len(results)}) ===")
    print(f"Overall: {avg:.3f}")
    by_type = {}
    for r in results:
        by_type.setdefault(r["question_type"], []).append(r["score"])
    for t, ss in sorted(by_type.items()):
        print(f"  {t:25s} {sum(ss)/len(ss):.3f} (n={len(ss)})")
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/pure_visual_n{N}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print("PURE_VISUAL_DONE")


if __name__ == "__main__":
    main()
