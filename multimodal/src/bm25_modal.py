"""路 B：混合检索粗筛 + 教师只做模态决策
粗筛：BM25（问题 vs 轮文本）+ 图像 caption 匹配（问题 vs 图片 blip_caption）
取 top-K 轮 → 教师只判断 need_images → 答题
对比：纯教师选轮（recall 0.292）
"""
import json
import math
import re
import sys
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import load_api, render_turns, evidence_turns, all_turns, call_api, PROMPT
from judge_eval import call_judge, build_prompt
from teacher_curate import number_turns, eval_teacher_selection, qs

API_KEY, API_BASE = load_api()
JUDGE = "qwen3.5-plus"


def tokenize(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def bm25_rank(q, flat, top_k=15):
    """BM25：问题 token vs 每轮文本 + 图片 caption"""
    q_tokens = tokenize(q["question"])
    # 停用词
    stop = {"the", "a", "an", "in", "on", "at", "is", "are", "was", "were", "what", "which",
            "when", "where", "who", "how", "did", "do", "does", "i", "my", "me", "you", "your"}
    q_tokens = [t for t in q_tokens if t not in stop and len(t) > 1]
    docs = []
    for idx, si, t in flat:
        text = t["content"].replace("<image>", "")
        # 加上图片 caption
        for im in t.get("images", []):
            text += " " + im.get("blip_caption", "")
        docs.append(tokenize(text))
    # IDF
    df = Counter()
    for d in docs:
        df.update(set(d))
    N = len(docs)
    idf = {w: math.log((N - df[w] + 0.5) / (df[w] + 0.5) + 1) for w in df}
    avgdl = sum(len(d) for d in docs) / max(N, 1)
    k1, b = 1.5, 0.75
    scores = []
    for i, d in enumerate(docs):
        tf = Counter(d)
        s = sum(idf.get(w, 0) * tf[w] * (k1 + 1) / (tf[w] + k1 * (1 - b + b * len(d) / avgdl))
                for w in q_tokens if w in tf)
        scores.append((s, flat[i][0]))
    scores.sort(reverse=True)
    return [idx for s, idx in scores[:top_k] if s > 0]


MODALITY_PROMPT = """You are a memory curator. Below are turns selected from a user's conversation history that may help answer a question.

Decide ONLY whether images are needed to answer the question. Set need_images=true if the answer depends on visual content (photos, layouts, spatial relations, visual attributes) that text alone cannot convey. Set false if text is sufficient.

Output ONLY a JSON object: {{"need_images": true/false, "reason": "short"}}

Turns:
{turns}

Question: {question}

JSON:"""


def teacher_modality(q, sel_idx):
    _, flat = number_turns(q)
    turns = [t for i, _, t in flat if i in set(sel_idx)]
    lines = [f"{t['role'].capitalize()}: {t['content'].replace('<image>', '')[:200]}" for t in turns[:15]]
    out = call_api(MODALITY_PROMPT.format(turns="\n".join(lines), question=q["question"]), [], max_tokens=256)
    m = re.search(r"true|false", out.lower())
    return (m.group() == "true") if m else False


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    top_k = int(sys.argv[2]) if len(sys.argv) > 2 else 15
    results = []
    t0 = time.time()

    def work(q):
        _, flat = number_turns(q)
        sel = bm25_rank(q, flat, top_k)
        need_img = teacher_modality(q, sel)
        rec, prec, img_ok, _ = eval_teacher_selection(q, sel, need_img)
        turns = [t for i, _, t in flat if i in set(sel)]
        text, imgs = render_turns(turns, need_img, img_budget=8)
        pred = call_api(PROMPT.format(evidence=text, question=q["question"]), imgs)
        score = call_judge(JUDGE, build_prompt(q).replace("{pred}", pred))[0]
        return {"qid": q["question_id"], "qtype": q["question_type"], "score": score,
                "recall": rec, "precision": prec, "img_correct": img_ok,
                "need_img": need_img, "n_sel": len(sel), "n_img": len(imgs)}

    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(work, qs[:n]):
            results.append(r)
            if len(results) % 10 == 0:
                print(f"[{len(results)}/{n}] acc={sum(x['score'] for x in results)/len(results):.3f} "
                      f"recall={sum(x['recall'] for x in results)/len(results):.3f} ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n=== BM25粗筛+教师模态 (n={len(results)}, top_k={top_k}) ===")
    print(f"准确率 {sum(r['score'] for r in results)/len(results):.3f} | "
          f"召回 {sum(r['recall'] for r in results)/len(results):.3f} | "
          f"精确 {sum(r['precision'] for r in results)/len(results):.3f} | "
          f"视觉判断 {sum(r['img_correct'] for r in results)/len(results):.3f}")
    for t in sorted(set(r["qtype"] for r in results)):
        rs = [r for r in results if r["qtype"] == t]
        print(f"  {t:25s} acc={sum(r['score'] for r in rs)/len(rs):.3f} recall={sum(r['recall'] for r in rs)/len(rs):.3f}")
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/memlens/bm25_modal_k{top_k}_n{n}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("BM25_MODAL_DONE")


if __name__ == "__main__":
    main()
