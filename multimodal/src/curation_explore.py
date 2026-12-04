"""方案 2 + 方案 3 并行探索：
  方案 3：BM25 top_k ∈ {10, 20, 30} 的剂量响应（只换 k，不做去噪）
  方案 2：BM25 top-30 粗筛 → 教师从中选 top-10 + 模态决策
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import load_api, render_turns, call_api, PROMPT
from judge_eval import call_judge, build_prompt
from teacher_curate import number_turns, eval_teacher_selection, qs
from bm25_modal import bm25_rank, teacher_modality

JUDGE = "qwen3.5-plus"


def answer(q, sel, need_img):
    _, flat = number_turns(q)
    turns = [t for i, _, t in flat if i in set(sel)]
    text, imgs = render_turns(turns, need_img, img_budget=8)
    pred = call_api(PROMPT.format(evidence=text, question=q["question"]), imgs)
    score = call_judge(JUDGE, build_prompt(q).replace("{pred}", pred))[0]
    return score, len(imgs), len(text)


# ===== 方案 3：top_k 剂量响应 =====
def sweep_k(k, n=60):
    results = []
    def work(q):
        _, flat = number_turns(q)
        sel = bm25_rank(q, flat, k)
        need_img = teacher_modality(q, sel)
        rec, prec, img_ok, _ = eval_teacher_selection(q, sel, need_img)
        score, n_img, n_char = answer(q, sel, need_img)
        return {"qid": q["question_id"], "qtype": q["question_type"], "score": score,
                "recall": rec, "precision": prec, "img_correct": img_ok,
                "n_sel": len(sel), "n_img": n_img, "ev_chars": n_char}
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(work, qs[:n]))
    acc = sum(r["score"] for r in results) / len(results)
    rec = sum(r["recall"] for r in results) / len(results)
    prec = sum(r["precision"] for r in results) / len(results)
    chars = sum(r["ev_chars"] for r in results) / len(results)
    print(f"k={k:2d}: acc={acc:.3f} recall={rec:.3f} prec={prec:.3f} avg_chars={chars:.0f}", flush=True)
    return results


# ===== 方案 2：粗筛 → 教师去噪 =====
DENOISE_PROMPT = """You are a memory curator. Below are {n} turns retrieved from a user's conversation history (numbered by their original indices). A question follows.

Select the turns that are MOST useful for answering — drop irrelevant or redundant ones. Keep at most {keep}. Then decide whether images are needed.

Output ONLY a JSON object: {{"evidence_turns": [indices], "need_images": true/false}}

Turns:
{turns}

Question: {question}

JSON:"""


def teacher_denoise(q, pool_idx, keep=10):
    _, flat = number_turns(q)
    pool_set = set(pool_idx)
    lines = [f"[{i}] {t['role'].capitalize()}: {t['content'].replace('<image>', '')[:250]}"
             + (f" [has image]" if t.get("images") else "")
             for i, _, t in flat if i in pool_set]
    out = call_api(DENOISE_PROMPT.format(n=len(lines), keep=keep, turns="\n".join(lines),
                                         question=q["question"]), [], max_tokens=512)
    m = re.search(r"\{[^{}]*\}", out, re.S)
    if not m:
        return pool_idx[:keep], False
    try:
        obj = json.loads(m.group())
        sel = [i for i in obj.get("evidence_turns", []) if i in pool_set]
        return (sel or pool_idx[:keep]), bool(obj.get("need_images"))
    except Exception:
        return pool_idx[:keep], False


def denoise_exp(pool_k=30, keep=10, n=60):
    results = []
    def work(q):
        _, flat = number_turns(q)
        pool = bm25_rank(q, flat, pool_k)
        sel, need_img = teacher_denoise(q, pool, keep)
        rec, prec, img_ok, _ = eval_teacher_selection(q, sel, need_img)
        score, n_img, n_char = answer(q, sel, need_img)
        return {"qid": q["question_id"], "qtype": q["question_type"], "score": score,
                "recall": rec, "precision": prec, "img_correct": img_ok,
                "n_sel": len(sel), "n_img": n_img, "ev_chars": n_char}
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(work, qs[:n]):
            results.append(r)
    acc = sum(r["score"] for r in results) / len(results)
    rec = sum(r["recall"] for r in results) / len(results)
    prec = sum(r["precision"] for r in results) / len(results)
    chars = sum(r["ev_chars"] for r in results) / len(results)
    print(f"pool={pool_k}->keep={keep}: acc={acc:.3f} recall={rec:.3f} prec={prec:.3f} avg_chars={chars:.0f} ({time.time()-t0:.0f}s)", flush=True)
    for t in sorted(set(r["qtype"] for r in results)):
        rs = [r for r in results if r["qtype"] == t]
        print(f"  {t:25s} acc={sum(r['score'] for r in rs)/len(rs):.3f} recall={sum(r['recall'] for r in rs)/len(rs):.3f}")
    return results


if __name__ == "__main__":
    which = sys.argv[1]
    if which == "sweep":
        for k in [10, 20, 30]:
            sweep_k(k)
        print("SWEEP_DONE")
    elif which == "denoise":
        denoise_exp(30, 10)
        print("DENOISE_DONE")
