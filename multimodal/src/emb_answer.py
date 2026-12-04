"""embedding 检索基础上的答题实验：k=15/30 + 教师模态决策
作为自适应策展器的新基线
"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import render_turns, call_api, PROMPT
from judge_eval import call_judge, build_prompt
from teacher_curate import number_turns, eval_teacher_selection, qs
from bm25_modal import teacher_modality
from emb_recall import cos, OUT as EMB_PATH

cache = json.load(open(EMB_PATH))
JUDGE = "qwen3.5-plus"


def emb_rank(q, flat):
    c = cache[q["question_id"]]
    return sorted(range(len(flat)), key=lambda i: -cos(c["q"], c["turns"][i]))


def run(k, n=60):
    results = []
    def work(q):
        _, flat = number_turns(q)
        sel = emb_rank(q, flat)[:k]
        need_img = teacher_modality(q, sel)
        rec, prec, img_ok, _ = eval_teacher_selection(q, sel, need_img)
        turns = [t for i, _, t in flat if i in set(sel)]
        text, imgs = render_turns(turns, need_img, img_budget=8)
        pred = call_api(PROMPT.format(evidence=text, question=q["question"]), imgs)
        score = call_judge(JUDGE, build_prompt(q).replace("{pred}", pred))[0]
        return {"qid": q["question_id"], "qtype": q["question_type"], "score": score,
                "recall": rec, "img_correct": img_ok, "n_img": len(imgs), "ev_chars": len(text)}
    t0 = time.time()
    with ThreadPoolExecutor(4) as ex:
        results = list(ex.map(work, qs[:n]))
    acc = sum(r["score"] for r in results) / len(results)
    rec = sum(r["recall"] for r in results) / len(results)
    chars = sum(r["ev_chars"] for r in results) / len(results)
    print(f"\nemb k={k}: acc={acc:.3f} recall={rec:.3f} avg_chars={chars:.0f} ({time.time()-t0:.0f}s)")
    for t in sorted(set(r["qtype"] for r in results)):
        rs = [r for r in results if r["qtype"] == t]
        print(f"  {t:25s} acc={sum(r['score'] for r in rs)/len(rs):.3f}")
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/memlens/emb_k{k}_n{n}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    for k in [int(x) for x in sys.argv[1:]] or [15, 30]:
        run(k)
    print("EMB_ANSWER_DONE")
