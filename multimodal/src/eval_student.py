"""评估学生策展器：在 60 题测试集上让学生输出 (retriever, k, need_img)，按其决策组装证据答题
对比：oracle 标签决策 / 固定 emb k=30 / 学生决策
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import render_turns, call_api, PROMPT, DATA
from judge_eval import call_judge, build_prompt
from teacher_curate import number_turns, eval_teacher_selection, qs
from bm25_modal import bm25_rank
from make_sft_data import stats_summary, PROMPT_TPL, cache as EMB_CACHE
from emb_recall import cos

JUDGE = "qwen3.5-plus"
VLLM = "http://127.0.0.1:8000/v1/chat/completions"
labels = {l["qid"]: l for l in json.load(open("/root/autodl-tmp/memory-curator-mm/runs/memlens/curation_labels.json"))}


def student_decide(q, flat):
    prompt = PROMPT_TPL.format(question=q["question"], stats=stats_summary(q, flat))
    body = {"model": "curator", "messages": [{"role": "user", "content": prompt}],
            "max_tokens": 64, "temperature": 0}
    for _ in range(3):
        try:
            r = requests.post(VLLM, json=body, timeout=60)
            txt = r.json()["choices"][0]["message"]["content"]
            m = re.search(r"\{[^{}]*\}", txt, re.S)
            obj = json.loads(m.group())
            return {"retriever": obj.get("retriever", "emb"),
                    "k": int(obj.get("k", 30)),
                    "need_images": bool(obj.get("need_images", False))}
        except Exception:
            time.sleep(1)
    return {"retriever": "emb", "k": 30, "need_images": False}


def rank(q, flat, retriever):
    if retriever == "bm25":
        return bm25_rank(q, flat, 10 ** 6)
    c = EMB_CACHE[q["question_id"]]
    return sorted(range(len(flat)), key=lambda i: -cos(c["q"], c["turns"][i]))


def execute(q, flat, dec):
    sel = rank(q, flat, dec["retriever"])[:dec["k"]]
    turns = [t for i, _, t in flat if i in set(sel)]
    text, imgs = render_turns(turns, dec["need_images"], img_budget=8)
    pred = call_api(PROMPT.format(evidence=text, question=q["question"]), imgs)
    score = call_judge(JUDGE, build_prompt(q).replace("{pred}", pred))[0]
    rec, _, img_ok, _ = eval_teacher_selection(q, sel, dec["need_images"])
    return score, rec, img_ok, len(imgs), len(text)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    rows = []
    t0 = time.time()

    def work(q):
        _, flat = number_turns(q)
        lab = labels.get(q["question_id"])
        oracle_dec = {"retriever": lab["retriever"], "k": lab["k"], "need_images": lab["need_img"]} if lab else None
        fixed_dec = {"retriever": "emb", "k": 30, "need_images": True}
        stu_dec = student_decide(q, flat)
        out = {"qid": q["question_id"], "qtype": q["question_type"], "student": stu_dec, "oracle": oracle_dec}
        if oracle_dec:
            out["oracle_score"] = execute(q, flat, oracle_dec)[0]
        out["fixed_score"] = execute(q, flat, fixed_dec)[0]
        s, rec, img_ok, ni, nc = execute(q, flat, stu_dec)
        out.update(student_score=s, student_recall=rec, student_img_ok=img_ok, n_img=ni, ev_chars=nc)
        return out

    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(work, qs[:n]):
            rows.append(r)
            if len(rows) % 10 == 0:
                print(f"[{len(rows)}/{n}] stu={sum(x['student_score'] for x in rows)/len(rows):.3f} "
                      f"fix={sum(x['fixed_score'] for x in rows)/len(rows):.3f} ({time.time()-t0:.0f}s)", flush=True)

    R = rows
    def avg(k): return sum(r[k] for r in R if r.get(k) is not None) / len(R)
    print(f"\n=== 策展器评估 (n={len(R)}) ===")
    print(f"{'策略':12s} {'准确率':>8s}")
    print(f"{'oracle决策':12s} {avg('oracle_score'):8.3f}")
    print(f"{'固定emb30':12s} {avg('fixed_score'):8.3f}")
    print(f"{'学生决策':12s} {avg('student_score'):8.3f}")
    print(f"\n学生证据召回: {avg('student_recall'):.3f} | 视觉判断正确: {avg('student_img_ok'):.3f}")
    print(f"平均图片数: {avg('n_img'):.1f} | 平均证据字符: {avg('ev_chars'):.0f}")

    # 决策与 oracle 的一致率
    agree_ret = sum(1 for r in R if r["oracle"] and r["student"]["retriever"] == r["oracle"]["retriever"]) / len(R)
    agree_k = sum(1 for r in R if r["oracle"] and r["student"]["k"] == r["oracle"]["k"]) / len(R)
    agree_img = sum(1 for r in R if r["oracle"] and r["student"]["need_images"] == r["oracle"]["need_images"]) / len(R)
    print(f"与oracle一致率: retriever={agree_ret:.2f} k={agree_k:.2f} need_img={agree_img:.2f}")

    print(f"\n{'qtype':25s} {'oracle':>7s} {'fixed':>7s} {'student':>8s}")
    for t in sorted(set(r["qtype"] for r in R)):
        rs = [r for r in R if r["qtype"] == t]
        o = sum(r["oracle_score"] for r in rs if r.get("oracle_score") is not None) / len(rs)
        print(f"{t:25s} {o:7.3f} {sum(r['fixed_score'] for r in rs)/len(rs):7.3f} {sum(r['student_score'] for r in rs)/len(rs):8.3f}")

    with open("/root/autodl-tmp/memory-curator-mm/runs/memlens/student_eval.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("STUDENT_EVAL_DONE")


if __name__ == "__main__":
    main()
