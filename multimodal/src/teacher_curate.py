"""教师策展实验：qwen3-vl-plus 看问题+全部历史，输出证据轮索引+是否需要图
然后按教师选择组装证据 → 读取端答题 → 对比 oracle
测：(1) 教师能否找到证据轮  (2) 教师能否判断视觉必要性
"""
import json
import os
import random
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import load_api, render_turns, evidence_turns, all_turns, call_api, PROMPT
from judge_eval import call_judge, build_prompt

API_KEY, API_BASE = load_api()
DATA = "/root/autodl-tmp/memory-curator-mm/data/memlens"
qs_all = {q["question_id"]: q for q in json.load(open(f"{DATA}/dataset_32k.json"))}
ids = json.load(open(f"{DATA}/stratified_ids.json"))
qs = [qs_all[i] for i in ids]
JUDGE = "qwen3.5-plus"


def number_turns(q):
    """给全部历史编号：返回 [(idx, session_pos, turn)] 和渲染文本"""
    lines, flat = [], []
    idx = 0
    for si, (sid, session) in enumerate(zip(q["haystack_session_ids"], q["haystack_sessions"])):
        lines.append(f"\n## Session {si+1} ({q['haystack_dates'][si]})")
        for t in session:
            content = t["content"]
            n_img = len(t.get("images", []))
            img_tag = f" [has {n_img} image(s)]" if n_img else ""
            lines.append(f"[{idx}] {t['role'].capitalize()}{img_tag}: {content.replace('<image>', '')[:300]}")
            flat.append((idx, si, t))
            idx += 1
    return "\n".join(lines), flat


CURATE_PROMPT = """You are a memory curator. Below is a user's conversation history (multiple sessions, turns numbered [0], [1], ...) followed by a question.

Your job: select the minimal set of turns needed to answer the question, and decide whether images are needed.

Rules:
- Output a JSON object with two keys: "evidence_turns" (list of turn indices) and "need_images" (true/false), plus a short "reason".
- evidence_turns: the turn indices whose TEXT contains information needed. Be inclusive — include all turns that carry relevant facts.
- need_images: set true if the answer depends on visual content (photos, screenshots, layouts, spatial relations, visual attributes) that text alone cannot convey. Set false if the text of the selected turns is sufficient.
- Do not answer the question yourself.

Conversation history:
{history}

Question: {question}

JSON output:"""


def teacher_curate(q):
    history, flat = number_turns(q)
    prompt = CURATE_PROMPT.format(history=history[:80000], question=q["question"])
    out = call_api(prompt, [], max_tokens=1024)
    m = re.search(r"\{[^{}]*\}", out, re.S)
    if not m:
        return None, None, out
    try:
        obj = json.loads(m.group())
        return obj.get("evidence_turns", []), bool(obj.get("need_images")), out
    except Exception:
        return None, None, out


def eval_teacher_selection(q, sel_idx, need_img):
    """对比教师选择与 gold：召回率/精确率 + 视觉判断准确率"""
    gold_idx = {id(t) for t in evidence_turns(q)}
    _, flat = number_turns(q)
    gold_set = {i for i, _, t in flat if id(t) in gold_idx}
    sel_set = set(sel_idx) & {i for i, _, _ in flat}
    recall = len(gold_set & sel_set) / max(len(gold_set), 1)
    precision = len(gold_set & sel_set) / max(len(sel_set), 1)
    # 视觉必要性真值：证据轮里有图
    gold_has_img = any(t.get("images") for t in evidence_turns(q))
    return recall, precision, need_img == gold_has_img, gold_has_img


def answer_from_selection(q, sel_idx, need_img):
    _, flat = number_turns(q)
    turns = [t for i, _, t in flat if i in set(sel_idx)]
    text, imgs = render_turns(turns, need_img, img_budget=8)
    if not text:
        text = "No evidence available."
    pred = call_api(PROMPT.format(evidence=text, question=q["question"]), imgs)
    score = call_judge(JUDGE, build_prompt(q).replace("{pred}", pred))[0]
    return pred, score, len(imgs), len(text)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    results = []
    t0 = time.time()

    def work(q):
        sel, need_img, raw = teacher_curate(q)
        if sel is None:
            return {"qid": q["question_id"], "qtype": q["question_type"], "qsub": q["question_subtype"],
                    "parse_fail": True, "score": 0, "recall": 0, "precision": 0,
                    "img_correct": False, "gold_has_img": any(t.get("images") for t in evidence_turns(q)),
                    "need_img": None, "raw": raw[:200]}
        rec, prec, img_ok, gold_img = eval_teacher_selection(q, sel, need_img)
        pred, score, n_img, n_char = answer_from_selection(q, sel, need_img)
        return {"qid": q["question_id"], "qtype": q["question_type"], "qsub": q["question_subtype"],
                "parse_fail": False, "score": score, "recall": rec, "precision": prec,
                "img_correct": img_ok, "gold_has_img": gold_img, "need_img": need_img,
                "n_sel": len(sel), "n_img": n_img, "ev_chars": n_char,
                "pred": pred[:150], "gold": q["answer"][:80]}

    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(work, qs[:n]):
            results.append(r)
            if len(results) % 10 == 0:
                print(f"[{len(results)}/{n}] acc={sum(x['score'] for x in results)/len(results):.3f} ({time.time()-t0:.0f}s)", flush=True)

    R = [r for r in results if not r["parse_fail"]]
    print(f"\n=== 教师策展 (n={len(results)}, parse_ok={len(R)}) ===")
    print(f"答题准确率: {sum(r['score'] for r in R)/len(R):.3f}")
    print(f"证据轮召回率: {sum(r['recall'] for r in R)/len(R):.3f} | 精确率: {sum(r['precision'] for r in R)/len(R):.3f}")
    print(f"视觉必要性判断准确率: {sum(r['img_correct'] for r in R)/len(R):.3f}")
    print(f"平均选中轮数: {sum(r['n_sel'] for r in R)/len(R):.1f} | 平均图片数: {sum(r['n_img'] for r in R)/len(R):.1f}")
    print(f"平均证据字符: {sum(r['ev_chars'] for r in R)/len(R):.0f}")

    print(f"\n{'qtype':25s} {'acc':>6s} {'recall':>7s} {'img_ok':>7s}  need_img/gold_img")
    for t in sorted(set(r["qtype"] for r in R)):
        rs = [r for r in R if r["qtype"] == t]
        ni = sum(1 for r in rs if r["need_img"])
        gi = sum(1 for r in rs if r["gold_has_img"])
        print(f"{t:25s} {sum(r['score'] for r in rs)/len(rs):6.3f} {sum(r['recall'] for r in rs)/len(rs):7.3f} "
              f"{sum(r['img_correct'] for r in rs)/len(rs):7.3f}  {ni}/{gi} (n={len(rs)})")

    # 视觉判断的混淆矩阵
    tp = sum(1 for r in R if r["need_img"] and r["gold_has_img"])
    fp = sum(1 for r in R if r["need_img"] and not r["gold_has_img"])
    fn = sum(1 for r in R if not r["need_img"] and r["gold_has_img"])
    tn = sum(1 for r in R if not r["need_img"] and not r["gold_has_img"])
    print(f"\n视觉判断混淆矩阵: TP={tp} FP={fp} FN={fn} TN={tn}")

    with open(f"/root/autodl-tmp/memory-curator-mm/runs/memlens/teacher_curate_n{n}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("TEACHER_CURATE_DONE")


if __name__ == "__main__":
    main()
