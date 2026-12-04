"""路 B 实验 1：图像数量剂量响应
对每题：证据轮文本固定，图像从 0 张逐步加到 8 张（优先证据轮的图，再加非证据轮的图）
分题型看准确率随图数的变化
目的：钉实"图是干扰"现象——是否真实、是否依题型而异
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import DATA, IMG_ROOT, PROMPT, call_api
from judge_eval import call_judge, build_prompt

JUDGE = "qwen3.5-plus"
qs_all = {q["question_id"]: q for q in json.load(open(f"{DATA}/dataset_32k.json"))}
test_ids = json.load(open(f"{DATA}/stratified_ids.json"))
qs = [qs_all[i] for i in test_ids if qs_all[i]["question_type"] != "temporal_reasoning"]
IMG_DOSES = [0, 1, 2, 4, 8]


def evidence_turns(q):
    ans_ids = set(q["answer_session_ids"])
    return [t for sid, s in zip(q["haystack_session_ids"], q["haystack_sessions"]) if sid in ans_ids
            for t in s if t.get("has_answer")]


def other_turns(q):
    ans_ids = set(q["answer_session_ids"])
    return [t for sid, s in zip(q["haystack_session_ids"], q["haystack_sessions"]) if sid not in ans_ids
            for t in s]


def imgs_of(turns):
    out = []
    for t in turns:
        for im in t.get("images", []):
            p = os.path.join(IMG_ROOT, im["file"])
            if os.path.exists(p):
                out.append(p)
    return out


def build(q, n_img):
    """证据文本固定；图 = 证据轮的图（优先）+ 非证据轮的图（补足）"""
    ev = evidence_turns(q)
    ev_text = "\n".join(f"{t['role'].capitalize()}: {t['content']}" for t in ev)
    ev_imgs = imgs_of(ev)
    other_imgs = imgs_of(other_turns(q))
    imgs = (ev_imgs + other_imgs)[:n_img] if n_img > 0 else []
    return ev_text, imgs, len(ev_imgs), sum(1 for i in imgs if i in ev_imgs)


def work(q, dose):
    text, imgs, n_ev_avail, n_ev_used = build(q, dose)
    pred = call_api(PROMPT.format(evidence=text, question=q["question"]), imgs)
    score = call_judge(JUDGE, build_prompt(q).replace("{pred}", pred))[0]
    return {"qid": q["question_id"], "qtype": q["question_type"], "dose": dose,
            "score": score, "n_ev_avail": n_ev_avail, "n_ev_used": n_ev_used,
            "pred": pred[:120], "gold": q["answer"][:60]}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 45
    tasks = [(q, d) for q in qs[:n] for d in IMG_DOSES]
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(lambda t: work(*t), tasks):
            rows.append(r)
            if len(rows) % 25 == 0:
                print(f"[{len(rows)}/{len(tasks)}] ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n=== 图像数量剂量响应 (n题={n}, 每题{len(IMG_DOSES)}档) ===")
    print(f"{'qtype':25s} " + "".join(f"{'img='+str(d):>9s}" for d in IMG_DOSES))
    for t in sorted(set(r["qtype"] for r in rows)):
        rs = [r for r in rows if r["qtype"] == t]
        row = f"{t:25s} "
        for d in IMG_DOSES:
            ds = [r["score"] for r in rs if r["dose"] == d]
            row += f"{sum(ds)/len(ds):9.3f} "
        print(row)
    allr = rows
    row = f"{'ALL':25s} "
    for d in IMG_DOSES:
        ds = [r["score"] for r in allr if r["dose"] == d]
        row += f"{sum(ds)/len(ds):9.3f} "
    print(row)

    # 证据轮图可用性
    has_ev_img = sum(1 for q in qs[:n] if imgs_of(evidence_turns(q)))
    print(f"\n证据轮带图的题: {has_ev_img}/{n}")

    # 逐题轨迹：0→8 是升是降
    up = down = flat = 0
    for q in qs[:n]:
        s0 = next(r["score"] for r in rows if r["qid"] == q["question_id"] and r["dose"] == 0)
        s8 = next(r["score"] for r in rows if r["qid"] == q["question_id"] and r["dose"] == 8)
        up += s8 > s0; down += s8 < s0; flat += s8 == s0
    print(f"逐题 0→8 张: 升={up} 降={down} 平={flat}")

    with open("/root/autodl-tmp/memory-curator-mm/runs/memlens/img_dose.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("IMG_DOSE_DONE")


if __name__ == "__main__":
    main()
