"""路 B-2：多会话推理瓶颈归因
分离：读取端能力（7B vs API）× 证据范围（证据轮 vs 证据会话 vs 全历史）
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import DATA, IMG_ROOT, PROMPT, load_api, render_turns, call_api
from judge_eval import call_judge, build_prompt

API_KEY, API_BASE = load_api()
JUDGE = "qwen3.5-plus"
qs_all = {q["question_id"]: q for q in json.load(open(f"{DATA}/dataset_32k.json"))}
# 多会话推理题：分层 15 + 扩到 40
msr = [q for q in qs_all.values() if q["question_type"] == "multi_session_reasoning"][:40]


def ev_sessions(q):
    ids = set(q["answer_session_ids"])
    return [s for sid, s in zip(q["haystack_session_ids"], q["haystack_sessions"]) if sid in ids]


def ev_turns(q):
    return [t for s in ev_sessions(q) for t in s if t.get("has_answer")]


def call_api_reader(text, imgs, q):
    content = []
    for p in imgs[:12]:
        with open(p, "rb") as f:
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + __import__("base64").b64encode(f.read()).decode()}})
    content.append({"type": "text", "text": PROMPT.format(evidence=text, question=q["question"])})
    body = {"model": "qwen3-vl-plus", "messages": [{"role": "user", "content": content}],
            "max_tokens": 2048, "temperature": 0}
    for _ in range(3):
        try:
            r = requests.post(f"{API_BASE}/chat/completions", headers={"Authorization": f"Bearer {API_KEY}"},
                              json=body, timeout=240)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            time.sleep(3)
    return "ERROR"


def local_reader(text, imgs, q):
    return call_api(PROMPT.format(evidence=text, question=q["question"]), imgs)


CONDS = {
    # 名称: (轮次选择函数, 读取端)
    "ev_turns_7B": (ev_turns, "local"),
    "ev_turns_API": (ev_turns, "api"),
    "ev_session_API": (lambda q: [t for s in ev_sessions(q) for t in s], "api"),
    "full_API": (lambda q: [t for s in q["haystack_sessions"] for t in s], "api"),
}


def work(q, cond):
    turns_fn, reader = CONDS[cond]
    turns = turns_fn(q)
    text, imgs = render_turns(turns, True, img_budget=12)
    pred = call_api_reader(text, imgs, q) if reader == "api" else local_reader(text, imgs, q)
    score = call_judge(JUDGE, build_prompt(q).replace("{pred}", pred))[0]
    return {"qid": q["question_id"], "cond": cond, "score": score, "n_turns": len(turns),
            "n_img": len(imgs), "chars": len(text), "pred": pred[:150], "gold": q["answer"][:80],
            "qsub": q["question_subtype"]}


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 40
    tasks = [(q, c) for q in msr[:n] for c in CONDS]
    rows = []
    t0 = time.time()
    with ThreadPoolExecutor(6) as ex:
        for r in ex.map(lambda t: work(*t), tasks):
            rows.append(r)
            if len(rows) % 20 == 0:
                print(f"[{len(rows)}/{len(tasks)}] ({time.time()-t0:.0f}s)", flush=True)

    print(f"\n=== 多会话推理瓶颈归因 (n={n}) ===")
    print(f"{'cond':18s} {'acc':>6s} {'turns':>6s} {'imgs':>5s} {'chars':>7s}")
    for c in CONDS:
        rs = [r for r in rows if r["cond"] == c]
        print(f"{c:18s} {sum(r['score'] for r in rs)/len(rs):6.3f} "
              f"{sum(r['n_turns'] for r in rs)/len(rs):6.1f} {sum(r['n_img'] for r in rs)/len(rs):5.1f} "
              f"{sum(r['chars'] for r in rs)/len(rs):7.0f}")

    print(f"\n{'qsub':22s} " + "".join(f"{c:>16s}" for c in CONDS))
    for s in sorted(set(r["qsub"] for r in rows)):
        row = f"{s:22s} "
        for c in CONDS:
            rs = [r for r in rows if r["cond"] == c and r["qsub"] == s]
            row += f"{sum(r['score'] for r in rs)/len(rs):16.3f}"
        print(row)

    # 逐题：哪些题 API 能答对但 7B 不能
    both = {}
    for r in rows:
        both.setdefault(r["qid"], {})[r["cond"]] = r["score"]
    api_only = sum(1 for v in both.values() if v["ev_turns_API"] > v["ev_turns_7B"])
    sess_help = sum(1 for v in both.values() if v["ev_session_API"] > v["ev_turns_API"])
    print(f"\nAPI 答对但 7B 答错: {api_only}/{n}  （读取端能力瓶颈）")
    print(f"证据会话 > 证据轮（API）: {sess_help}/{n}  （上下文证据不足）")

    with open("/root/autodl-tmp/memory-curator-mm/runs/memlens/msr_bottleneck.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print("MSR_BOTTLENECK_DONE")


if __name__ == "__main__":
    main()
