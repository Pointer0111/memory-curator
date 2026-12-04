"""方向 3 消融：embedding 语义检索 vs BM25 的召回率对比
用 API 的 qwen3.7-text-embedding-flash 给每轮文本（+图片caption）做嵌入，按与问题的余弦相似度排序
"""
import json
import math
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import load_api
from teacher_curate import number_turns, eval_teacher_selection, qs
from bm25_modal import bm25_rank

API_KEY, API_BASE = load_api()
EMB_MODEL = "qwen3.7-text-embedding-flash"
OUT = "/root/autodl-tmp/memory-curator-mm/runs/memlens/embeddings.json"


def embed(texts, batch=8):
    vecs = []
    for i in range(0, len(texts), batch):
        chunk = [t[:2000] for t in texts[i:i + batch]]
        body = {"model": EMB_MODEL, "input": chunk, "dimensions": 1024}
        for _ in range(3):
            try:
                r = requests.post(f"{API_BASE}/embeddings", headers={"Authorization": f"Bearer {API_KEY}"},
                                  json=body, timeout=60)
                r.raise_for_status()
                vecs.extend(d["embedding"] for d in r.json()["data"])
                break
            except Exception as e:
                print(f"  embed err: {e}", file=sys.stderr)
                time.sleep(1)
        else:
            vecs.extend([[0.0] * 1024] * len(chunk))
    return vecs


def cos(a, b):
    na, nb = math.sqrt(sum(x * x for x in a)), math.sqrt(sum(x * x for x in b))
    return sum(x * y for x, y in zip(a, b)) / (na * nb + 1e-9)


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    cache = json.load(open(OUT)) if __import__("os").path.exists(OUT) else {}
    changed = False
    rows = []
    t0 = time.time()
    for q in qs[:n]:
        qid = q["question_id"]
        _, flat = number_turns(q)
        if qid not in cache:
            texts = [t["content"].replace("<image>", "") + " " +
                     " ".join(im.get("blip_caption", "") for im in t.get("images", []))
                     for _, _, t in flat]
            qv = embed([q["question"]])[0]
            tv = embed(texts)
            cache[qid] = {"q": qv, "turns": tv}
            json.dump(cache, open(OUT, "w"))
        qv, tv = cache[qid]["q"], cache[qid]["turns"]
        print(f"[{len(rows)+1}/{n}] {qid} turns={len(tv)}", flush=True)
        # embedding 排序
        emb_rank = sorted(range(len(tv)), key=lambda i: -cos(qv, tv[i]))
        bm_rank = bm25_rank(q, flat, 10 ** 6)  # 全量排序
        # 混合：归一化后 RRF
        emb_pos = {idx: r for r, idx in enumerate(emb_rank)}
        bm_pos = {idx: r for r, idx in enumerate(bm_rank)}
        rrf = sorted(range(len(tv)), key=lambda i: -(1 / (60 + emb_pos.get(i, 1e6)) + 1 / (60 + bm_pos.get(i, 1e6))))
        rows.append((q, flat, emb_rank, bm_rank, rrf))
    if changed:
        json.dump(cache, open(OUT, "w"))
    print(f"embedded {n} questions ({time.time()-t0:.0f}s)\n")

    print(f"{'k':>3s}  {'BM25':>8s}  {'Embed':>8s}  {'RRF':>8s}   (recall@k)")
    for k in [5, 10, 15, 20, 30]:
        recs = {"bm": [], "emb": [], "rrf": []}
        for q, flat, emb_rank, bm_rank, rrf in rows:
            gold = {i for i, _, t in flat if t.get("has_answer")}
            # 只算 answer_session 内的 has_answer
            from memlens_capacity import evidence_turns
            gold_ids = {id(t) for t in evidence_turns(q)}
            gold = {i for i, _, t in flat if id(t) in gold_ids}
            for name, ranking in [("bm", bm_rank), ("emb", emb_rank), ("rrf", rrf)]:
                top = set(ranking[:k])
                recs[name].append(len(gold & top) / max(len(gold), 1))
        print(f"{k:3d}  {sum(recs['bm'])/len(rows):8.3f}  {sum(recs['emb'])/len(rows):8.3f}  {sum(recs['rrf'])/len(rows):8.3f}")

    # 按题型看 k=15
    print(f"\n分题型 recall@15:")
    for qt in sorted(set(q["question_type"] for q, *_ in rows)):
        sub = [r for r in rows if r[0]["question_type"] == qt]
        from memlens_capacity import evidence_turns
        vals = {"bm": [], "emb": [], "rrf": []}
        for q, flat, emb_rank, bm_rank, rrf in sub:
            gold_ids = {id(t) for t in evidence_turns(q)}
            gold = {i for i, _, t in flat if id(t) in gold_ids}
            for name, ranking in [("bm", bm_rank), ("emb", emb_rank), ("rrf", rrf)]:
                vals[name].append(len(gold & set(ranking[:15])) / max(len(gold), 1))
        print(f"  {qt:25s} bm={sum(vals['bm'])/len(sub):.3f} emb={sum(vals['emb'])/len(sub):.3f} rrf={sum(vals['rrf'])/len(sub):.3f}")
    print("EMB_RECALL_DONE")


if __name__ == "__main__":
    main()
