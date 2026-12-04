"""用 oracle 反推策展标签：对每题计算最优 (retriever, k, need_img)
标签定义：在所有 (检索器, k) 组合中，选使 gold 证据轮召回最大的组合；k 取满足召回 ≥ 0.99 的最小值
need_img：gold 证据轮是否含图 且 该题型在 oracle_txt vs oracle_img 中视觉有增益
"""
import json
import sys
from collections import Counter

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import evidence_turns, DATA
from teacher_curate import number_turns, qs
from bm25_modal import bm25_rank
from emb_recall import cos, OUT as EMB_PATH

cache = {}
EMB_DIR = "/root/autodl-tmp/memory-curator-mm/runs/memlens/emb_cache"
import os as _os
if _os.path.exists(EMB_DIR):
    for f in _os.listdir(EMB_DIR):
        try:
            cache[f[:-5]] = json.load(open(f"{EMB_DIR}/{f}"))
        except Exception:
            pass
qs_all = {q["question_id"]: q for q in json.load(open(f"{DATA}/dataset_32k.json"))}

# 视觉增益真值：按题型的 oracle_txt vs oracle_img（来自容量地图）
VISUAL_GAIN = {
    "information_extraction": True,   # 0.00 → 0.80
    "knowledge_update": False,        # 0.87 → 0.87
    "multi_session_reasoning": True,  # 0.20 → 0.33
    "temporal_reasoning": False,      # 0.47 → 0.47
}
K_CANDS = [5, 10, 15, 20, 30]


def gold_indices(q, flat):
    gold_ids = {id(t) for t in evidence_turns(q)}
    return {i for i, _, t in flat if id(t) in gold_ids}


def rank_of(q, flat, retriever):
    if retriever == "bm25":
        return bm25_rank(q, flat, 10 ** 6)
    c = cache[q["question_id"]]
    return sorted(range(len(flat)), key=lambda i: -cos(c["q"], c["turns"][i]))


def best_config(q, flat, gold):
    """返回 (retriever, k, recall)——召回最高者，平局取 k 小"""
    best = None
    for ret in ["bm25", "emb"]:
        ranking = rank_of(q, flat, ret)
        for k in K_CANDS:
            rec = len(gold & set(ranking[:k])) / max(len(gold), 1)
            key = (rec, -k)
            if best is None or key > best[0]:
                best = (key, ret, k, rec)
    return best[1], best[2], best[3]


def main():
    n = int(sys.argv[1]) if len(sys.argv) > 1 else len(qs)
    # 分层：每题型取 n_per 题，保证 IE 题被包含
    n_per = int(sys.argv[1]) if len(sys.argv) > 1 else 90
    by_t = {}
    for q in qs_all.values():
        if q["question_type"] != "answer_refusal":
            by_t.setdefault(q["question_type"], []).append(q)
    all_qs = [q for t in sorted(by_t) for q in by_t[t][:n_per]]
    n = len(all_qs)
    labels = []
    for qi, q in enumerate(all_qs[:n]):
        _, flat = number_turns(q)
        # 确保有 embedding 缓存（每题独立文件，防写坏）
        import os as _os
        EMB_DIR = "/root/autodl-tmp/memory-curator-mm/runs/memlens/emb_cache"
        _os.makedirs(EMB_DIR, exist_ok=True)
        emb_file = f"{EMB_DIR}/{q['question_id']}.json"
        if _os.path.exists(emb_file):
            cache[q["question_id"]] = json.load(open(emb_file))
        elif q["question_id"] not in cache:
            from emb_recall import embed
            texts = [t["content"].replace("<image>", "") + " " +
                     " ".join(im.get("blip_caption", "") for im in t.get("images", []))
                     for _, _, t in flat]
            cache[q["question_id"]] = {"q": embed([q["question"]])[0], "turns": embed(texts)}
            json.dump(cache[q["question_id"]], open(emb_file, "w"))
            if (qi + 1) % 20 == 0:
                print(f"embedded {qi+1}/{n}", flush=True)
        gold = gold_indices(q, flat)
        ret, k, rec = best_config(q, flat, gold)
        ev_imgs = any(t.get("images") for t in evidence_turns(q))
        need_img = ev_imgs and VISUAL_GAIN[q["question_type"]]
        labels.append({
            "qid": q["question_id"], "qtype": q["question_type"], "qsub": q["question_subtype"],
            "question": q["question"],
            "retriever": ret, "k": k, "recall_at_k": rec,
            "gold_has_img": ev_imgs, "need_img": need_img,
            "n_gold": len(gold),
        })

    print(f"=== 策展标签分布 (n={len(labels)}) ===")
    print("检索器:", dict(Counter(l["retriever"] for l in labels)))
    print("k:", dict(sorted(Counter(l["k"] for l in labels).items())))
    print("need_img:", dict(Counter(l["need_img"] for l in labels)))
    print(f"平均召回: {sum(l['recall_at_k'] for l in labels)/len(labels):.3f}")
    print("\n分题型:")
    for t in sorted(set(l["qtype"] for l in labels)):
        ls = [l for l in labels if l["qtype"] == t]
        print(f"  {t:25s} ret={dict(Counter(l['retriever'] for l in ls))} "
              f"k_med={sorted(l['k'] for l in ls)[len(ls)//2]} "
              f"img={sum(l['need_img'] for l in ls)}/{len(ls)} "
              f"recall={sum(l['recall_at_k'] for l in ls)/len(ls):.3f}")
    out = "/root/autodl-tmp/memory-curator-mm/runs/memlens/curation_labels.json"
    json.dump(labels, open(out, "w"), ensure_ascii=False, indent=1)
    print(f"\nLABELS_DONE → {out}")


if __name__ == "__main__":
    main()
