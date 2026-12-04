"""训练学生策展器：Qwen2.5-VL-7B + LoRA，纯文本输入，输出 (retriever, k, need_img) JSON
输入：问题 + 检索分数特征摘要（BM25 top 和 embedding top 的分数分布、重叠度）
输出：{"retriever": "bm25"|"emb", "k": int, "need_images": bool}
"""
import json
import os
import random
import sys

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")
from memlens_capacity import DATA
from teacher_curate import number_turns
from bm25_modal import bm25_rank
from emb_recall import cos, OUT as EMB_PATH

cache = {}
import os as _os
EMB_DIR = "/root/autodl-tmp/memory-curator-mm/runs/memlens/emb_cache"
if _os.path.exists(EMB_DIR):
    for f in _os.listdir(EMB_DIR):
        try:
            cache[f[:-5]] = json.load(open(f"{EMB_DIR}/{f}"))
        except Exception:
            pass
qs_all = {q["question_id"]: q for q in json.load(open(f"{DATA}/dataset_32k.json"))}

PROMPT_TPL = """You are a memory curator for a multimodal conversation assistant. Given a question and retrieval statistics, decide how to gather evidence.

Output ONLY a JSON object: {{"retriever": "bm25" or "emb", "k": <int>, "need_images": true or false}}

- retriever: "bm25" if the question asks about specific names/numbers/dates (lexical match works better); "emb" if it asks about semantic content (paraphrased facts, updated knowledge).
- k: number of turns to retrieve. Use small k (5-10) for single-fact lookups; large k (20-30) for questions needing multi-session aggregation.
- need_images: true if the answer likely depends on visual content (photos, layouts, spatial descriptions); false if text suffices.

Question: {question}

Retrieval statistics:
{stats}

JSON:"""


def stats_summary(q, flat):
    """构造检索统计特征：BM25 和 emb 的 top 分数、重叠、分布"""
    bm = bm25_rank(q, flat, 30)
    c = cache[q["question_id"]]
    emb_scores = sorted((cos(c["q"], v) for v in c["turns"]), reverse=True)
    bm_set, emb_set = set(bm[:10]), set(sorted(range(len(flat)), key=lambda i: -cos(c["q"], c["turns"][i]))[:10])
    return (f"- total turns: {len(flat)}\n"
            f"- BM25 hits (nonzero): {len(bm)}\n"
            f"- embedding top-1/5/10 similarity: {emb_scores[0]:.3f} / {emb_scores[4]:.3f} / {emb_scores[9]:.3f}\n"
            f"- BM25 vs embedding top-10 overlap: {len(bm_set & emb_set)}/10\n"
            f"- question words: {len(q['question'].split())}")


def to_example(label):
    q = qs_all[label["qid"]]
    _, flat = number_turns(q)
    prompt = PROMPT_TPL.format(question=q["question"], stats=stats_summary(q, flat))
    target = json.dumps({"retriever": label["retriever"], "k": label["k"],
                         "need_images": label["need_img"]})
    return {"prompt": prompt, "target": target, "qid": label["qid"]}


def main():
    labels = json.load(open("/root/autodl-tmp/memory-curator-mm/runs/memlens/curation_labels.json"))
    random.Random(42).shuffle(labels)
    test_ids = set(json.load(open(f"{DATA}/stratified_ids.json")))  # 分层 60 题作测试
    train = [to_example(l) for l in labels if l["qid"] not in test_ids]
    test = [to_example(l) for l in labels if l["qid"] in test_ids]
    os.makedirs("/root/autodl-tmp/memory-curator-mm/runs/curator_sft", exist_ok=True)
    json.dump(train, open("/root/autodl-tmp/memory-curator-mm/runs/curator_sft/train.json", "w"), ensure_ascii=False)
    json.dump(test, open("/root/autodl-tmp/memory-curator-mm/runs/curator_sft/test.json", "w"), ensure_ascii=False)
    print(f"train={len(train)} test={len(test)}")
    print("\n--- sample ---\n" + train[0]["prompt"][-500:] + "\n→ " + train[0]["target"])


if __name__ == "__main__":
    main()
