"""BM25 会话检索器 + gold 召回率测量（决定 curator 的输入预算 K）。
检索单位 = haystack session（每题 ~30 个会话，~110K token 总量）。
查询 = question 文本。输出 runs/retrieval.jsonl（每题 top-K 会话索引）。
"""
import argparse, json, math, re
from collections import Counter

DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"


def tokenize(text):
    return re.findall(r"[a-z0-9]+", text.lower())


def session_text(sess):
    return " ".join(t["content"] for t in sess)


def bm25_score(query_terms, doc_tf, doc_len, df, n_docs, avgdl, k1=1.5, b=0.75):
    score = 0.0
    for term in query_terms:
        if term not in doc_tf:
            continue
        idf = math.log((n_docs - df[term] + 0.5) / (df[term] + 0.5) + 1)
        tf = doc_tf[term]
        score += idf * tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avgdl))
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=8)
    ap.add_argument("--data", default=DATA_S)
    ap.add_argument("--out", default="runs/retrieval.jsonl")
    args = ap.parse_args()

    data = json.load(open(args.data))
    results = []
    recall_hits, recall_total, gold_in_top = 0, 0, 0
    for s in data:
        sessions = s["haystack_sessions"]
        qids = s["haystack_session_ids"]
        qterms = tokenize(s["question"])
        # 文档统计
        tfs, lens, df = [], [], Counter()
        for sess in sessions:
            terms = tokenize(session_text(sess))
            tf = Counter(terms)
            tfs.append(tf)
            lens.append(len(terms))
            for t in set(terms):
                df[t] += 1
        n_docs = len(sessions)
        avgdl = sum(lens) / max(n_docs, 1)
        scores = [bm25_score(qterms, tfs[i], lens[i], df, n_docs, avgdl)
                  for i in range(n_docs)]
        order = sorted(range(n_docs), key=lambda i: -scores[i])
        topk = order[:args.k]
        # gold 召回
        gold_idx = {i for i, sid in enumerate(qids) if sid in set(s["answer_session_ids"])}
        hits = len(gold_idx & set(topk))
        recall_hits += hits
        recall_total += len(gold_idx)
        if gold_idx and gold_idx <= set(topk):
            gold_in_top += 1
        results.append({"qid": s["question_id"], "topk_idx": topk,
                        "gold_idx": sorted(gold_idx), "hits": hits,
                        "need": len(gold_idx)})
    import os
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    n = len(results)
    print(f"K={args.k}")
    print(f"session-level gold recall: {recall_hits}/{recall_total} = "
          f"{recall_hits/max(recall_total,1):.3f}")
    print(f"questions with ALL gold in top-K: {gold_in_top}/{n} = {gold_in_top/n:.3f}")


if __name__ == "__main__":
    main()
