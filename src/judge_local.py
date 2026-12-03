"""Day-1 阶段B（本地 Windows 版）：判分——读 preds.jsonl 调阿里包月 API judge。
本地跑：D:\\MiniConda\\python.exe judge_local.py --preds preds.jsonl
数据/密钥均在本地项目目录。
"""
import argparse, json, os, re, time
from concurrent.futures import ThreadPoolExecutor

import requests

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_S = os.path.join(BASE_DIR, "..", "data", "longmemeval_s.json")
SECRETS = os.path.join(BASE_DIR, "..", ".env")

J_SINGLE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response is equivalent to the correct answer or contains "
    "all the intermediate steps to get the correct answer, you should also answer "
    "yes. If the response only contains a subset of the information required by "
    "the answer, answer no.\n\n"
    "Question: {question}\n\nCorrect Answer: {golden_answer}\n\n"
    "Model Response: {generated_answer}\n\n"
    "Is the model response correct? Answer yes or no only."
)
J_TEMPORAL = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response is equivalent to the correct answer or contains "
    "all the intermediate steps to get the correct answer, you should also answer "
    "yes. If the response only contains a subset of the information required by "
    "the answer, answer no. In addition, do not penalize off-by-one errors for "
    "the number of days. If the question asks for the number of days/weeks/months, "
    "etc., and the model makes off-by-one errors (e.g., predicting 19 days when "
    "the answer is 18), the model's response is still correct.\n\n"
    "Question: {question}\n\nCorrect Answer: {golden_answer}\n\n"
    "Model Response: {generated_answer}\n\n"
    "Is the model response correct? Answer yes or no only."
)
J_UPDATE = (
    "I will give you a question, a correct answer, and a response from a model. "
    "Please answer yes if the response contains the correct answer. Otherwise, "
    "answer no. If the response contains some previous information along with an "
    "updated answer, the response should be considered as correct as long as the "
    "updated answer is the required answer.\n\n"
    "Question: {question}\n\nCorrect Answer: {golden_answer}\n\n"
    "Model Response: {generated_answer}\n\n"
    "Is the model response correct? Answer yes or no only."
)


def load_secrets(path=SECRETS):
    out = {}
    for line in open(path, encoding="utf-8"):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", default=os.path.join(BASE_DIR, "..", "runs", "day1_preds.jsonl"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    out = args.out or args.preds.replace(".jsonl", "_judged.jsonl")

    sec = load_secrets()
    data = json.load(open(DATA_S, encoding="utf-8"))
    qmap = {s["question_id"]: s for s in data}

    preds = [json.loads(l) for l in open(args.preds, encoding="utf-8")]
    done = set()
    if os.path.exists(out):
        for line in open(out, encoding="utf-8"):
            try:
                r = json.loads(line)
                done.add(r["qid"] + "|" + r["cond"])
            except Exception:
                pass
    print(f"preds={len(preds)} done={len(done)}", flush=True)

    import threading
    lock = threading.Lock()
    fout = open(out, "a", encoding="utf-8")

    def judge_one(r):
        key = r["qid"] + "|" + r["cond"]
        if key in done:
            return
        s = qmap.get(r["qid"])
        if s is None:
            return
        qtype = s["question_type"]
        tpl = J_TEMPORAL if "temporal" in qtype else (
            J_UPDATE if "knowledge-update" in qtype else J_SINGLE)
        prompt = tpl.format(question=s["question"], golden_answer=s["answer"],
                            generated_answer=r["pred"])
        j = -1.0
        for _ in range(4):
            try:
                resp = requests.post(sec["TP_BASE"].rstrip("/") + "/chat/completions",
                                     timeout=90,
                                     headers={"Authorization": f"Bearer {sec['TP_KEY']}"},
                                     json={"model": "deepseek-v4.1-flash-1017",
                                           "messages": [{"role": "user", "content": prompt}],
                                           "temperature": 0.0, "max_tokens": 16,
                                           "enable_thinking": False})
                resp.raise_for_status()
                txt = resp.json()["choices"][0]["message"]["content"].strip().lower()
                j = 1.0 if txt.startswith("yes") else (0.0 if txt.startswith("no") else -1.0)
                if j >= 0:
                    break
            except Exception:
                time.sleep(3)
        rec = dict(r)
        rec["judge"] = j
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(judge_one, preds))
    fout.close()
    print(f"judge elapsed {time.time()-t0:.0f}s", flush=True)

    res = [json.loads(l) for l in open(out, encoding="utf-8")]
    conds = sorted(set(r["cond"] for r in res))
    print("\n=== Day-1 ceiling ladder ===")
    lines = ["| cond | n | acc | judge_fail | dropped>0 |", "|---|---|---|---|---|"]
    for c in conds:
        sub = [r for r in res if r["cond"] == c and r["judge"] >= 0]
        allc = [r for r in res if r["cond"] == c]
        if not allc:
            continue
        acc = sum(r["judge"] for r in sub) / max(len(sub), 1)
        jf = sum(1 for r in allc if r["judge"] < 0)
        dr = sum(1 for r in allc if r.get("dropped", 0) > 0)
        lines.append(f"| {c} | {len(sub)} | {acc:.3f} | {jf} | {dr} |")
        print(lines[-1])
    for anchor in ("oracle",):
        if anchor in conds:
            print(f"\n=== {anchor} by qtype ===")
            for t in sorted(set(r["qtype"] for r in res)):
                sub = [r for r in res if r["cond"] == anchor and r["qtype"] == t and r["judge"] >= 0]
                if sub:
                    print(f"  {t}: n={len(sub)} acc={sum(r['judge'] for r in sub)/len(sub):.3f}")
    with open(out.replace(".jsonl", "_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("JUDGE_DONE", flush=True)


if __name__ == "__main__":
    main()
