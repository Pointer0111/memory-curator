"""独立 judge 复判（Qwen3.5-4B 本地，不同家族于 flash judge）。
读 indep_judge_sample.jsonl → 官方 LME judge prompt → 本地 vLLM（model=reader）→ indep_qwen_judged.jsonl。
增量落盘 + 断点续跑。用法: python judge_vllm.py
"""
import argparse, json, os, time
from concurrent.futures import ThreadPoolExecutor

import requests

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
J_TEMPORAL = J_SINGLE + (
    " In addition, do not penalize off-by-one errors for "
    "the number of days. If the question asks for the number of days/weeks/months, "
    "etc., and the model makes off-by-one errors (e.g., predicting 19 days when "
    "the answer is 18), the model's response is still correct.\n"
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

READER_URL = "http://127.0.0.1:8000/v1/chat/completions"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample", default="runs/indep_judge_sample.jsonl")
    ap.add_argument("--out", default="runs/indep_qwen_judged.jsonl")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()

    data = json.load(open(DATA_S))
    qmap = {s["question_id"]: s for s in data}
    recs = [json.loads(l) for l in open(args.sample, encoding="utf-8")]

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out, encoding="utf-8"):
            try:
                r = json.loads(line)
                done.add(r["qid"] + "|" + r["cond"])
            except Exception:
                pass
    print(f"sample={len(recs)} done={len(done)}", flush=True)

    import threading
    lock = threading.Lock()
    fout = open(args.out, "a", encoding="utf-8")

    def work(r):
        key = r["qid"] + "|" + r["cond"]
        if key in done:
            return
        s = qmap.get(r["qid"])
        if s is None:
            return
        qtype = s["question_type"]
        tpl = J_TEMPORAL if "temporal" in qtype else (
            J_UPDATE if "knowledge-update" in qtype else J_SINGLE)
        prompt = tpl.format(question=s["question"], golden_answer=r["gold"],
                            generated_answer=r["pred"])
        j = -1.0
        for _ in range(3):
            try:
                resp = requests.post(READER_URL, timeout=120, json={
                    "model": "reader",
                    "messages": [{"role": "user", "content": prompt}],
                    "temperature": 0.0, "max_tokens": 16,
                    "chat_template_kwargs": {"enable_thinking": False},
                })
                resp.raise_for_status()
                txt = resp.json()["choices"][0]["message"]["content"].strip().lower()
                j = 1.0 if txt.startswith("yes") else (0.0 if txt.startswith("no") else -1.0)
                if j >= 0:
                    break
            except Exception:
                time.sleep(2)
        rec = dict(r)
        rec["qwen_judge"] = j
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()

    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, recs))
    fout.close()
    n = sum(1 for _ in open(args.out, encoding="utf-8"))
    print(f"judged={n} ({time.time()-t0:.0f}s)", flush=True)
    print("QWEN_JUDGE_DONE", flush=True)


if __name__ == "__main__":
    main()
