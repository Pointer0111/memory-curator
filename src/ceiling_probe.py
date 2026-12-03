"""Day-1 容量探针：LongMemEval 天花板三点阶梯（对话域 read-time curator 项目的第一块基石）。

条件（同批同题配对）：
  nomem   只给问题（地板）
  oracle  answer_session_ids 的原始会话作上下文（完美检索零策展的上限）
  full    全部 haystack 会话（长上下文直接堆的上限）

读取端 = 本地 vLLM Qwen3.5-4B（model=reader, enable_thinking=False, greedy 128 tok）
评测端 = 包月 deepseek-v4.1-flash（官方 LongMemEval judge prompt 按题型选择）
增量落盘 jsonl + 断点续跑（按 question_id+cond 跳过）。

用法: python ceiling_probe.py --n 500 --conds nomem,oracle,full --out runs/day1_ceiling.jsonl
"""
import argparse, json, os, re, time
from concurrent.futures import ThreadPoolExecutor

import requests
from transformers import AutoTokenizer

MEMT_MODEL = "/root/autodl-tmp/models/Qwen3.5-4B"
READER_URL = "http://127.0.0.1:8000/v1/chat/completions"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"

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


def load_secrets(path="/root/secrets.env"):
    out = {}
    for line in open(path):
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        m = re.match(r"(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)=(.*)$", line)
        if m:
            out[m.group(1)] = m.group(2).strip().strip('"').strip("'")
    return out


def reader_chat(messages, max_tokens=128, timeout=180):
    for _ in range(3):
        try:
            r = requests.post(READER_URL, timeout=timeout, json={
                "model": "reader", "messages": messages,
                "temperature": 0.0, "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
            })
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            time.sleep(2)
    return ""


def judge(question, gold, pred, sec):
    tpl = J_TEMPORAL if "temporal" in question.get("question_type", "") else (
        J_UPDATE if "knowledge-update" in question.get("question_type", "") else J_SINGLE)
    prompt = tpl.format(question=question.get("question", ""),
                        golden_answer=gold, generated_answer=pred)
    try:
        r = requests.post(sec["TP_BASE"].rstrip("/") + "/chat/completions", timeout=90,
                          headers={"Authorization": f"Bearer {sec['TP_KEY']}"},
                          json={"model": "deepseek-v4.1-flash-1017",
                                "messages": [{"role": "user", "content": prompt}],
                                "temperature": 0.0, "max_tokens": 16,
                                "enable_thinking": False})
        r.raise_for_status()
        txt = r.json()["choices"][0]["message"]["content"].strip().lower()
        return 1.0 if txt.startswith("yes") else (0.0 if txt.startswith("no") else -1.0)
    except Exception:
        return -1.0


def build_messages(s, cond, tok):
    qmsg = {"role": "user", "content": s["question"]}
    if cond == "nomem":
        return [qmsg], 0
    if cond == "oracle":
        keep = set(s["answer_session_ids"])
        sessions = [sess for sid, sess in zip(s["haystack_session_ids"], s["haystack_sessions"])
                    if sid in keep]
    else:
        sessions = list(s["haystack_sessions"])
    dropped = 0
    while True:
        msgs = [t for sess in sessions for t in sess] + [qmsg]
        n = len(tok.apply_chat_template(msgs, tokenize=True, enable_thinking=False))
        if n <= 30500 or len(sessions) <= 1:
            break
        sessions = sessions[1:]     # 超长时丢最早会话（记录丢弃数）
        dropped += 1
    return msgs, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--conds", default="nomem,oracle,full")
    ap.add_argument("--out", default="runs/day1_ceiling.jsonl")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    sec = load_secrets()
    tok = AutoTokenizer.from_pretrained(MEMT_MODEL)
    data = json.load(open(DATA_S))[:args.n]
    print(f"questions={len(data)} conds={args.conds}", flush=True)

    done = set()
    if os.path.exists(args.out):
        for line in open(args.out):
            try:
                r = json.loads(line)
                done.add((r["qid"], r["cond"]))
            except Exception:
                pass
    print(f"resume: {len(done)} done", flush=True)

    lock = __import__("threading").Lock()
    fout = open(args.out, "a", encoding="utf-8")

    def work(s, cond):
        key = (s["question_id"], cond)
        if key in done:
            return None
        msgs, dropped = build_messages(s, cond, tok)
        t0 = time.time()
        pred = reader_chat(msgs)
        j = judge(s, s["answer"], pred, sec)
        rec = {"qid": s["question_id"], "cond": cond, "qtype": s["question_type"],
               "dropped": dropped, "pred": pred[:200], "gold": s["answer"],
               "judge": j, "dt": round(time.time() - t0, 1)}
        with lock:
            fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fout.flush()
        return rec

    jobs = [(s, c) for c in args.conds.split(",") for s in data]
    t0 = time.time()
    with ThreadPoolExecutor(args.workers) as ex:
        n = 0
        for _ in ex.map(lambda a: work(*a), jobs):
            n += 1
            if n % 25 == 0:
                print(f"{n}/{len(jobs)} ({time.time()-t0:.0f}s)", flush=True)
    fout.close()

    # 汇总
    res = [json.loads(l) for l in open(args.out)]
    print("\n=== Day-1 天花板阶梯 ===")
    lines = ["| cond | n | acc | judge_fail | dropped>0 |", "|---|---|---|---|---|"]
    for c in args.conds.split(","):
        sub = [r for r in res if r["cond"] == c and r["judge"] >= 0]
        allc = [r for r in res if r["cond"] == c]
        acc = sum(r["judge"] for r in sub) / max(len(sub), 1)
        jf = sum(1 for r in allc if r["judge"] < 0)
        dr = sum(1 for r in allc if r.get("dropped", 0) > 0)
        lines.append(f"| {c} | {len(sub)} | {acc:.3f} | {jf} | {dr} |")
        print(lines[-1])
    # 按题型
    print("\n=== oracle 按题型 ===")
    for t in sorted(set(r["qtype"] for r in res)):
        sub = [r for r in res if r["cond"] == "oracle" and r["qtype"] == t and r["judge"] >= 0]
        if sub:
            print(f"  {t}: n={len(sub)} acc={sum(r['judge'] for r in sub)/len(sub):.3f}")
    with open(args.out.replace(".jsonl", "_summary.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("DAY1_DONE", flush=True)


if __name__ == "__main__":
    main()
