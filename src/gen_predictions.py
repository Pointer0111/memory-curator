"""Day-1 阶段A：生成预测（在 memt 跑，transformers 批量，离线无网络依赖）。
条件: nomem / oracle / full / oracle_last{K}（答案会话末K轮=预算轴）/ oracle_noise{N}（+N干扰会话=噪声轴）。
按 prompt 长度分桶组批，增量落盘 + 断点续跑。
用法: python gen_predictions.py --n 500 --conds nomem,oracle,full --out runs/day1_preds.jsonl
"""
import argparse, json, os, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MEMT_MODEL = "/root/autodl-tmp/models/Qwen3.5-4B"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"
MAXTOK = 30500


def count_tokens(msgs, tok):
    """transformers 5.x 的 apply_chat_template 返回 BatchEncoding，健壮提取 token 数"""
    r = tok.apply_chat_template(msgs, tokenize=True, enable_thinking=False)
    try:
        ids = r["input_ids"]
        if ids and isinstance(ids[0], (list, tuple)):
            ids = ids[0]
        return len(ids)
    except Exception:
        return len(r)


def build_messages(s, cond, tok):
    qmsg = {"role": "user", "content": s["question"]}
    if cond == "nomem":
        return [qmsg], 0
    if cond.startswith("oracle_last"):
        K = int(cond.split("last")[1])
        keep = set(s["answer_session_ids"])
        turns = [t for sid, sess in zip(s["haystack_session_ids"], s["haystack_sessions"])
                 if sid in keep for t in sess]
        msgs = turns[-K:] + [qmsg]
        return msgs, 0
    if cond.startswith("oracle_noise"):
        N = int(cond.split("noise")[1])
        keep = set(s["answer_session_ids"])
        import random as _r
        rng = _r.Random(s["question_id"])          # 确定性干扰选择
        others = [i for i, sid in enumerate(s["haystack_session_ids"])
                  if sid not in keep]
        noise = rng.sample(others, min(N, len(others))) if others else []
        chosen = sorted(noise + [i for i, sid in enumerate(s["haystack_session_ids"])
                                 if sid in keep])
        sessions = [s["haystack_sessions"][i] for i in chosen]
        dropped = 0
        while True:
            msgs = [t for sess in sessions for t in sess] + [qmsg]
            n = count_tokens(msgs, tok)
            if n <= MAXTOK or len(sessions) <= 1:
                break
            sessions = sessions[1:]
            dropped += 1
        return msgs, dropped
    if cond == "oracle":
        keep = set(s["answer_session_ids"])
        sessions = [sess for sid, sess in zip(s["haystack_session_ids"], s["haystack_sessions"])
                    if sid in keep]
    else:
        sessions = list(s["haystack_sessions"])
    dropped = 0
    while True:
        msgs = [t for sess in sessions for t in sess] + [qmsg]
        n = count_tokens(msgs, tok)
        if n <= MAXTOK or len(sessions) <= 1:
            break
        sessions = sessions[1:]
        dropped += 1
    return msgs, dropped


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=500)
    ap.add_argument("--conds", default="nomem,oracle,full")
    ap.add_argument("--out", default="runs/day1_preds.jsonl")
    ap.add_argument("--batch-tokens", type=int, default=100000)
    ap.add_argument("--batch-max", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)

    tok = AutoTokenizer.from_pretrained(MEMT_MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MEMT_MODEL, dtype=torch.bfloat16).to("cuda")
    model.eval()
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

    fout = open(args.out, "a", encoding="utf-8")

    def encode(msgs):
        text = tok.apply_chat_template(msgs, tokenize=False,
                                       add_generation_prompt=True, enable_thinking=False)
        return tok(text, return_tensors="pt").input_ids[0]

    for cond in args.conds.split(","):
        pend = []
        for s in data:
            if (s["question_id"], cond) in done:
                continue
            msgs, dropped = build_messages(s, cond, tok)
            ids = encode(msgs)
            pend.append((s, ids, dropped))
        pend.sort(key=lambda x: x[1].shape[0])
        print(f"[{cond}] pending={len(pend)}", flush=True)
        i = 0
        t0 = time.time()
        while i < len(pend):
            batch = [pend[i]]
            tsum = pend[i][1].shape[0]
            j = i + 1
            while (j < len(pend) and len(batch) < args.batch_max
                   and tsum + pend[j][1].shape[0] <= args.batch_tokens):
                batch.append(pend[j])
                tsum += pend[j][1].shape[0]
                j += 1
            maxlen = max(b[1].shape[0] for b in batch)
            if maxlen * len(batch) > 160000:      # padded 显存保护
                while len(batch) > 1 and maxlen * len(batch) > 160000:
                    batch.pop()
                    j -= 1
            ids = torch.full((len(batch), maxlen), tok.pad_token_id, dtype=torch.long)
            mask = torch.zeros((len(batch), maxlen), dtype=torch.long)
            for bi, (_, x, _) in enumerate(batch):
                ids[bi, maxlen - x.shape[0]:] = x
                mask[bi, maxlen - x.shape[0]:] = 1
            with torch.no_grad():
                out = model.generate(ids.cuda(), attention_mask=mask.cuda(),
                                     max_new_tokens=128, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            gen = out[:, maxlen:]
            for bi, (s, _, dropped) in enumerate(batch):
                pred = tok.decode(gen[bi], skip_special_tokens=True).strip()
                rec = {"qid": s["question_id"], "cond": cond, "qtype": s["question_type"],
                       "dropped": dropped, "pred": pred[:400], "gold": s["answer"]}
                fout.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fout.flush()
            i = j
            if (i // 25) != ((i - len(batch)) // 25):
                print(f"[{cond}] {i}/{len(pend)} ({time.time()-t0:.0f}s)", flush=True)
        print(f"[{cond}] DONE ({time.time()-t0:.0f}s)", flush=True)
    fout.close()
    print("GEN_DONE", flush=True)


if __name__ == "__main__":
    main()
