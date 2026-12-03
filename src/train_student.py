"""学生 SFT v2：4B LoRA 学习教师 v3 的策展映射（BM25 候选+问题 → payload）。
输入 = curator_io.build_input（与教师 v3 完全同款）。
种子随机划分 400 train / 96 test。监督仅 payload token。
用法: python train_student.py --payloads runs/teacher_payloads_v3.jsonl --out runs/student_lora
"""
import argparse, json, os, random, time

import torch
from torch.utils.data import Dataset
from transformers import (AutoModelForCausalLM, AutoTokenizer,
                          Trainer, TrainingArguments)
from peft import LoraConfig, get_peft_model

import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from curator_io import build_input

MODEL = "/root/autodl-tmp/models/Qwen3.5-4B"
DATA_S = "/root/autodl-tmp/memory-curator/data/longmemeval_s.json"
RETRIEVAL = "/root/autodl-tmp/memory-curator/runs/retrieval.jsonl"
MAXLEN = 32768


class CuratorDataset(Dataset):
    def __init__(self, tok, items):
        self.samples = []
        skipped_long = 0
        for s, cand, payload in items:
            prompt = build_input(s, cand)
            pids = tok(prompt, add_special_tokens=False).input_ids
            tids = tok("\n" + payload.strip(), add_special_tokens=False).input_ids
            ids = pids + tids + [tok.eos_token_id]
            if len(ids) > MAXLEN:
                skipped_long += 1
                continue
            labels = [-100] * len(pids) + tids + [tok.eos_token_id]
            self.samples.append((ids, labels))
        print(f"dataset: {len(self.samples)} samples, skipped_long={skipped_long}",
              flush=True)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        ids, labels = self.samples[i]
        return {"input_ids": ids, "labels": labels}


def collate(batch, pad_id):
    maxlen = max(len(x["input_ids"]) for x in batch)
    input_ids, labels, attn = [], [], []
    for x in batch:
        n = len(x["input_ids"])
        pad = maxlen - n
        input_ids.append(x["input_ids"] + [pad_id] * pad)
        labels.append(x["labels"] + [-100] * pad)
        attn.append([1] * n + [0] * pad)
    return {"input_ids": torch.tensor(input_ids),
            "labels": torch.tensor(labels),
            "attention_mask": torch.tensor(attn)}


class TailTrainer(Trainer):
    """只对尾部（payload 段）计算 logits 的训练器——避免 32K×150K 词表全量物化 OOM。
    监督 token 全在序列尾部（prompt 被掩码），logits_to_keep 只算需要的尾部。"""

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.pop("labels")
        n_keep = int((labels[0] != -100).sum().item()) + 2
        outputs = model(input_ids=inputs["input_ids"],
                        attention_mask=inputs["attention_mask"],
                        logits_to_keep=n_keep)
        logits = outputs.logits                       # [B, n_keep, V]
        lab = labels[:, -n_keep:].contiguous()         # [B, n_keep]
        shift_logits = logits[:, :-1, :].reshape(-1, logits.shape[-1])
        shift_labels = lab[:, 1:].reshape(-1)
        loss = torch.nn.functional.cross_entropy(
            shift_logits.float(), shift_labels, ignore_index=-100)
        return (loss, outputs) if return_outputs else loss


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--payloads", default="runs/teacher_payloads_v3.jsonl")
    ap.add_argument("--out", default="runs/student_lora")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    torch.manual_seed(args.seed)

    tok = AutoTokenizer.from_pretrained(MODEL)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    data = json.load(open(DATA_S))
    qmap = {s["question_id"]: s for s in data}
    retr = {r["qid"]: r for r in (json.loads(l) for l in open(RETRIEVAL))}
    payloads = [json.loads(l) for l in open(args.payloads, encoding="utf-8")]
    items = [(qmap[r["qid"]], sorted(retr[r["qid"]]["topk_idx"]), r["payload"])
             for r in payloads
             if r["payload"] and r["qid"] in qmap and r["qid"] in retr]

    rng = random.Random(args.seed)
    idx = list(range(len(items)))
    rng.shuffle(idx)
    n_test = min(96, len(items) // 5)
    test_items = [items[i] for i in idx[:n_test]]
    train_items = [items[i] for i in idx[n_test:]]
    json.dump([s["question_id"] for s, _, _ in test_items],
              open(f"{args.out}/test_qids.json", "w"))
    print(f"train={len(train_items)} test={len(test_items)}", flush=True)

    ds = CuratorDataset(tok, train_items)

    model = AutoModelForCausalLM.from_pretrained(
        MODEL, dtype=torch.bfloat16).to("cuda")
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model.config.use_cache = False
    lcfg = LoraConfig(r=32, lora_alpha=64, lora_dropout=0.05,
                      target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
                      task_type="CAUSAL_LM")
    model = get_peft_model(model, lcfg)
    model.print_trainable_parameters()

    targs = TrainingArguments(
        output_dir=args.out, num_train_epochs=args.epochs,
        per_device_train_batch_size=1, gradient_accumulation_steps=8,
        learning_rate=args.lr, warmup_steps=10, lr_scheduler_type="cosine",
        logging_steps=5, save_strategy="epoch", bf16=True,
        gradient_checkpointing=True, report_to=[],
        dataloader_num_workers=2, remove_unused_columns=False,
    )
    trainer = TailTrainer(model=model, args=targs, train_dataset=ds,
                          data_collator=lambda b: collate(b, tok.pad_token_id))
    t0 = time.time()
    trainer.train()
    model.save_pretrained(f"{args.out}/adapter")
    print(f"TRAIN_DONE ({time.time()-t0:.0f}s) -> {args.out}/adapter", flush=True)


if __name__ == "__main__":
    main()
