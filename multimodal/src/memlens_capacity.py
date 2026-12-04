"""MemLens 容量地图：用 gold evidence 标注构造 oracle
条件：
  noctx      仅问题
  text_only  全部历史文本（去图）
  oracle_txt 只给证据轮的文本（去图）
  oracle_img 只给证据轮的文本+图片
  full       全部历史文本+全部图片
"""
import base64
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import requests

DATA = "/root/autodl-tmp/memory-curator-mm/data/memlens"
IMG_ROOT = f"{DATA}/release_images"
QUESTIONS = f"{DATA}/dataset_32k.json"


def load_api():
    key = base = ""
    with open("/root/autodl-tmp/memory-curator-mm/.env", encoding="utf-8") as f:
        for line in f:
            if "TP_KEY" in line:
                key = line.split("=", 1)[1].strip().strip("'\"")
            elif "TP_BASE" in line:
                base = line.split("=", 1)[1].strip().strip("'\"")
    return key, base

API_KEY, API_BASE = load_api()
MODEL = "qwen3-vl-plus"


def img_path(img):
    return os.path.join(IMG_ROOT, img["file"])


def render_turns(turns, with_images, img_budget=8):
    """把轮次列表渲染为 (text, [image_paths])"""
    parts, imgs = [], []
    for t in turns:
        content = t["content"]
        if not with_images:
            content = content.replace("<image>", "")
        parts.append(f"{t['role'].capitalize()}: {content}")
        if with_images:
            for im in t.get("images", []):
                p = img_path(im)
                if os.path.exists(p) and len(imgs) < img_budget:
                    imgs.append(p)
    return "\n".join(parts), imgs


def evidence_turns(q):
    """本题的证据轮：has_answer 且所在会话在 answer_session_ids 里"""
    ans_ids = set(q["answer_session_ids"])
    ev = []
    for sid, session in zip(q["haystack_session_ids"], q["haystack_sessions"]):
        if sid in ans_ids:
            ev.extend(t for t in session if t.get("has_answer"))
    return ev


def all_turns(q):
    return [t for s in q["haystack_sessions"] for t in s]


def call_api(text, images, max_tokens=2048):
    content = []
    for p in images:
        with open(p, "rb") as f:
            content.append({"type": "image_url", "image_url": {
                "url": "data:image/jpeg;base64," + base64.b64encode(f.read()).decode()}})
    content.append({"type": "text", "text": text})
    body = {"model": MODEL, "messages": [{"role": "user", "content": content}],
            "max_tokens": max_tokens, "temperature": 0}
    for _ in range(3):
        try:
            r = requests.post(f"{API_BASE}/chat/completions",
                              headers={"Authorization": f"Bearer {API_KEY}"},
                              json=body, timeout=240)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"].strip()
        except Exception:
            time.sleep(3)
    return "ERROR"


def build(q, cond):
    if cond == "noctx":
        return "No evidence available.", []
    if cond == "text_only":
        text, _ = render_turns(all_turns(q), False)
        return text[:60000], []
    if cond == "oracle_txt":
        text, _ = render_turns(evidence_turns(q), False)
        return text, []
    if cond == "oracle_img":
        return render_turns(evidence_turns(q), True, img_budget=8)
    if cond == "full":
        return render_turns(all_turns(q), True, img_budget=16)
    raise ValueError(cond)


PROMPT = ("You are a helpful assistant answering a question about a user's past conversations. "
          "Answer concisely based on the conversation history below. "
          "If the answer cannot be found, reply exactly: Insufficient information.\n\n"
          "Conversation history:\n{evidence}\n\nQuestion: {question}\n\nAnswer:")


def judge(pred, gold, qtype):
    """简化判分：子串匹配 + 数字/短语归一化（正式评测应接官方 LLM judge）"""
    def norm(s):
        s = s.lower().strip().rstrip(".")
        s = re.sub(r"[^\w\s]", " ", s)
        return re.sub(r"\s+", " ", s)
    p, g = norm(pred), norm(gold)
    if not g:
        return 0
    if g in p or p in g:
        return 1
    # 多词答案：覆盖率 ≥ 80%
    gt = set(g.split())
    pt = set(p.split())
    return 1 if gt and len(gt & pt) / len(gt) >= 0.8 else 0


def main():
    cond = sys.argv[1]
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 60
    # 优先用分层抽样的 id 列表
    ids_path = f"{DATA}/stratified_ids.json"
    if os.path.exists(ids_path):
        ids = set(json.load(open(ids_path)))
        qs = [q for q in json.load(open(QUESTIONS)) if q["question_id"] in ids][:n]
    else:
        qs = json.load(open(QUESTIONS))[:n]
    results = []
    t0 = time.time()

    def work(q):
        evidence, images = build(q, cond)
        prompt = PROMPT.format(evidence=evidence, question=q["question"])
        pred = call_api(prompt, images)
        return {"qid": q["question_id"], "qtype": q["question_type"],
                "qsub": q["question_subtype"], "pred": pred[:200],
                "gold": q["answer"], "score": judge(pred, q["answer"], q["question_type"]),
                "n_img": len(images), "ev_chars": len(evidence)}

    with ThreadPoolExecutor(4) as ex:
        for r in ex.map(work, qs):
            results.append(r)
            if len(results) % 10 == 0:
                print(f"[{cond} {len(results)}/{n}] avg={sum(x['score'] for x in results)/len(results):.3f} ({time.time()-t0:.0f}s)", flush=True)

    avg = sum(r["score"] for r in results) / len(results)
    print(f"\n=== {cond} (n={len(results)}) === Overall: {avg:.3f}")
    by_type = {}
    for r in results:
        by_type.setdefault(r["qtype"], []).append(r["score"])
    for t, ss in sorted(by_type.items()):
        print(f"  {t:25s} {sum(ss)/len(ss):.3f} (n={len(ss)})")
    os.makedirs("/root/autodl-tmp/memory-curator-mm/runs/memlens", exist_ok=True)
    with open(f"/root/autodl-tmp/memory-curator-mm/runs/memlens/{cond}_n{n}.jsonl", "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    print(f"{cond.upper()}_DONE")


if __name__ == "__main__":
    main()
