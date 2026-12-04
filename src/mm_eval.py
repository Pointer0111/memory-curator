"""LME-V2 多模态记忆评测——独立轻量 runner
用法: python mm_eval.py --cond text_rag --n 20 --tier small

条件:
  no_context   仅问题，无证据
  text_rag     BM25 检索 → 文本证据（goal+thought+accessibility_tree 摘要）
  text_curated BM25 检索 → API VL 模型策展为紧凑文本摘要
  vl_rag       BM25 检索 → 文本证据 + 原始截图 → 本地 VL 读取端
"""
import argparse
import base64
import json
import os
import re
import time
from pathlib import Path

import requests

# ===== 路径 =====
DATA = "/root/autodl-tmp/memory-curator-mm/data/longmemeval-v2"
SCREENSHOT_DIR = DATA  # tar 解压后的 screenshots/ 目录

# ===== API =====
def load_api_key():
    """从 .env 或环境变量加载 API key"""
    key = os.environ.get("TP_KEY", "")
    if key:
        return key, os.environ.get("TP_BASE", "https://ws-yzarmt4ld5x40w0p.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")
    # 尝试从 .env 加载
    env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
    if not os.path.exists(env_path):
        env_path = "/root/autodl-tmp/memory-curator/.env"
    if os.path.exists(env_path):
        for line in open(env_path, encoding="utf-8"):
            line = line.strip()
            if line.startswith("export TP_KEY="):
                key = line.split("=", 1)[1].strip("'\"")
            elif line.startswith("export TP_BASE="):
                base = line.split("=", 1)[1].strip("'\"")
    return key, os.environ.get("TP_BASE", "https://ws-yzarmt4ld5x40w0p.cn-beijing.maas.aliyuncs.com/compatible-mode/v1")

API_KEY, API_BASE = load_api_key()

# 本地 vLLM
VLLM_URL = "http://127.0.0.1:8000/v1/chat/completions"


def load_data(tier="small"):
    questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
    haystack = json.load(open(f"{DATA}/haystacks/lme_v2_{tier}.json"))
    return questions, haystack


def load_trajectories():
    """延迟加载 trajectories.jsonl（可能还没下载完）"""
    path = f"{DATA}/trajectories.jsonl"
    if not os.path.exists(path):
        return None
    return {t["id"]: t for t in (json.loads(l) for l in open(path))}


# ===== BM25 检索 =====
def bm25_search(query, trajectories, top_k=10):
    """简单的 token 重叠排序（比标准 BM25 简化，但对短 goal 文本够用）"""
    from collections import Counter
    import math

    q_tokens = set(query.lower().split())
    scored = []
    for tid, traj in trajectories.items():
        text = (traj.get("goal", "") + " " +
                " ".join(s.get("thought", "") or "" for s in traj.get("states", [])[:5]))
        t_tokens = set(text.lower().split())
        overlap = len(q_tokens & t_tokens)
        if overlap > 0:
            # 简单 TF-IDF-ish
            scored.append((overlap / math.log(len(t_tokens) + 2), tid))
    scored.sort(reverse=True)
    return [tid for _, tid in scored[:top_k]]


# ===== 证据构造 =====
def build_text_evidence(traj, max_chars=2000):
    """从轨迹构造文本证据"""
    parts = [f"[Goal] {traj.get('goal', '')}"]
    parts.append(f"[Outcome] {traj.get('outcome', '')}")
    for s in traj.get("states", [])[:10]:
        if s.get("thought"):
            parts.append(f"[Thought] {s['thought'][:200]}")
        if s.get("accessibility_tree"):
            tree = s["accessibility_tree"][:500]
            parts.append(f"[Page] {tree}")
        if len("\n".join(parts)) > max_chars:
            break
    return "\n".join(parts)[:max_chars]


def get_screenshot_paths(traj, max_imgs=5):
    """获取轨迹的截图路径"""
    paths = []
    for s in traj.get("states", []):
        if s.get("screenshot"):
            p = os.path.join(SCREENSHOT_DIR, s["screenshot"])
            if os.path.exists(p):
                paths.append(p)
        if len(paths) >= max_imgs:
            break
    return paths


# ===== 读取端调用 =====
def call_api_vl(model, text, images=None, max_tokens=512):
    """调用 API 的 VL 模型"""
    headers = {"Authorization": f"Bearer {API_KEY}"}
    content = []
    if images:
        for img_path in images[:5]:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    content.append({"type": "text", "text": text})
    body = {
        "model": model,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
        "enable_thinking": False,
    }
    for attempt in range(3):
        try:
            r = requests.post(f"{API_BASE}/chat/completions", headers=headers,
                              json=body, timeout=120)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {e}"
            time.sleep(5)


def call_local_vllm(text, images=None, max_tokens=512):
    """调用本地 vLLM"""
    content = []
    if images:
        for img_path in images[:5]:
            with open(img_path, "rb") as f:
                b64 = base64.b64encode(f.read()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    content.append({"type": "text", "text": text})
    body = {
        "model": "vl_reader",
        "messages": [{"role": "user", "content": content}],
        "max_tokens": max_tokens,
        "temperature": 0,
    }
    for attempt in range(3):
        try:
            r = requests.post(VLLM_URL, json=body, timeout=180)
            r.raise_for_status()
            return r.json()["choices"][0]["message"]["content"]
        except Exception as e:
            if attempt == 2:
                return f"ERROR: {e}"
            time.sleep(5)


# ===== 答案抽取与评测 =====
def extract_boxed(text):
    m = re.search(r"\\boxed\{([^}]+)\}", text)
    return m.group(1) if m else text.strip()[:200]


def eval_answer(pred, gold, eval_spec):
    """简化版评测（对 norm_phrase_set_match 做基本处理）"""
    pred_l = pred.lower().strip()
    gold_l = gold.lower().strip()
    if pred_l == gold_l:
        return 1.0
    # 分词 F1
    p_tokens = set(re.findall(r"\w+", pred_l))
    g_tokens = set(re.findall(r"\w+", gold_l))
    if not g_tokens:
        return 0.0
    overlap = len(p_tokens & g_tokens)
    precision = overlap / max(len(p_tokens), 1)
    recall = overlap / len(g_tokens)
    f1 = 2 * precision * recall / max(precision + recall, 1e-8)
    return f1


# ===== 主流程 =====
DOMAIN_PROMPTS = {
    "web": "You are an experienced colleague in a web browsing environment with a customized shopping website, shopping admin CMS, and forum website. Answer based on the provided evidence. If you do not know the answer, output exactly \\boxed{UNKNOWN}. Do not guess.",
    "enterprise": "You are an experienced colleague working with a ServiceNow portal. Answer based on the provided evidence. If you do not know the answer, output exactly \\boxed{UNKNOWN}. Do not guess.",
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cond", default="text_rag")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--tier", default="small")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--out", default="runs/mm_eval")
    ap.add_argument("--reader", default="api", choices=["api", "local"])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    questions, haystack = load_data(args.tier)
    trajs = load_trajectories()
    if trajs is None:
        print("ERROR: trajectories.jsonl not yet downloaded")
        return

    # 限制题数
    questions = questions[:args.n]
    results = []
    t0 = time.time()

    for qi, q in enumerate(questions):
        qid = q["id"]
        traj_ids = haystack.get(qid, [])[:args.top_k]
        domain = q["domain"]
        system = DOMAIN_PROMPTS.get(domain, DOMAIN_PROMPTS["web"])

        # 构造证据
        if args.cond == "no_context":
            evidence_text = "No evidence available."
            images = []
        elif args.cond == "all_goals":
            # 全部轨迹的 goal + outcome（文本充足但无截图）
            traj_list = [trajs[tid] for tid in traj_ids if tid in trajs]
            parts = []
            for t in traj_list:
                parts.append(f"Goal: {t.get('goal', '')} | Outcome: {t.get('outcome', '')}")
            evidence_text = "\n".join(parts)[:30000]
            images = []
        elif args.cond == "all_goals_vl":
            # 全部 goal 文本 + 每条轨迹首末截图
            traj_list = [trajs[tid] for tid in traj_ids if tid in trajs]
            parts = []
            images = []
            for t in traj_list[:20]:  # 最多20条
                parts.append(f"Goal: {t.get('goal', '')} | Outcome: {t.get('outcome', '')}")
                # 取首末截图
                states = t.get("states", [])
                if states:
                    for s in [states[0], states[-1]]:
                        if s.get("screenshot"):
                            p = os.path.join(SCREENSHOT_DIR, s["screenshot"])
                            if os.path.exists(p) and len(images) < 10:
                                images.append(p)
            evidence_text = "\n".join(parts)[:20000]
        else:
            # BM25 检索
            available = {tid: trajs[tid] for tid in traj_ids if tid in trajs}
            if not available:
                evidence_text = "No relevant trajectories found."
                images = []
            else:
                ranked = bm25_search(q["question"], available, top_k=3)
                evidence_parts = []
                images = []
                for tid in ranked[:3]:
                    t = trajs[tid]
                    evidence_parts.append(f"=== Trajectory: {t.get('goal', '')[:100]} ===")
                    evidence_parts.append(build_text_evidence(t, max_chars=1500))
                    # vl_rag 条件下取截图
                    if args.cond == "vl_rag":
                        imgs = get_screenshot_paths(t, max_imgs=2)
                        images.extend(imgs)
                evidence_text = "\n\n".join(evidence_parts)

        # 构造 prompt
        prompt = f"{system}\n\nEvidence:\n{evidence_text}\n\nQuestion: {q['question']}\n\nMark your final answer in \\boxed{{}}."

        # 调用读取端
        if args.reader == "local":
            answer_text = call_local_vllm(prompt, images)
        else:
            answer_text = call_api_vl("qwen3.5-omni-plus", prompt, images)

        pred = extract_boxed(answer_text)
        score = eval_answer(pred, q["answer"], q.get("eval_function", ""))

        results.append({
            "qid": qid, "cond": args.cond, "domain": domain,
            "question_type": q["question_type"],
            "pred": pred, "gold": q["answer"], "score": score,
            "evidence_chars": len(evidence_text),
            "n_images": len(images),
        })

        if (qi + 1) % 5 == 0:
            avg = sum(r["score"] for r in results) / len(results)
            print(f"[{qi+1}/{len(questions)}] avg={avg:.3f} ({time.time()-t0:.0f}s)", flush=True)

    # 汇总
    avg = sum(r["score"] for r in results) / len(results)
    by_type = {}
    for r in results:
        t = r["question_type"]
        by_type.setdefault(t, []).append(r["score"])

    print(f"\n=== {args.cond} (n={len(results)}) ===")
    print(f"Overall: {avg:.3f}")
    for t, scores in sorted(by_type.items()):
        print(f"  {t:25s} {sum(scores)/len(scores):.3f} (n={len(scores)})")
    print(f"Time: {time.time()-t0:.0f}s")

    # 保存
    outpath = os.path.join(args.out, f"{args.cond}_n{args.n}.jsonl")
    with open(outpath, "w") as f:
        for r in results:
            f.write(json.dumps(r) + "\n")
    print(f"Saved: {outpath}")


if __name__ == "__main__":
    main()
