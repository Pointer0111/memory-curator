"""诊断：单次 API VL 调用测试"""
import json
import os
import sys
import base64
import requests

sys.path.insert(0, "/root/autodl-tmp/memory-curator-mm")

# 加载 API key
key = ""
with open("/root/autodl-tmp/memory-curator-mm/.env", encoding="utf-8") as f:
    for line in f:
        if line.startswith("export TP_KEY="):
            key = line.split("=", 1)[1].strip().strip("'\"").strip()
        elif line.startswith("export TP_BASE="):
            base = line.split("=", 1)[1].strip().strip("'\"").strip()

print(f"key length: {len(key)}")
print(f"base: {base}")

# 加载一个问题 + 对应轨迹
DATA = "/root/autodl-tmp/memory-curator-mm/data/longmemeval-v2"
questions = [json.loads(l) for l in open(f"{DATA}/questions.jsonl")]
trajs = {t["id"]: t for t in (json.loads(l) for l in open(f"{DATA}/trajectories.jsonl"))}
haystack = json.load(open(f"{DATA}/haystacks/lme_v2_small.json"))

q = questions[0]
print(f"\nQuestion: {q['question'][:80]}")
print(f"Gold: {q['answer']}")

# 找一条轨迹
traj_ids = haystack.get(q["id"], [])
t = trajs[traj_ids[0]]
print(f"Trajectory goal: {t.get('goal', '')[:80]}")

# 构造简单证据
evidence = t.get("goal", "") + "\n"
for s in t.get("states", [])[:3]:
    if s.get("thought"):
        evidence += f"Thought: {s['thought'][:200]}\n"
    if s.get("accessibility_tree"):
        evidence += f"Page: {s['accessibility_tree'][:500]}\n"

# 找截图
img_path = None
for s in t.get("states", []):
    if s.get("screenshot"):
        p = os.path.join(DATA, s["screenshot"])
        if os.path.exists(p):
            img_path = p
            break

print(f"\nEvidence chars: {len(evidence)}")
print(f"Screenshot: {img_path}")

# API 调用
headers = {"Authorization": f"Bearer {key}"}
content = []
if img_path:
    with open(img_path, "rb") as f:
        b64 = base64.b64encode(f.read()).decode()
    content.append({"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64}"}})
    print(f"Image size sent: {len(b64)} chars (base64)")

prompt = (f"You are an experienced colleague. Answer the question.\n\n"
          f"Evidence:\n{evidence}\n\nQuestion: {q['question']}\n\n"
          f"Mark your answer in \\boxed{{}}.")
content.append({"type": "text", "text": prompt})

body = {
    "model": "qwen3-vl-plus",
    "messages": [{"role": "user", "content": content}],
    "max_tokens": 512,
    "temperature": 0,
}

print(f"\nCalling qwen3-vl-plus...")
try:
    r = requests.post(f"{base}/chat/completions", headers=headers, json=body, timeout=120)
    print(f"Status: {r.status_code}")
    if r.status_code == 200:
        resp = r.json()
        print(f"Response: {resp['choices'][0]['message']['content'][:500]}")
        print(f"Usage: {resp.get('usage', {})}")
    else:
        print(f"Error: {r.text[:500]}")
except Exception as e:
    print(f"EXCEPTION: {e}")

print("\nDIAG_DONE")
