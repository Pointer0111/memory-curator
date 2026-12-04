import os, requests, time, json
key = base = ""
with open("/root/autodl-tmp/memory-curator-mm/.env") as f:
    for line in f:
        if "TP_KEY" in line: key = line.split("=", 1)[1].strip().strip("'\"")
        elif "TP_BASE" in line: base = line.split("=", 1)[1].strip().strip("'\"")
t0 = time.time()
r = requests.post(f"{base}/embeddings", headers={"Authorization": f"Bearer {key}"},
                  json={"model": "qwen3.7-text-embedding-flash", "input": ["hello world", "test"], "dimensions": 1024}, timeout=60)
print(f"status={r.status_code} time={time.time()-t0:.1f}s")
if r.status_code == 200:
    d = r.json()
    print(f"n={len(d['data'])} dim={len(d['data'][0]['embedding'])}")
else:
    print(r.text[:300])
# 测 32 条
t0 = time.time()
r = requests.post(f"{base}/embeddings", headers={"Authorization": f"Bearer {key}"},
                  json={"model": "qwen3.7-text-embedding-flash", "input": ["text " * 50] * 32, "dimensions": 1024}, timeout=120)
print(f"batch32: status={r.status_code} time={time.time()-t0:.1f}s")
