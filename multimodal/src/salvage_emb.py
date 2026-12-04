"""抢救截断的 embeddings.json：逐题解析，丢弃最后不完整的那条"""
import json
import re

path = "/root/autodl-tmp/memory-curator-mm/runs/memlens/embeddings.json"
raw = open(path).read()
print(f"file size: {len(raw)} chars, ends with: {raw[-50:]!r}")

# 找每个 question 条目的边界："q_xxxxx": {"q": [...], "turns": [[...], ...]}
# 用括号匹配逐个提取顶层 key
saved = {}
i = raw.find("{") + 1
depth = 0
key_start = None
entries = []
pos = i
while pos < len(raw):
    ch = raw[pos]
    if ch == '"' and depth == 0:
        # 可能是 key
        m = re.match(r'"(q_[0-9a-f]+)":', raw[pos:])
        if m:
            if key_start is not None:
                entries.append(raw[key_start:pos])
            key_start = pos
            pos += len(m.group(0))
            depth = 0
            continue
    elif ch in "{[":
        depth += 1
    elif ch in "}]":
        depth -= 1
        if depth < 0:
            break
    pos += 1
if key_start is not None:
    entries.append(raw[key_start:pos])

for e in entries:
    e = e.rstrip().rstrip(",")
    try:
        obj = json.loads("{" + e + "}")
        saved.update(obj)
    except Exception:
        pass

print(f"salvaged {len(saved)} questions")
json.dump(saved, open(path, "w"))
print("SALVAGE_DONE")
