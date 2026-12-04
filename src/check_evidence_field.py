"""查 LME-V2 数据里有没有证据轨迹标注"""
import json

DATA = "/root/autodl-tmp/memory-curator-mm/data/longmemeval-v2"

# questions 全字段
q = json.loads(open(f"{DATA}/questions.jsonl").readline())
print("=== question 字段 ===")
for k, v in q.items():
    print(f"  {k}: {str(v)[:80]}")

# trajectories 全字段 + state 全字段
t = json.loads(open(f"{DATA}/trajectories.jsonl").readline())
print("\n=== trajectory 顶层字段 ===")
for k, v in t.items():
    if k != "states":
        print(f"  {k}: {str(v)[:80]}")
print(f"  states: {len(t['states'])} 条")
print("\n=== state 字段 ===")
for k, v in t["states"][0].items():
    print(f"  {k}: {str(v)[:100]}")

# 统计：问题里有多少提到 evidence/trajectory
print("\n=== 搜索证据标注 ===")
raw = open(f"{DATA}/questions.jsonl").read()
for kw in ["evidence", "trajectory_id", "supporting", "source", "reference"]:
    print(f"  '{kw}' in questions: {kw in raw}")
raw_t = open(f"{DATA}/trajectories.jsonl").read(5000000)
for kw in ["evidence", "answer", "question_id", "supports"]:
    print(f"  '{kw}' in trajectories(first 5MB): {kw in raw_t}")

# 看 README / harness 里有没有提到 gold trajectory
print("\n=== harness 里的证据线索 ===")
import subprocess
r = subprocess.run(["grep", "-rl", "evidence_traj\\|gold_traj\\|supporting_traj",
                    "/root/autodl-tmp/memory-curator-mm/lme_v2_harness/"],
                   capture_output=True, text=True)
print(r.stdout or "  (no match)")
