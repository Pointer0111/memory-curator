"""gold-only vs oracleW 配对 bootstrap CI（500 题同题同信息源）。"""
import json
import random

go = {r["qid"]: r["judge"] for r in
      (json.loads(l) for l in open("memory-curator/runs/teacher_goldonly_eval_judged.jsonl", encoding="utf-8"))
      if r["judge"] >= 0}
ow = {r["qid"]: r["judge"] for r in
      (json.loads(l) for l in open("memory-curator/runs/oracle_wrapped_eval_judged.jsonl", encoding="utf-8"))
      if r["judge"] >= 0}
qids = [q for q in go if q in ow]
diffs = [go[q] - ow[q] for q in qids]
n = len(diffs)
mean = sum(diffs) / n
wins = sum(1 for d in diffs if d > 0)
losses = sum(1 for d in diffs if d < 0)
rng = random.Random(7)
boots = []
for _ in range(10000):
    s = [diffs[rng.randrange(n)] for _ in range(n)]
    boots.append(sum(s) / n)
boots.sort()
print(f"n={n} diff={mean:+.3f} wins={wins} losses={losses} ties={n-wins-losses}")
print(f"95% CI: [{boots[249]:+.3f}, {boots[9749]:+.3f}]  "
      f"{'SIGNIFICANT' if boots[249] > 0 else 'ns'}")
