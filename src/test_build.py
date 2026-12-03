"""不加载模型，只验证扩展条件的消息构造逻辑（过夜链的前置检查）。"""
import json
import sys

sys.path.insert(0, "/root/autodl-tmp/memory-curator")
from gen_predictions import build_messages, count_tokens, MAXTOK
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/root/autodl-tmp/models/Qwen3.5-4B")
data = json.load(open("/root/autodl-tmp/memory-curator/data/longmemeval_s.json"))[:3]

ok = True
for s in data:
    for cond in ("oracle_last2", "oracle_last8", "oracle_noise2", "oracle_noise8", "oracle"):
        msgs, dropped = build_messages(s, cond, tok)
        n = count_tokens(msgs, tok)
        ans_turns = sum(len(sess) for sid, sess in
                        zip(s["haystack_session_ids"], s["haystack_sessions"])
                        if sid in set(s["answer_session_ids"]))
        print(f"{s['question_id'][:8]} {cond:14s} msgs={len(msgs):3d} toks={n:5d} "
              f"dropped={dropped} (gold_turns={ans_turns})")
        if n > MAXTOK:
            print("  !! OVER LIMIT")
            ok = False
        if not msgs or msgs[-1]["role"] != "user":
            print("  !! LAST MSG NOT QUESTION")
            ok = False

# noise 条件的确定性验证：同题两次构造应完全一致
m1, _ = build_messages(data[0], "oracle_noise8", tok)
m2, _ = build_messages(data[0], "oracle_noise8", tok)
assert [t["content"] for t in m1] == [t["content"] for t in m2], "NOISE NOT DETERMINISTIC"
print("determinism OK")
print("BUILD_TEST_DONE" if ok else "BUILD_TEST_FAILED")
