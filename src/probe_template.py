from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("/root/autodl-tmp/models/Qwen3.5-4B")
msgs = [{"role": "user", "content": "hello world this is a test"}]
r = tok.apply_chat_template(msgs, tokenize=True, enable_thinking=False)
print("type:", type(r))
if isinstance(r, dict):
    print("keys:", list(r.keys()))
    ids = r.get("input_ids")
    print("input_ids type:", type(ids), "len:", len(ids) if hasattr(ids, "__len__") else "?")
    if isinstance(ids, list) and ids and isinstance(ids[0], list):
        print("inner len:", len(ids[0]))
else:
    print("len:", len(r))
