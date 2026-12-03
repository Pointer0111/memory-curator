import json

import requests

r = requests.post(
    "http://127.0.0.1:8000/v1/chat/completions",
    timeout=60,
    json={
        "model": "reader",
        "messages": [{"role": "user",
                      "content": "Answer in one word: what is the capital of France?"}],
        "temperature": 0.0,
        "max_tokens": 32,
        "chat_template_kwargs": {"enable_thinking": False},
    },
)
r.raise_for_status()
c = r.json()["choices"][0]["message"]["content"].strip()
print("PRED:", c[:80])
print("USAGE:", json.dumps(r.json()["usage"]))
print("VLLM_SMOKE_OK" if "paris" in c.lower() else "VLLM_SMOKE_UNEXPECTED")
