import requests

r = requests.get("http://127.0.0.1:8000/v1/models", timeout=10)
for m in r.json()["data"]:
    print("MODEL:", m["id"], "| root:", m.get("root", "")[:60])
print("OK")
