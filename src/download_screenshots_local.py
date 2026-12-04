"""本地下载 LME-V2 截图 tar 包，绕过 Clash 代理"""
import os
import time

import requests

for k in ["http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY",
          "all_proxy", "ALL_PROXY"]:
    os.environ.pop(k, None)

session = requests.Session()
session.trust_env = False

BASE = "https://hf-mirror.com/datasets/xiaowu0162/longmemeval-v2/resolve/main"
OUT_DIR = "memory-curator-mm/data/longmemeval-v2/trajectory_screenshots"
os.makedirs(OUT_DIR, exist_ok=True)

FILES = [
    "trajectory_screenshots/enterprise_screenshots_base.tar.gz",
    "trajectory_screenshots/web_screenshots.tar.gz",
]

for fname in FILES:
    url = f"{BASE}/{fname}"
    out = os.path.join(OUT_DIR, os.path.basename(fname))
    if os.path.exists(out) and os.path.getsize(out) > 1e9:
        print(f"skip (exists): {out}")
        continue
    print(f"downloading {os.path.basename(fname)}...")
    t0 = time.time()
    r = session.get(url, stream=True, timeout=600)
    r.raise_for_status()
    total = int(r.headers.get("content-length", 0))
    print(f"  size: {total/1e9:.2f} GB")
    with open(out, "wb") as f:
        downloaded = 0
        for chunk in r.iter_content(chunk_size=4 * 1024 * 1024):
            f.write(chunk)
            downloaded += len(chunk)
            if downloaded % (500 * 1024 * 1024) < 4 * 1024 * 1024:
                speed = downloaded / (time.time() - t0) / 1e6
                print(f"  {downloaded/1e9:.2f} / {total/1e9:.2f} GB ({speed:.1f} MB/s)")
    elapsed = time.time() - t0
    print(f"  done in {elapsed:.0f}s ({os.path.getsize(out)/1e9:.2f} GB)")

print("ALL_SCREENSHOTS_DOWNLOADED")
