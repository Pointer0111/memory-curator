"""论文 Table 2 逐格展开 + 本地图片完整性核对。

用法: python check_integrity.py <paper.html> <dataset_32k.json> <release_images_dir>
"""
import collections
import json
import os
import re
import sys

from lxml import html as LH

# ---- Table 2 逐格 ----
doc = LH.parse(sys.argv[1])
for fig in doc.getroot().xpath("//figure[contains(@class,'ltx_table')]"):
    cap = " ".join(fig.xpath("./figcaption//text()"))
    if "Dataset statistics" in cap:
        for tr in fig.xpath(".//tr"):
            print("  T2| " + " || ".join(re.sub(r"\s+", " ", td.text_content()).strip() for td in tr.xpath("./td|./th")))
        break

# ---- 图片完整性 ----
data = json.load(open(sys.argv[2], encoding="utf-8"))
img_dir = sys.argv[3]
refs = collections.Counter()
roles = collections.Counter()
missing = collections.Counter()
imgs_per_turn = collections.Counter()
for d in data:
    for s in d["haystack_sessions"]:
        for t in s:
            for im in t["images"]:
                refs[im["file"]] += 1
                imgs_per_turn[len(t["images"])] += 0
                if not os.path.exists(os.path.join(img_dir, im["file"])):
                    missing[im["file"]] += 1
            imgs_per_turn[len(t["images"])] += 1
            if t.get("has_answer"):
                roles[t["role"]] += 1
print("distinct image files referenced (32k):", len(refs))
print("missing files:", sum(missing.values()), list(missing)[:5])
print("empty image_url count:", sum(1 for d in data for s in d["haystack_sessions"] for t in s for im in t["images"] if not im["image_url"]))
print("images-per-turn distribution:", dict(sorted(imgs_per_turn.items())))
print("has_answer turn roles:", dict(roles))
on_disk = sum(len(fs) for _, _, fs in os.walk(img_dir))
print("files on disk under release_images:", on_disk)
# <image> 占位符数与图片数是否一致
mismatch = 0
for d in data:
    for s in d["haystack_sessions"]:
        for t in s:
            if t["content"].count("<image>") != len(t["images"]):
                mismatch += 1
print("turns where <image> count != len(images):", mismatch)
