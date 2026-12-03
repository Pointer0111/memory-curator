import os

for k in ("HTTP_PROXY", "HTTPS_PROXY", "http_proxy", "https_proxy", "ALL_PROXY",
          "all_proxy"):
    os.environ.pop(k, None)
os.environ["NO_PROXY"] = "*"

import shutil

os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"
import huggingface_hub.constants as hc
hc.ENDPOINT = "https://hf-mirror.com"

from huggingface_hub import hf_hub_download

p = hf_hub_download(repo_id="xiaowu0162/LongMemEval", repo_type="dataset",
                    filename="longmemeval_m",
                    local_dir="memory-curator/data")
print("M_LOCAL_OK", p)
