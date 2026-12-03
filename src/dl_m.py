import shutil

from huggingface_hub import hf_hub_download

p = hf_hub_download(repo_id="xiaowu0162/LongMemEval", repo_type="dataset",
                    filename="longmemeval_m")
shutil.copy(p, "/root/autodl-tmp/memory-curator/data/longmemeval_m.json")
print("M_OK")
