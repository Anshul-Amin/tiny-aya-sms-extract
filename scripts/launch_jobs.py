"""Start several project notebooks as Hugging Face Jobs (billed to the hackathon org) from a Kaggle CPU notebook.

Usage in a Kaggle notebook with the HF_TOKEN secret attached (one line):
    exec(__import__("urllib.request").request.urlopen("https://raw.githubusercontent.com/Anshul-Amin/tiny-aya-sms-extract/main/scripts/launch_jobs.py").read())
"""
import subprocess, sys
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-U", "huggingface_hub"], check=True)
from kaggle_secrets import UserSecretsClient
from huggingface_hub import run_job

TOKEN = UserSecretsClient().get_secret("HF_TOKEN")
REPO = "https://raw.githubusercontent.com/Anshul-Amin/tiny-aya-sms-extract/main/notebooks"
RESULTS_REPO = "Meowniece/tiny-aya-sms-extract-v3-data"
JOBS = [  # (notebook, flavor, timeout)
    ("stage2_train_safe", "a100-large", "6h"),
    ("stage2_safety_v3", "a100-large", "4h"),
    ("stage2_router_v3", "l4x1", "2h"),
]


def script(nb):
    return f"""
set -e
(apt-get update -qq && DEBIAN_FRONTEND=noninteractive apt-get install -y -qq git) > /dev/null 2>&1 || echo "apt-get failed"
pip install -q nbconvert ipykernel huggingface_hub
pip install -q -U "jinja2>=3.1.6" requests matplotlib pandas
python - <<'PY'
import urllib.request; urllib.request.urlretrieve("{REPO}/{nb}.ipynb", "nb.ipynb")
PY
set +e
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 --ExecutePreprocessor.kernel_name=python3 nb.ipynb --output out.ipynb
STATUS=$?
python - <<'PY'
import os
from huggingface_hub import HfApi
for f in ["out.ipynb", "nb.ipynb"]:
    if os.path.exists(f):
        HfApi().upload_file(path_or_fileobj=f, path_in_repo="runs/{nb}.ipynb", repo_id="{RESULTS_REPO}",
                            repo_type="dataset", commit_message="HF Jobs run: {nb}")
        break
PY
exit $STATUS
"""


for nb, flavor, timeout in JOBS:
    try:
        job = run_job(image="pytorch/pytorch:2.6.0-cuda12.4-cudnn9-devel", command=["bash", "-c", script(nb)],
                      flavor=flavor, timeout=timeout, namespace="tinyaya-sms-extract",
                      secrets={"HF_TOKEN": TOKEN}, token=TOKEN)
        print(nb, "-> job id:", job.id, job.url)
    except Exception as e:
        print(nb, "-> FAILED to start:", e)
