# Train XLM-R on Colab or Kaggle (T4 GPU)

Open `ml/notebooks/train_colab.ipynb` in Colab (File → Upload notebook, or from GitHub),
or copy the cells below. The notebook is generated from the same cells.

## One-time: upload the prepared data from the laptop

Run from the repository root after `python -m moderation_ml.data.split ...` has produced `data/processed/*.jsonl`
(the data stays private; never commit it):

```python
from huggingface_hub import HfApi

api = HfApi()  # uses your `hf auth login` token
api.create_repo("Aynkhn/moderation-data", repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(
    folder_path="data/processed",
    repo_id="Aynkhn/moderation-data",
    repo_type="dataset",
    allow_patterns=["*.jsonl"],
)
```

Re-run it whenever the data changes; the notebook checks every file against `ml/data/manifests/`.

```python
import os
from google.colab import drive, userdata

HF_USER = "Aynkhn"  # your Hugging Face username
DATA_REPO = f"{HF_USER}/moderation-data"  # private dataset repo with data/processed/*.jsonl
ARTIFACT_REPO = f"{HF_USER}/moderation-artifacts"  # private model repo the API reads
GITHUB_REPO = "Aayankhan07/Al-Based-Social-Media-Hate-Speech-and-Harassment-Detection-API-platform"

os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
GITHUB_TOKEN = userdata.get("GITHUB_TOKEN")
drive.mount("/content/drive")
OUT = "/content/drive/MyDrive/moderation"
REPO_DIR = "/content/repo"
os.makedirs(OUT, exist_ok=True)


def run(cmd: str) -> None:
    # Run a shell command, stream its output, and stop "Run all" if it fails.
    import subprocess

    shown = cmd.replace(GITHUB_TOKEN, "***") if GITHUB_TOKEN else cmd
    print("$", shown, flush=True)
    p = subprocess.Popen(
        cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    for line in p.stdout:
        print(line, end="", flush=True)
    if p.wait():
        raise RuntimeError(f"command failed with exit code {p.returncode}; see the output above")


import shutil

if shutil.which("nvidia-smi") is None:
    raise RuntimeError(
        "No GPU in this runtime. Colab: Runtime > Change runtime type > T4 GPU. "
        "Kaggle: Session options > Accelerator > GPU T4 x2. Then run again. "
        "If the GPU option is greyed out, the free GPU quota is used up for now."
    )
run("nvidia-smi --query-gpu=name,memory.total --format=csv")
```

## 1. Code

```python
if not os.path.isdir(REPO_DIR):
    run(
        f"git clone -q https://x-access-token:{GITHUB_TOKEN}@github.com/{GITHUB_REPO}.git {REPO_DIR}"
    )
else:
    run(f"git -C {REPO_DIR} pull -q")
os.chdir(REPO_DIR)
run("git log --oneline -1")
run("pip install -q -e ml")

# An editable install is only picked up by new Python processes; make it importable here too.
import importlib
import sys

sys.path.insert(0, f"{REPO_DIR}/ml")
importlib.invalidate_caches()
import moderation_ml  # noqa: E402,F401  (fails here, not later, if the install broke)
```

## 2. Data (checked against the committed manifests)

```python
import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

from moderation_ml.data.split import write_manifest
from moderation_ml.schema import read_jsonl

snapshot_download(
    DATA_REPO, repo_type="dataset", local_dir="data/processed", allow_patterns=["*.jsonl"]
)
for f in sorted(Path("data/processed").glob("*.jsonl")):
    recs = read_jsonl(f)
    expected = Path(f"ml/data/manifests/{f.stem}.sha256").read_text().split()[0]
    got = write_manifest(Path(tempfile.mkdtemp()) / "m", recs)
    print(
        f"{f.stem:<14} {len(recs):>7} records  {'ok' if got == expected else 'MANIFEST MISMATCH'}"
    )
```

## 3. Fine-tune XLM-R

`--max-len 128` keeps a T4 epoch short (social media comments are short). Progress (loss, speed, minutes left) prints every 200 steps; an epoch takes roughly 15–30 minutes with fp16. **Let it run**: stopping it before an epoch ends saves nothing. Dev macro-F1 is printed after each epoch and the best epoch is kept in `OUT`. The trained model is then backed up to the private repo `HF_USER/moderation-xlmr-checkpoint`; later runs reuse that backup and skip training unless `TRAIN_AGAIN = True`.

```python
from huggingface_hub import HfApi, snapshot_download

CKPT_REPO = f"{HF_USER}/moderation-xlmr-checkpoint"  # private backup of the trained model
TRAIN_AGAIN = False  # set True to retrain even if a backup exists

api = HfApi()
backup = api.repo_exists(CKPT_REPO) and "heads.pt" in api.list_repo_files(CKPT_REPO)
if backup and not TRAIN_AGAIN:
    snapshot_download(CKPT_REPO, local_dir=f"{OUT}/xlmr")
    print(
        "reusing the trained model backed up in", CKPT_REPO, "(set TRAIN_AGAIN = True to retrain)"
    )
else:
    run(
        f"python -m moderation_ml.train.finetune_xlmr --backbone xlm-roberta-base"
        f" --data data/processed --out {OUT}/xlmr --epochs 2 --batch-size 32 --max-len 128"
    )
    # Back up right away: a later failure or a lost session must not cost another training run.
    api.create_repo(CKPT_REPO, private=True, exist_ok=True)
    api.upload_folder(
        folder_path=f"{OUT}/xlmr", repo_id=CKPT_REPO, commit_message="trained checkpoint"
    )
    print("trained model backed up to", CKPT_REPO)
```

## 4. Export to int8 ONNX and evaluate on the held-out test split

```python
run(
    f"python -m moderation_ml.export.to_onnx --hf {OUT}/xlmr --out artifacts/text --version pending"
)
run("python -m moderation_ml.export.quantize artifacts/text")
run(
    "python -m moderation_ml.eval.evaluate --predictor onnx --artifact artifacts/text --data data/processed"
)
```

```python
import json

from moderation_ml.export.register import make_version

metrics_path = Path("artifacts/text/metrics.json")
version = make_version("xlm-roberta-base", metrics_path, Path("ml/data/manifests"))
Path("artifacts/text/version.txt").write_text(version)
m = json.loads(metrics_path.read_text())
m["version"] = version
metrics_path.write_text(json.dumps(m, indent=2))

TARGETS = {"en": 0.75, "ur": 0.70, "ur-Latn": 0.65}
print("version", version)
for lang, block in m["per_language"].items():
    t = TARGETS.get(lang)
    print(
        f"{lang:<8} macro-F1 {block['macro_f1']:.3f}  n={block['n']:<6} target {t}  {'MET' if t and block['macro_f1'] >= t else ''}"
    )
for ds, block in m["per_dataset"].items():
    print(f"  {ds:<14} macro-F1 {block['macro_f1']:.3f}")
print(
    "int8 vs fp32:",
    round(m["overall"]["macro_f1"], 4),
    "vs",
    round(m.get("fp32_macro_f1", float("nan")), 4),
    "(regressed: serve TEXT_MODEL_FILE=model.fp32.onnx)" if m.get("quantization_regressed") else "",
)
```

## 5. Language identifier (char n-grams, CPU, a few minutes)

```python
run("python -m moderation_ml.train.langid_train --data data/processed --out artifacts/langid")
```

## 6. Upload artifacts to the private model repo and keep a copy in `OUT`

```python
import shutil

from huggingface_hub import HfApi

api = HfApi()
api.create_repo(ARTIFACT_REPO, private=True, exist_ok=True)
api.upload_folder(
    folder_path="artifacts",
    repo_id=ARTIFACT_REPO,
    allow_patterns=["text/**", "langid/**"],
    commit_message=f"text model {version}",
)
shutil.copytree("artifacts", f"{OUT}/artifacts-{version}", dirs_exist_ok=True)
print("uploaded", version, "to", ARTIFACT_REPO, "and copied to", OUT)
```

## 7. Report back

Paste the printed per-language macro-F1 lines and the version into `docs/phase-reports/phase1.md` (or send them to whoever maintains it). The API picks the model up from `ARTIFACT_REPO` on its next start (`TEXT_DETECTOR=onnx`, `HF_MODEL_REPO`, see `docs/deploy.md`).
