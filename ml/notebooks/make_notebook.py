"""Generate the Colab and Kaggle training notebooks (and train_colab.md) from one cell list.

Run from the repo root, then format: `python ml/notebooks/make_notebook.py && ruff format ml`.
"""

from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[2]
NB = ROOT / "ml" / "notebooks"

CELLS: list[tuple[str, str]] = [
    (
        "md",
        """# Train the XLM-R text detector on Colab (free T4 GPU)

Trains `xlm-roberta-base` on all prepared data (English, Roman Urdu, Urdu script), exports int8 ONNX, evaluates per language, trains the language identifier, and uploads the artifacts to a private Hugging Face model repo that the API downloads at start.

**Before you start (once):**

1. Runtime → Change runtime type → **T4 GPU**.
2. In the left sidebar open **Secrets** (key icon) and add, with notebook access on:
   - `HF_TOKEN`: a Hugging Face token with **write** access.
   - `GITHUB_TOKEN`: a GitHub fine-grained token with read access to **Contents** of this repository (it is private).
3. The prepared data must already be in the private dataset repo `HF_USER/moderation-data` (uploaded from the laptop, see `ml/notebooks/train_colab.md`).

Training writes to your Google Drive, so a disconnect does not lose finished epochs. Expect roughly 1–2 hours in total; the free tier may disconnect after a few hours.""",
    ),
    (
        "code",
        """import os
from google.colab import drive, userdata

HF_USER = "Aynkhn"                       # your Hugging Face username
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
    p = subprocess.Popen(cmd, shell=True, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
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
run("nvidia-smi --query-gpu=name,memory.total --format=csv")""",
    ),
    ("md", "## 1. Code"),
    (
        "code",
        """if not os.path.isdir(REPO_DIR):
    # Phase 2 retrain runs from its branch; remove "-b phase2-robustness" once it is merged.
    run(f"git clone -q -b phase2-robustness https://x-access-token:{GITHUB_TOKEN}@github.com/{GITHUB_REPO}.git {REPO_DIR}")
else:
    run(f"git -C {REPO_DIR} pull -q")
os.chdir(REPO_DIR)
run("git log --oneline -1")
run("pip install -q -e ml")
# The ml package imports the API's normaliser (moderation_api.normalize is stdlib only).
run("pip install -q --no-deps -e apps/api")

# An editable install is only picked up by new Python processes; make it importable here too.
import importlib
import sys

sys.path.insert(0, f"{REPO_DIR}/ml")
sys.path.insert(0, f"{REPO_DIR}/apps/api")
importlib.invalidate_caches()
import moderation_api.normalize  # noqa: E402,F401
import moderation_ml  # noqa: E402,F401  (fails here, not later, if the install broke)""",
    ),
    ("md", "## 2. Data (checked against the committed manifests)"),
    (
        "code",
        """import tempfile
from pathlib import Path

from huggingface_hub import snapshot_download

from moderation_ml.data.split import write_manifest
from moderation_ml.schema import read_jsonl

snapshot_download(DATA_REPO, repo_type="dataset", local_dir="data/processed", allow_patterns=["*.jsonl"])
for f in sorted(Path("data/processed").glob("*.jsonl")):
    recs = read_jsonl(f)
    expected = Path(f"ml/data/manifests/{f.stem}.sha256").read_text().split()[0]
    got = write_manifest(Path(tempfile.mkdtemp()) / "m", recs)
    print(f"{f.stem:<14} {len(recs):>7} records  {'ok' if got == expected else 'MANIFEST MISMATCH'}")""",
    ),
    (
        "md",
        """## 3. Fine-tune XLM-R

`--max-len 128` keeps a T4 epoch short (social media comments are short). `--augment adversarial` applies a random robustness attack (leetspeak, zero-width characters, look-alike letters, …) to 30% of training texts each epoch, and every text is normalised exactly as the API normalises it. Progress (loss, speed, minutes left) prints every 200 steps; an epoch takes roughly 15–30 minutes with fp16. **Let it run**: stopping it before an epoch ends saves nothing. Dev macro-F1 is printed after each epoch and the best epoch is kept in `OUT`. The trained model is then backed up to the private repo `HF_USER/moderation-xlmr-checkpoint-RUN_NAME`; later runs with the same `RUN_NAME` reuse that backup and skip training unless `TRAIN_AGAIN = True`.""",
    ),
    (
        "code",
        """from huggingface_hub import HfApi, snapshot_download

RUN_NAME = "phase2-adv"  # a new name trains afresh; the Phase 1 backup stays untouched
CKPT_REPO = f"{HF_USER}/moderation-xlmr-checkpoint-{RUN_NAME}"  # private backup of the trained model
TRAIN_AGAIN = False  # set True to retrain even if a backup exists

api = HfApi()
backup = api.repo_exists(CKPT_REPO) and "heads.pt" in api.list_repo_files(CKPT_REPO)
if backup and not TRAIN_AGAIN:
    snapshot_download(CKPT_REPO, local_dir=f"{OUT}/xlmr")
    print("reusing the trained model backed up in", CKPT_REPO, "(set TRAIN_AGAIN = True to retrain)")
else:
    run(
        f"python -m moderation_ml.train.finetune_xlmr --backbone xlm-roberta-base"
        f" --data data/processed --out {OUT}/xlmr --epochs 3 --batch-size 32 --max-len 128"
        " --augment adversarial"
    )
    # Back up right away: a later failure or a lost session must not cost another training run.
    api.create_repo(CKPT_REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path=f"{OUT}/xlmr", repo_id=CKPT_REPO, commit_message="trained checkpoint")
    print("trained model backed up to", CKPT_REPO)""",
    ),
    ("md", "## 4. Export to int8 ONNX and evaluate on the held-out test split"),
    (
        "code",
        """run(f"python -m moderation_ml.export.to_onnx --hf {OUT}/xlmr --out artifacts/text --version pending")
run("python -m moderation_ml.export.quantize artifacts/text")
run("python -m moderation_ml.eval.evaluate --predictor onnx --artifact artifacts/text --data data/processed")""",
    ),
    (
        "code",
        """import json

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
    print(f"{lang:<8} macro-F1 {block['macro_f1']:.3f}  n={block['n']:<6} target {t}  {'MET' if t and block['macro_f1'] >= t else ''}")
for ds, block in m["per_dataset"].items():
    print(f"  {ds:<14} macro-F1 {block['macro_f1']:.3f}")
print("int8 vs fp32:", round(m["overall"]["macro_f1"], 4), "vs", round(m.get("fp32_macro_f1", float("nan")), 4),
      "(regressed: serve TEXT_MODEL_FILE=model.fp32.onnx)" if m.get("quantization_regressed") else "")

r, t = m["robustness"], m["bias"]["templates"]
print(f"adversarial: mean drop {r['mean_drop_points']} points (target < 10), worst {r['max_drop_attack']} {r['max_drop_points']} (target <= 20)  {'PASS' if r['passed'] else 'FAIL'}")
for name, a in r["attacks"].items():
    if a["n"]:
        print(f"  {name:<18} n={a['n']:<4} acc {a['acc_original']:.3f} -> {a['acc_perturbed']:.3f}  drop {a['drop_points']}")
print(f"identity templates: FPR {t['fpr_overall']} (target <= 0.05), worst group {t['max_group']} {t['max_group_fpr']} (target <= 0.15)  {'PASS' if t['passed'] else 'FAIL'}")
for g, row in t["per_group"].items():
    print(f"  {g:<18} n={row['n']:<4} FPR {row['fpr']}")
for p in m["probes"]["items"]:
    print(f"probe {p['language']:<8} expected {p['expected']:<10} got {p['predicted']:<10} {p['text'][:60]}")""",
    ),
    ("md", "## 5. Language identifier (char n-grams, CPU, a few minutes)"),
    (
        "code",
        'run("python -m moderation_ml.train.langid_train --data data/processed --out artifacts/langid")',
    ),
    ("md", "## 6. Upload artifacts to the private model repo and keep a copy in `OUT`"),
    (
        "code",
        """import shutil

from huggingface_hub import HfApi

# Phase 1 held-out macro-F1 (docs/phase-reports/phase1.md). The API serves whatever is uploaded,
# so a model more than 1 point worse in any language is kept back unless FORCE_UPLOAD = True.
PHASE1_MACRO_F1 = {"en": 0.772, "ur": 0.858, "ur-Latn": 0.774}
FORCE_UPLOAD = False
now = {lang: m["per_language"].get(lang, {}).get("macro_f1", 0.0) for lang in PHASE1_MACRO_F1}
regressed = {lang: round(f1, 3) for lang, f1 in now.items() if f1 < PHASE1_MACRO_F1[lang] - 0.01}
shutil.copytree("artifacts", f"{OUT}/artifacts-{version}", dirs_exist_ok=True)
if regressed and not FORCE_UPLOAD:
    print("NOT uploaded: macro-F1 more than 1 point below Phase 1 in", regressed, "- copy kept in", OUT)
else:
    api = HfApi()
    api.create_repo(ARTIFACT_REPO, private=True, exist_ok=True)
    api.upload_folder(folder_path="artifacts", repo_id=ARTIFACT_REPO,
                      allow_patterns=["text/**", "langid/**"], commit_message=f"text model {version}")
    print("uploaded", version, "to", ARTIFACT_REPO, "and copied to", OUT)""",
    ),
    (
        "md",
        """## 7. Report back

Paste the printed per-language macro-F1 lines and the version into `docs/phase-reports/phase2.md` (or send them to whoever maintains it), together with the adversarial, identity-template and probe lines, and whether the artifacts were uploaded. The API picks the model up from `ARTIFACT_REPO` on its next start (`TEXT_DETECTOR=onnx`, `HF_MODEL_REPO`, see `docs/deploy.md`).""",
    ),
]

LAPTOP_UPLOAD = """## One-time: upload the prepared data from the laptop

Run from the repository root after `python -m moderation_ml.data.split ...` has produced `data/processed/*.jsonl`
(the data stays private; never commit it):

```python
from huggingface_hub import HfApi

api = HfApi()  # uses your `hf auth login` token
api.create_repo("Aynkhn/moderation-data", repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path="data/processed", repo_id="Aynkhn/moderation-data",
                  repo_type="dataset", allow_patterns=["*.jsonl"])
```

Re-run it whenever the data changes; the notebook checks every file against `ml/data/manifests/`.
"""


KAGGLE_INTRO = """# Train the XLM-R text detector on Kaggle (free GPU, 30 h/week)

Same steps as the Colab notebook: trains `xlm-roberta-base` on all prepared data (English, Roman Urdu, Urdu script), exports int8 ONNX, evaluates per language, trains the language identifier, and uploads the artifacts to the private Hugging Face model repo the API downloads at start.

**Before you start (once):**

1. Right panel → **Session options** → Accelerator: **GPU T4 x2** (or GPU P100).
2. Right panel → **Internet: On**. Kaggle requires a verified phone number for this.
3. Top menu **Add-ons → Secrets** → add, and tick both for this notebook:
   - `HF_TOKEN`: a Hugging Face token with **write** access.
   - `GITHUB_TOKEN`: a GitHub fine-grained token with read access to **Contents** of this repository (it is private).
4. The prepared data must already be in the private dataset repo `HF_USER/moderation-data`.

Output is written to `/kaggle/working`. Run it with **Save Version → Save & Run All (Commit)** so it keeps running after you close the tab (up to 12 hours); the files then appear under the version's **Output**. Expect roughly 1–2 hours."""

KAGGLE_SETUP = """import os

from kaggle_secrets import UserSecretsClient

HF_USER = "Aynkhn"                       # your Hugging Face username
DATA_REPO = f"{HF_USER}/moderation-data"  # private dataset repo with data/processed/*.jsonl
ARTIFACT_REPO = f"{HF_USER}/moderation-artifacts"  # private model repo the API reads
GITHUB_REPO = "Aayankhan07/Al-Based-Social-Media-Hate-Speech-and-Harassment-Detection-API-platform"

secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
GITHUB_TOKEN = secrets.get_secret("GITHUB_TOKEN")
OUT = "/kaggle/working/moderation"
REPO_DIR = "/kaggle/working/repo"
os.makedirs(OUT, exist_ok=True)
"""


def build() -> None:
    nb = nbformat.v4.new_notebook()
    nb.metadata = {
        "accelerator": "GPU",
        "colab": {"provenance": [], "gpuType": "T4"},
        "kernelspec": {"name": "python3", "display_name": "Python 3"},
    }
    # Fixed cell ids keep regeneration reproducible (nbformat would pick random ones).
    nb.cells = [
        nbformat.v4.new_markdown_cell(src, id=f"cell-{i}")
        if kind == "md"
        else nbformat.v4.new_code_cell(src, id=f"cell-{i}")
        for i, (kind, src) in enumerate(CELLS)
    ]
    nbformat.write(nb, NB / "train_colab.ipynb")

    setup = CELLS[1][1]
    helper = setup[setup.index("\n\ndef run(") :]
    kaggle_cells = [("md", KAGGLE_INTRO), ("code", KAGGLE_SETUP + helper), *CELLS[2:]]
    kb = nbformat.v4.new_notebook()
    kb.metadata = {"kernelspec": {"name": "python3", "display_name": "Python 3"}}
    kb.cells = [
        nbformat.v4.new_markdown_cell(src, id=f"cell-{i}")
        if kind == "md"
        else nbformat.v4.new_code_cell(src, id=f"cell-{i}")
        for i, (kind, src) in enumerate(kaggle_cells)
    ]
    nbformat.write(kb, NB / "train_kaggle.ipynb")

    md = [
        "# Train XLM-R on Colab or Kaggle (T4 GPU)",
        "",
        "Open `ml/notebooks/train_colab.ipynb` in Colab (File → Upload notebook, or from GitHub),",
        "or copy the cells below. The notebook is generated from the same cells.",
        "",
        LAPTOP_UPLOAD,
    ]
    for kind, src in CELLS[1:]:
        md += [src, ""] if kind == "md" else ["```python", src, "```", ""]
    (NB / "train_colab.md").write_text("\n".join(md), encoding="utf-8")


if __name__ == "__main__":
    build()
    print("wrote train_colab.ipynb, train_kaggle.ipynb and train_colab.md in", NB)
