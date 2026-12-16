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
BRANCH = "text-retrain-v3"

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
    login = f"x-access-token:{GITHUB_TOKEN}@" if GITHUB_TOKEN else ""  # the repository is public
    run(f"git clone -q -b {BRANCH} https://{login}github.com/{GITHUB_REPO}.git {REPO_DIR}")
else:
    run(f"git -C {REPO_DIR} pull -q")
os.chdir(REPO_DIR)
run("git log --oneline -1")
# tokenizers 1.0 removed a call the API's detector uses.
run("pip install -q -e ml 'tokenizers<1'")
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
from moderation_ml.schema import read_jsonl, write_jsonl

snapshot_download(DATA_REPO, repo_type="dataset", local_dir="data", allow_patterns=["processed-v3/*.jsonl", "heldout/*"])
files = sorted(Path("data/processed-v3").glob("*.jsonl"))
assert files, "data/processed-v3 is missing in the dataset repo; upload it from the laptop first"
for f in files:
    recs = read_jsonl(f)
    expected = Path(f"ml/data/manifests-v3/{f.stem}.sha256").read_text().split()[0]
    got = write_manifest(Path(tempfile.mkdtemp()) / "m", recs)
    assert got == expected, f"{f.stem}: the data differs from the committed manifest"
    print(f"{f.stem:<16} {len(recs):>7} records  ok")""",
    ),
    (
        "md",
        """## 3. Fine-tune both base models

Same data, same settings, one after the other, so the comparison is fair. Each is backed up to a private repo as soon as it is trained: if the session stops, run the notebook again and it continues from there. `--augment adversarial` disguises 30% of the training texts (leetspeak, look-alike letters, spaces, …). Progress prints every 200 steps.""",
    ),
    (
        "code",
        """from huggingface_hub import HfApi

# name: (base model, licence). XLM-R: MIT. The Twitter model states no licence on its page.
MODELS = {
    "xlmr": "xlm-roberta-base",
    "twitter": "cardiffnlp/twitter-xlm-roberta-base",
}
RUN_NAME = "v3"  # a new name trains afresh; earlier backups stay untouched
TRAIN_AGAIN = False  # set True to retrain even if a backup exists

api = HfApi()


def train(backbone: str, data: str, out: str, epochs: int) -> None:
    run(
        f"python -m moderation_ml.train.finetune_xlmr --backbone {backbone}"
        f" --data {data} --out {out} --epochs {epochs} --batch-size 32 --max-len 128"
        " --augment adversarial"
    )


# A short practice run of both models through every later step: a problem shows up now, not
# after hours of training.
os.makedirs("practice/data", exist_ok=True)
for f in files:
    recs = read_jsonl(f)
    few = [r for split, n in (("train", 12), ("dev", 4), ("test", 4)) for r in [x for x in recs if x.split == split][:n]]
    write_jsonl(Path("practice/data") / f.name, few)
run("python -m moderation_ml.train.langid_train --data practice/data --out practice/langid")
for name, backbone in MODELS.items():
    train(backbone, "practice/data", f"practice/{name}", 1)
    run(f"python -m moderation_ml.export.to_onnx --hf practice/{name} --out practice/{name}-text --version practice")
    run(f"python -m moderation_ml.export.quantize practice/{name}-text")
    run(f"python -m moderation_ml.eval.evaluate --predictor onnx --artifact practice/{name}-text --data practice/data --adversarial-n 20")
    run(f"python -m moderation_ml.eval.hatecheck --model practice/{name}-text --data data/heldout/hatecheck.parquet")
    run(f"python -m moderation_ml.eval.challenge --model practice/{name}-text --langid practice/langid")
run("rm -rf practice")
print("PRACTICE RUN PASSED - the numbers above mean nothing, the real training starts now")

for name, backbone in MODELS.items():
    ckpt_repo = f"{HF_USER}/moderation-text-checkpoint-{RUN_NAME}-{name}"
    backup = api.repo_exists(ckpt_repo) and "heads.pt" in api.list_repo_files(ckpt_repo)
    if backup and not TRAIN_AGAIN:
        snapshot_download(ckpt_repo, local_dir=f"{OUT}/{name}")
        print("reusing the trained model backed up in", ckpt_repo)
        continue
    train(backbone, "data/processed-v3", f"{OUT}/{name}", 3)
    # Back up right away: a later failure or a lost session must not cost another training run.
    api.create_repo(ckpt_repo, private=True, exist_ok=True)
    api.upload_folder(folder_path=f"{OUT}/{name}", repo_id=ckpt_repo, commit_message="trained checkpoint")
    print("trained model backed up to", ckpt_repo)""",
    ),
    (
        "md",
        """## 4. Export, then test both and the live model on the same texts

The test split, HateCheck and the hard examples were never used for training.""",
    ),
    (
        "code",
        """import json
import shutil

from moderation_ml.export.register import make_version

run("python -m moderation_ml.train.langid_train --data data/processed-v3 --out artifacts/langid")
snapshot_download(ARTIFACT_REPO, local_dir="live", allow_patterns=["text/**", "langid/**"])


def test_model(name: str, text: str, langid: str, suites: str) -> dict:
    run(f"python -m moderation_ml.eval.evaluate --predictor onnx --artifact {text} --data data/processed-v3 {suites}")
    run(f"python -m moderation_ml.eval.hatecheck --model {text} --data data/heldout/hatecheck.parquet --out {OUT}/{name}-hatecheck.json")
    run(f"python -m moderation_ml.eval.challenge --model {text} --langid {langid} --out {OUT}/{name}-challenge.json")
    shutil.copy(f"{text}/metrics.json", f"{OUT}/{name}-metrics.json")
    return {k: json.loads(Path(f"{OUT}/{name}-{k}.json").read_text()) for k in ("hatecheck", "challenge", "metrics")}


results = {"live": test_model("live", "live/text", "live/langid", "--suites ''")}
versions = {}
for name, backbone in MODELS.items():
    text = f"artifacts/{name}/text"
    run(f"python -m moderation_ml.export.to_onnx --hf {OUT}/{name} --out {text} --version pending")
    run(f"python -m moderation_ml.export.quantize {text}")
    results[name] = test_model(name, text, "artifacts/langid", "")
    metrics_path = Path(text) / "metrics.json"
    version = make_version(backbone, metrics_path, Path("ml/data/manifests-v3"))
    (Path(text) / "version.txt").write_text(version)
    metrics_path.write_text(json.dumps(json.loads(metrics_path.read_text()) | {"version": version}, indent=2))
    versions[name] = version
    # Saved now, so a failure in the second model cannot lose the first.
    # candidates/ only: the API reads text/, so the live app does not change.
    api.upload_folder(folder_path=text, path_in_repo=f"candidates/{version}/text", repo_id=ARTIFACT_REPO,
                      commit_message=f"candidate {version}")
    print("candidate saved:", version, "- the live app is unchanged")
api.upload_folder(folder_path="artifacts/langid", path_in_repo="candidates/langid-v3", repo_id=ARTIFACT_REPO,
                  commit_message="candidate language identifier")""",
    ),
    ("md", "## 5. Comparison: copy everything this cell prints"),
    (
        "code",
        """names = list(results)
print(" " * 44 + "".join(f"{n:>10}" for n in names))


def row(what: str, values: list[float | None]) -> None:
    print(f"{what:<44}" + "".join(f"{v:>10.3f}" if v is not None else f"{'-':>10}" for v in values))


for k in ("harmful_caught", "harmless_passed"):
    row(f"HateCheck {k}", [results[n]["hatecheck"][k] for n in names])
for k in results["live"]["hatecheck"]["by_type"]:
    row(f"  {k}", [results[n]["hatecheck"]["by_type"][k]["right"] for n in names])
for a, b in (("harmful_caught", "harmful"), ("safe_passed", "safe")):
    row(f"hard examples {a}", [results[n]["challenge"][a] / results[n]["challenge"][b] for n in names])
for k in results["live"]["challenge"]["by_group"]:
    groups = [results[n]["challenge"]["by_group"][k] for n in names]
    row(f"  {k}", [g["correct"] / g["n"] for g in groups])
for part in ("per_language", "per_dataset"):
    for k in results["live"]["metrics"][part]:
        row(f"{part} {k} macro-F1", [results[n]["metrics"][part][k]["macro_f1"] for n in names])
for name in MODELS:
    m = results[name]["metrics"]
    r, t = m["robustness"], m["bias"]["templates"]
    print(f"{name} {versions[name]}: adversarial mean drop {r['mean_drop_points']}, worst {r['max_drop_points']};"
          f" identity false positives {t['fpr_overall']}, worst {t['max_group']} {t['max_group_fpr']};"
          f" quantization regressed: {m.get('quantization_regressed')}")
for f in Path(OUT).glob("*.json"):
    api.upload_file(path_or_fileobj=str(f), path_in_repo=f"candidates/comparison-v3/{f.name}", repo_id=ARTIFACT_REPO)
print("comparison saved to candidates/comparison-v3")""",
    ),
]

LAPTOP_UPLOAD = """## One-time: upload the prepared data from the laptop

Run from the repository root after `python -m moderation_ml.data.split ...` and `python -m moderation_ml.data.compose` have produced
`data/processed-v3/*.jsonl`
(the data stays private; never commit it):

```python
from huggingface_hub import HfApi

api = HfApi()  # uses your `hf auth login` token
api.create_repo("Aynkhn/moderation-data", repo_type="dataset", private=True, exist_ok=True)
api.upload_folder(folder_path="data", repo_id="Aynkhn/moderation-data", repo_type="dataset",
                  allow_patterns=["processed-v3/*.jsonl", "heldout/hatecheck.parquet"])
```

Re-run it whenever the data changes; the notebook checks every file against `ml/data/manifests-v3/`.
"""


KAGGLE_INTRO = """# Train the text detector on Kaggle (free GPU, 30 h/week)

Same steps as the Colab notebook: fine-tunes two base models on all prepared data (English, Roman Urdu, Urdu script), tests them and the live model on the same held-out texts, and saves both as candidates in the private Hugging Face model repo. It does not change the live app.

**Before you start (once):**

1. Right panel → **Session options** → Accelerator: **GPU T4 x2** (or GPU P100).
2. Right panel → **Internet: On**. Kaggle requires a verified phone number for this.
3. Top menu **Add-ons → Secrets** → add, and tick it for this notebook:
   - `HF_TOKEN`: a Hugging Face token with **write** access.
4. The prepared data must already be in the private dataset repo `HF_USER/moderation-data`.

Output is written to `/kaggle/working`. Run it with **Save Version → Save & Run All (Commit)** so it keeps running after you close the tab (up to 12 hours); the files then appear under the version's **Output**. Two models are trained and three are tested, so expect several hours."""

KAGGLE_SETUP = """import os

from kaggle_secrets import UserSecretsClient

HF_USER = "Aynkhn"                       # your Hugging Face username
DATA_REPO = f"{HF_USER}/moderation-data"  # private dataset repo with data/processed/*.jsonl
ARTIFACT_REPO = f"{HF_USER}/moderation-artifacts"  # private model repo the API reads
GITHUB_REPO = "Aayankhan07/Al-Based-Social-Media-Hate-Speech-and-Harassment-Detection-API-platform"
BRANCH = "text-retrain-v3"

secrets = UserSecretsClient()
os.environ["HF_TOKEN"] = secrets.get_secret("HF_TOKEN")
try:
    GITHUB_TOKEN = secrets.get_secret("GITHUB_TOKEN")
except Exception:
    GITHUB_TOKEN = ""  # not needed: the repository is public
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
