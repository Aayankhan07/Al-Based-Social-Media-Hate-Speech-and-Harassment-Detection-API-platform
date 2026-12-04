# Train XLM-R on Colab or Kaggle (T4 GPU)

Copy each block into its own notebook cell. Runtime: GPU (T4). Expected time for `xlm-roberta-base`, 3 epochs on davidson + hatexplain: about 40–60 minutes.

```python
!git clone https://github.com/Aayankhan07/Al-Based-Social-Media-Hate-Speech-and-Harassment-Detection-API-platform.git repo
%cd repo
!pip install -q -e ml --extra-index-url https://download.pytorch.org/whl/cu121
```

```python
# Data: public sets download directly. For Kaggle/manual sets, upload the CSVs into data/raw/<name>/ first.
!python -m moderation_ml.data.download davidson hatexplain --out data/raw
!python -m moderation_ml.data.split --raw data/raw --out data/processed --manifests ml/data/manifests davidson hatexplain
# Check the manifest hashes match the committed ones before training:
!git diff --stat ml/data/manifests
```

```python
!python -m moderation_ml.train.finetune_xlmr --backbone xlm-roberta-base --data data/processed --out ml/artifacts/text-hf/xlmr --epochs 3 --batch-size 32
```

```python
# Export, quantise, evaluate (writes artifacts/text/metrics.json), then stamp the version.
!python -m moderation_ml.export.to_onnx --hf ml/artifacts/text-hf/xlmr --out artifacts/text --version pending
!python -m moderation_ml.export.quantize artifacts/text
!python -m moderation_ml.eval.evaluate --predictor onnx --artifact artifacts/text --data data/processed
!python -c "from pathlib import Path; from moderation_ml.export.register import make_version; v = make_version('xlm-roberta-base', Path('artifacts/text/metrics.json'), Path('ml/data/manifests')); Path('artifacts/text/version.txt').write_text(v); print(v)"
```

```python
!cd artifacts && zip -r text.zip text
from google.colab import files; files.download('artifacts/text.zip')
```

Record the dev macro-F1 printed per epoch and the per-language test macro-F1 in `docs/phase-reports/phase1.md`.
