# models/

Local model weights for System B (YOLO + self-hosted) and for the fine-tuned perception the committee
asked for on 2026-12-20 (no API calls). **Weights are never committed**: only the manifests are. Each
manifest pins its files' sha256, and the code refuses any other file.

## qwen35_4b_signcode_lora (`qwen35_4b_signcode_lora.yaml`)

Stage 1 of the fine-tuned perception (direction B): a LoRA adapter (r 16) on Qwen3.5-4B
(`unsloth/Qwen3.5-4B`, revision `3764fa35…`) that names the sign code of one cropped sign, out of 55
codes. Trained on Kaggle (1 T4, about 3.1 h) with `finetune/kaggle_perception_crops.ipynb` on 2108
Roboflow crops (CC0); checkpoint-528, chosen by dev score. **Dev, on 504 Roboflow crops, not VLSP:**
exact code 53.2% → 97.0%, code family 57.3% → 98.2%. Results: `docs/finetune/stage1_signcode/`.

The adapter (7 files, 175 MB) is backed up on the owner's Google Drive. Copy the folder to
`models/qwen35_4b_signcode_lora/` and check every file against the manifest:

```bash
cd models/qwen35_4b_signcode_lora && sha256sum *    # each must match `files:` in the manifest
```

Load the base model from its id and revision (not the Kaggle path in `adapter_config.json`), then the
adapter, and resize each crop as the notebook's `load_image` does.

## qwen35_4b_signcode_v2_lora (`qwen35_4b_signcode_v2_lora.yaml`)

Stage 1, round 2: the same LoRA setup on Qwen3.5-4B (revision `3764fa35…`), naming one of 82 codes (55 + 27 new) or OTHER.
Trained on Kaggle (1 T4, 834 steps, 1.5 epochs) with `finetune/kaggle_qwen2_signcode.ipynb` on 4438 crops (Roboflow, synthetic
crops from law_db figures, VLSP train crops); checkpoint-834, chosen by the rule fixed before training. **Dev:** R55 96.2% (round 1:
97.0% on the same 504 Roboflow crops), synthetic 97.0%, OTHER 97.5%. Results: `docs/finetune/stage1b_signcode_v2/`.

The folder (13 files: `best_adapter/` with the Trainer's optimizer and state, 486 MB) is backed up on the owner's Google Drive.
Check it with `python finetune/qwen2_results.py check`, or `sha256sum *` against `files:` in the manifest. Only
`adapter_model.safetensors` (sha256 `8a8b214d…`) is needed to run the model.

## yolo26m_vtsdb100 (`yolo26m_vtsdb100.yaml`)

The sign detector of `vqa/perception/yolo.py`: YOLO26m from the earlier project
(`~/UNIVERSITY/Capstone/NeuroSymbolic`), trained on VTSDB100 + TT100K (92 classes). Copy it in place:

```bash
mkdir -p models/yolo
cp ~/UNIVERSITY/Capstone/NeuroSymbolic/artifacts/yolo26m_original_dataset_bs48/best.pt models/yolo/yolo26m_vtsdb100_best.pt
shasum -a 256 models/yolo/yolo26m_vtsdb100_best.pt   # must match the manifest
```

Or set `VQA_YOLO_WEIGHTS` to a copy of the same file. Install the extra: `pip install -e '.[yolo]'`.

Sources: VTSDB100 is from P.-N. Tran et al., "Towards Real-Time Vietnamese Traffic Sign
Recognition on Embedded Systems", ICTC 2024 (doi:10.1109/ICTC62082.2024.10827558), and was obtained
from its authors; TT100K is from Z. Zhu et al., CVPR 2016.

Licences: Ultralytics YOLO26 is AGPL-3.0; TT100K is CC BY-NC; VTSDB100 has no published licence (it
was shared by its authors on request). The dataset is no longer on disk, so its images can no longer
be checked for overlap with VLSP images.
