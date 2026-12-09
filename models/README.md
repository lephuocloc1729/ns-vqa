# models/

Local model weights for System B (YOLO + self-hosted). **Weights are never committed**: only the
manifests are. Each manifest pins its file's sha256, and the code refuses any other file.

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
