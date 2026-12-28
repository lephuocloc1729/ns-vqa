# Fine-tuning the 9B to find and name signs: the GPU steps

Plan, targets and stop rules: `docs/plans/finetune-perception-9b.md`. The data is in `~/UNIVERSITY/datasets/sign_photos/` (outside the repo, 387 MB): 5,354 training photos, 969 of them for the pilot, 100 held out, and the test photos without labels.

**Before renting:** the owner has checked the 100 crops (at most 5 wrong) and the author allows training for the thesis.

## Set up (RTX 5090, CUDA PyTorch template, 100 GB disk)

1. Upload the pilot first, and time it. If the rest would take over an hour, change the machine:
   ```bash
   cd ~/UNIVERSITY/datasets/sign_photos && python3 -c "import json;print('\n'.join(json.loads(l)['image'] for f in ('pilot.jsonl','heldout.jsonl') for l in open(f)))" > pilot_files.txt && time rsync -a --files-from=pilot_files.txt -e "ssh -i ~/.ssh/vast_gpu_ed25519 -p <port>" . root@<host>:/workspace/signs/
   ```
   ```bash
   cd ~/UNIVERSITY/datasets/sign_photos && rsync -a -e "ssh -i ~/.ssh/vast_gpu_ed25519 -p <port>" prompt.txt pilot.jsonl heldout.jsonl set_t.jsonl set_t root@<host>:/workspace/signs/
   ```
2. Copy `eval/finetune/train_signs.py` and `eval/finetune/train_lora.py` to `/workspace/`, and install as in `finetune-checks.md`, test 5, step 2 (the template's torch needs torchvision too).

## The pilot

All commands run in `/workspace`. **Stop if steps 1 and 2 don't work within 2 hours.**

1. `ft/bin/python train_signs.py check --data signs --rows heldout.jsonl` must say "the picture is used".
2. `ft/bin/python train_signs.py train --data signs --rows pilot.jsonl --out try --epochs 1 --max-steps 2` must fit in memory. If not: `--batch 1 --accumulate 8`.
3. `ft/bin/python train_signs.py answer --data signs --rows heldout.jsonl set_t.jsonl --out before.jsonl`
4. `ft/bin/python train_signs.py train --data signs --rows pilot.jsonl --out pilot --epochs 1`
5. `ft/bin/python train_signs.py answer --data signs --rows heldout.jsonl set_t.jsonl --adapter pilot/adapter_epoch1 --out after.jsonl`
6. Copy `before.jsonl`, `after.jsonl` and `pilot/run.json` to `eval/runs/finetune/signs_9b/`, then on the Mac:
   ```bash
   .venv/bin/python -m eval.finetune.sign_photos pilot eval/runs/finetune/signs_9b/before.jsonl eval/runs/finetune/signs_9b/after.jsonl
   ```

It prints GO ON or STOP by the plan's rule. **Going on needs the owner's OK.**

## The full run (only after GO ON)

1. Upload the other photos, `full.jsonl`, `public_dev.jsonl` and `public_dev/`.
2. `train --rows full.jsonl --out full --epochs 2`.
3. `answer --rows heldout.jsonl` with each epoch's adapter; keep the one with the higher F1 (`sign_photos.f1` over all codes; a tie keeps epoch 1).
4. `answer --rows public_dev.jsonl`, once without an adapter and once with the kept one.
5. Serve the 27B (`finetune-checks.md`), then on the Mac: `sign_photos answer --model qwen3.5-27b-q4_k_m --photos public_dev` and `sign_photos scene --model qwen3.5-27b-q4_k_m`.
6. `sign_photos final` scores the four rows, once.
