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
6. Serve the untuned 9B: `sign_photos scene --model qwen3.5-9b-q4_k_m`.
7. `sign_photos final` scores the five rows, once.

## The sign names joined to the 27B (`docs/plans/finetune-perception-joined.md`)

One rental: RTX 5090 (24 GB or more), CUDA PyTorch template, 100 GB disk. `<port>` and `<host>` come from the SSH command. **Nothing on this list needs a second session.**

**Before renting (done 2026-12-29):** `e2e_private_ft.py check-joined` finds every stored input; the train_dev photos are exported; the code is committed.

1. **Copy and check the machine** (the check takes under 2 minutes; change the machine if it says FAILED):
   ```bash
   cd ~/UNIVERSITY/datasets/sign_photos && COPYFILE_DISABLE=1 tar cf - --no-xattrs prompt.txt train_dev.jsonl train_dev | ssh -i ~/.ssh/vast_gpu_ed25519 -p <port> root@<host> 'mkdir -p /workspace/signs && tar xf - -C /workspace/signs --no-same-owner'
   ```
   ```bash
   scp -i ~/.ssh/vast_gpu_ed25519 -P <port> -r eval/finetune/joined_gpu.sh eval/finetune/train_signs.py eval/finetune/train_lora.py eval/runs/finetune/signs_9b/full/adapter_epoch2 root@<host>:/workspace/
   ```
   On the machine: `cd /workspace && mv adapter_epoch2 adapter && bash joined_gpu.sh check`
2. **Set up** (about 15 minutes): `setsid nohup bash joined_gpu.sh setup > /dev/null 2>&1 &`, then wait for `setup OK` in `session.log`.
3. **The 9B reads train_dev:** `bash joined_gpu.sh read train_dev`. Copy `names_train_dev.jsonl` to `eval/runs/finetune/signs_9b/`.
4. **Serve the 27B:** `bash joined_gpu.sh serve`, with a tunnel to port 18080 that reopens by itself. On the Mac, with `VQA_LOCAL_BASE_URL=http://127.0.0.1:18080/v1`, `VQA_LOCAL_PARSER_BASE_URL` the same and `VQA_LOCAL_MODEL=qwen3.5-27b-q4_k_m`:
   ```bash
   .venv/bin/python eval/compare_perception.py run --system qwen_signs --names eval/runs/finetune/signs_9b/names_train_dev.jsonl
   ```
   It must end with 0 errors. A fault in the code is fixed here, before the freeze. Its score decides nothing.
5. **Freeze both rows** and commit the two records:
   ```bash
   .venv/bin/python eval/e2e_private_ft.py freeze --row signs && .venv/bin/python eval/e2e_private_ft.py freeze --row both
   ```
6. **The private photos,** only now: `.venv/bin/python eval/e2e_private_ft.py photos`. Copy `private.jsonl` and `private/` to `signs/` as in step 1. Stop the 27B, `bash joined_gpu.sh read private`, serve the 27B again. Copy `names_private.jsonl` to `eval/runs/finetune/signs_9b/` and compare hashes. The assistant doesn't open it.
7. **Each row once:**
   ```bash
   .venv/bin/python eval/e2e_private_ft.py run --row signs --confirm-frozen --names eval/runs/finetune/signs_9b/names_private.jsonl
   ```
   ```bash
   .venv/bin/python eval/e2e_private_ft.py run --row both --confirm-frozen --names eval/runs/finetune/signs_9b/names_private.jsonl
   ```
8. **Checklist before destroying the machine:** both sentinels say `finished`; both aggregates exist with 146 questions; both names files and the logs are on the Mac with matching hashes. Then the private photos are removed from the export folder, and the owner approves destroying the machine.

Grading needs no GPU.
