# Extra boxes for the Roboflow YOLO frames: machine proposes, person reviews

Tool: `finetune/extra_boxes.py` (page `finetune/extra_boxes_page.html`). Why: the board audit
(`finetune/board_audit.py`, 2026-12-23) found a guide or lane board with no box on 30 of 200 train
frames (about 23% of train frames, 14–34%, weighted by video; 26 of 168 videos), and far ordinary
signs are missed too. Test 2 on VLSP train_dev found 1/33 guide boards and 0/6 lane boards.

No Claude call finds or sorts images. Every candidate is accepted, corrected or rejected by a person
on the local page. The models only propose candidates.

## Models and licences

| Part | What | Licence | Checked |
|---|---|---|---|
| Ultralytics 8.4.253 (package) | runs YOLO, YOLOE | AGPL-3.0 (or Ultralytics Enterprise) | package metadata |
| `yoloe-26m-seg.pt` | YOLOE-26 medium, open-vocabulary, text prompts; Ultralytics release asset v8.4.0 | AGPL-3.0, as Ultralytics assets | Ultralytics asset list; licence from Ultralytics' terms |
| YOLOE method | Wang et al., "YOLOE: Real-Time Seeing Anything", ICCV 2025, THU-MIG (github.com/THU-MIG/yoloe) | AGPL-3.0 (secondary sources: Roboflow and Hugging Face model cards) | the repository's LICENSE file not opened |
| `mobileclip2_b.ts` | MobileCLIP2-B text encoder (Apple), used by YOLOE-26 to turn the prompts into embeddings | **Apple Machine Learning Research Model licence (`apple-amlr`): research use only** | Apple's Hugging Face model cards; full licence text not read |
| `clip` (github.com/ultralytics/CLIP) | the tokenizer for that text encoder; installed in the WSL venv because Ultralytics' automatic install failed | MIT (OpenAI CLIP's licence) | not shown in the package metadata |
| `models/yolo/yolo26m_roboflow_sign_best.pt` | our one-class sign detector, for far-sign candidates | AGPL-3.0 (Ultralytics), Roboflow data CC0 | `models/yolo26m_roboflow_sign.yaml` |

The MobileCLIP2 text encoder is research-only. Here it is used in a thesis (research), and it only
encodes the prompts once per run. Nothing it makes ships with the system: the YOLO training data
gets boxes a person drew or accepted. **If the detector is ever used commercially, check this
licence again** (the boxes were proposed with it).

Weights live in the WSL work folder `~/yoloe_work` (downloaded there by Ultralytics), never in the repo.

## Prompts

Board prompts (`BOARD_PROMPTS`): blue / green road guide sign board with place names and arrows, road
direction sign board, street name sign, lane direction sign board, overhead lane sign board with arrows.

Distractor prompts (`DISTRACTOR_PROMPTS`): advertising billboard, shop sign, traffic light, circular
traffic sign, triangular warning sign, vehicle. YOLOE-26 gives each box a single class, so the
distractors compete with the board prompts inside the model. The explicit distractor filter (a stronger
distractor box over a board box removes it) changed nothing in the probe.

## Filtering

- A candidate is kept only if it overlaps every existing box with IoU < 0.3.
- Boards: score at or above the chosen threshold, class-agnostic merge across prompts at IoU 0.5,
  shorter side at least 12 px.
- Signs: `yolo26m_roboflow_sign_best.pt` at conf 0.2 (imgsz 640); a sign candidate that is mostly a
  board candidate (IoU ≥ 0.5) is dropped and the board is kept.
- Groups for review are **tracks** (owner, 2026-12-24): one object followed through a video. A candidate
  joins the track whose last candidate is in an earlier frame at most 12 frame numbers back and near it
  (IoU ≥ 0.1, or centres within 15% of the frame width); one candidate per frame per track, matched
  greedily, so two boards side by side stay two tracks. Order: dev first, then train, by video and frame.

## The review page

- Filters: dev / train / both, boards / signs / both.
- 1 / 2 decide every tile of the track that has no saved decision yet; a saved decision is never
  overwritten by a group decision (a track can join tiles decided earlier in other groups). A tile is
  changed on its own by clicking it (first click: wrong, second: right, third: unset), saved with `by: "tile"`.
- A redrawn box is saved at once (`by: "edit"`) and kept when the track is decided.
- Leaving a track with an unsaved or undecided tile (arrows, buttons or filters) asks first.

## Records

`data/annotations/roboflow_extra_boxes_v1.jsonl`, append-only, the last line per candidate wins:
`{"candidate", "image", "box", "kind": "board"|"sign", "verdict": "yes"|"no", "by": "group"|"tile"|"edit"}`
(records before 2026-12-24 have no `by`; their redrawn boxes show as a box different from the candidate id's). Candidate ids
(`<frame>#<kind>:x0,y0,x1,y1`) are stable for the same model and settings, so decisions on the
probe frames carry over to the full run; a new candidate whose box overlaps a decided one's original box
with IoU ≥ 0.9 (same frame and kind) takes its id.

## Rebuilding the YOLO set (`finetune/rebuild_yolo_extra.py`, written, not run with --build)

Accepted boxes are added to their frames (class 0, as before); a train frame with an undecided board
candidate leaves train with its close-up; undecided sign candidates in train are ignored; `--build`
refuses while dev has undecided candidates. Close-ups are cut again with `prepare_yolo.py`'s rule and
seed. Output `data/external/roboflow59_yolo_v2/` and `kaggle_yolo_signs_v2.zip`; the current set is
never overwritten. Without `--build` it only prints what would change.
