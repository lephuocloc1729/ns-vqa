"""eval/scope_survey.py: the road check v2 on photos, the summary, and the cache on a re-run."""

from __future__ import annotations

import json

from PIL import Image

from eval import scope_survey as ss
from test_pipeline import RoutedSDK


def test_the_survey_counts_kinds_and_a_rerun_makes_no_call(tmp_path, monkeypatch):
    monkeypatch.setenv("VQA_LOG_DIR", str(tmp_path / "logs"))
    photos = []
    for k, colour in enumerate([(10, 10, 10), (200, 200, 200), (90, 120, 200)]):
        p = tmp_path / f"p{k}.jpg"
        Image.new("RGB", (64, 48), colour).save(p)
        photos.append(("train_dev", f"img{k}", p))
    replies = [{"scene_kind": "road", "place": "đường phố"}, {"scene_kind": "sign_chart", "place": "bảng biển báo"},
               {"scene_kind": "other", "place": "lớp học"}]
    sdk = RoutedSDK(perception=list(replies))
    out = ss.run(1.0, sdk=sdk, photos=photos, out_dir=tmp_path / "out", cache_dir=tmp_path / "cache", threads=1)
    s = json.loads(out.read_text().splitlines()[0])["summary"]
    assert s["kinds"] == {"road": 1, "sign_chart": 1, "other": 1} and s["failed"] == 0
    assert [x[1] for x in s["not_road"]] == ["img1", "img2"]
    assert sdk.created[0][1]["system"][0]["text"].startswith("# What kind of photo is this?")
    sdk2 = RoutedSDK()
    s2 = json.loads(ss.run(1.0, sdk=sdk2, photos=photos, out_dir=tmp_path / "out", cache_dir=tmp_path / "cache",
                           threads=1).read_text().splitlines()[0])["summary"]
    assert sdk2.created == [] and s2["kinds"] == s["kinds"]
