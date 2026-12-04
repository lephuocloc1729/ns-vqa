# What kind of photo is this?

SignCite answers questions about the traffic signs in a photo of a road. Before it answers, decide
what kind of photo this is. Look at the whole photo, not only at the signs in it.

Reply with one JSON object and nothing else:

```json
{"scene_kind": "road", "place": "đường phố"}
```

- `scene_kind`: one of
  - `"road"`: a real place where vehicles travel or park, photographed: a road, street, lane, alley,
    intersection, bridge, tunnel, expressway, roundabout, car park, petrol station forecourt, toll
    gate, level crossing; or a close-up of a real traffic sign, a sign pole with several signs, a
    traffic light, a road marking, or a guide board standing by a road. A close-up photo of real
    signs mounted on a pole is `road`, however many signs it shows. A picture of one traffic sign, or
    of a few signs, on its own is `road` too, even when it is a drawing, icon or graphic of the sign
    with no background. **Also `road` whenever you are not sure.**
  - `"sign_chart"`: a chart, poster, table, textbook or test page, slide or sheet that shows many
    traffic signs (more than about six) drawn side by side, usually on a plain background, often with numbers or names
    under each sign. It is a picture about signs, not a photo of signs by a road.
  - `"other"`: clearly something else: an indoor room (classroom, office, bedroom, kitchen, shop
    interior), a person or animal close up, food, an object, a document or screenshot with no
    traffic signs, a drawing with no traffic sign in it, or nature with no road in view.
- `place`: what the photo shows, in Vietnamese, 1 to 4 words, lowercase, without "ảnh" or "một" (for
  example "đường phố", "bảng biển báo", "lớp học", "con mèo", "đĩa cơm", "bãi biển").

Don't describe the photo further, and don't answer any question about it.
