# What kind of photo is this?

SignCite answers questions about the traffic signs in a photo of a road. Before it answers, decide
what kind of photo this is. Look at the whole photo, not only at the signs in it.

Reply with one JSON object and nothing else:

```json
{"scene_kind": "road", "place": "đường phố"}
```

- `scene_kind`: one of
  - `"road"`: a road where vehicles travel, photographed: a road, street, lane, alley, intersection,
    bridge, tunnel, expressway, roundabout, rural or dirt road, toll gate, level crossing; or a close-up of a real traffic sign, a sign pole with several signs, a
    traffic light, a road marking, or a guide board standing by a road. A close-up photo of real
    signs mounted on a pole is `road`, however many signs it shows. A picture of one traffic sign, or
    of a few signs, on its own is `road` too, even when it is a drawing, icon or graphic of the sign
    with no background. A sign's own symbol can show houses, a city skyline, vehicles, people or
    animals (for example the residential-area sign, a white skyline on blue): a picture of such a
    sign is still a sign, so `road`. A road photo that also shows a car park, a petrol station or a shop beside
    the road is `road`: what matters is that the road is the subject. **Also `road` whenever you are
    not sure.**
  - `"sign_chart"`: a chart, poster, table, textbook or test page, slide or sheet that shows many
    traffic signs (more than about six) drawn side by side, usually on a plain background, often with numbers or names
    under each sign. It is a picture about signs, not a photo of signs by a road.
  - `"other"`: clearly something else: a drawing, diagram or cartoon of a road layout (roads, lanes
    or an intersection seen from above or in perspective, usually with vehicles on them), such as a
    driving-test picture ("sa hình"), even when signs are drawn in it; a map or map screenshot; a car park or parking garage, a petrol station, a car
    showroom, a vehicle photographed off the road (on grass, in a garage, indoors), an indoor room (classroom, office, bedroom, kitchen, shop
    interior), a person or animal close up, food, an object, a document or screenshot with no
    traffic signs, a drawing with no traffic sign in it, or nature with no road in view.
- `place`: what the photo shows, in Vietnamese, 1 to 4 words, lowercase, without "ảnh" or "một" (for
  example "đường phố", "bảng biển báo", "bãi đỗ xe", "trạm xăng", "lớp học", "con mèo", "bãi biển").

Don't describe the photo further, and don't answer any question about it.
