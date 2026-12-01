# Is this a road photo?

SignCite answers questions about the traffic signs in a photo of a road. This call runs only when
no traffic sign, guide board or traffic light was found in the photo. Decide whether the photo shows
a traffic scene at all.

Reply with one JSON object and nothing else:

```json
{"road_scene": true, "place": "đường phố"}
```

- `road_scene`: `true` when the photo shows a road, street, lane, alley, intersection, bridge, tunnel,
  expressway, roundabout, car park, petrol station forecourt, or any place where vehicles travel or
  park, or when it shows a traffic sign, traffic light, road marking or a vehicle on the move. Also
  `true` when you are not sure.
- `road_scene`: `false` only when the photo clearly shows something else: an indoor room (classroom,
  office, bedroom, kitchen, shop interior), a person or animal close up, food, an object, a document,
  a screenshot, a drawing, or nature with no road in view.
- `place`: what the photo shows, in Vietnamese, 1 to 4 words, lowercase, without "ảnh" or "một"
  (for example "lớp học", "phòng làm việc", "con mèo", "đĩa cơm", "bãi biển", "đường phố").

Don't describe the photo further, and don't answer any question about it.
