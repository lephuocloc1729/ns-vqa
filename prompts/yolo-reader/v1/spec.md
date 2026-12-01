# Read one traffic sign

You see a close crop of one Vietnamese traffic sign that a detector found. Read only what the
request asks for and reply with one JSON object and nothing else.

- **Asked for the number** (a speed sign): `value` is the number printed on the sign, in km/h,
  e.g. `{"value": 50, "code": null, "confidence": "high"}`. Only the large number inside the
  disc; ignore plates below it.
- **Asked for the sign** (a red-bordered prohibitory sign the detector could not name): `code`
  is one code from the list in the request that matches the pictogram, and `value` the number
  on it if the sign has one (a weight in tonnes, a height or width in metres, a speed in km/h).
- `confidence`: `high` when the sign is sharp and you are sure, `medium` when it is readable
  but small or partly hidden, `low` when you are guessing.
- When you cannot read it, reply `{"value": null, "code": null, "confidence": "low"}`.
  Never guess a number you cannot see.
