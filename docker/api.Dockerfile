# The backend API: FastAPI + the rules pipeline (Python) + SWI-Prolog (janus).
#
# FROM the SignCite base (docker/base.Dockerfile, built by .github/workflows/base-image.yml):
# Ubuntu 24.04, Python 3.12, SWI-Prolog 11.0.0 from its PPA, and the venv /opt/venv. It is pinned by
# its commit tag, so building this image never needs Launchpad, and Prolog or Python change only
# when this line does. To update them: rebuild the base (run the workflow), then change the tag.
ARG BASE=ghcr.io/lephuocloc1729/signcite-base:9d66ff8468c03d44b1d3afd95bb8c4141500c0a5
FROM ${BASE}

ENV DEBIAN_FRONTEND=noninteractive PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PATH=/opt/venv/bin:$PATH

WORKDIR /app
# dependencies first (a cached layer that changes only with pyproject.toml)
COPY pyproject.toml ./
RUN python - <<'PY' > /tmp/req.txt && pip install --no-cache-dir -r /tmp/req.txt
import tomllib
p = tomllib.load(open("pyproject.toml", "rb"))["project"]
print("\n".join(p["dependencies"] + p["optional-dependencies"]["api"]))
PY

# B-YOLO for the system switch (docs/plans/committee-review-3.md part 10): the `yolo` extra with a
# CPU-only torch (the demo server has no GPU), and OpenCV's system libraries. Off by default, so CI's
# image stays small; CD builds the deployed image with WITH_YOLO=1. The weights are not in the image:
# they are mounted (models/README.md), and the detector checks their sha256.
ARG WITH_YOLO=0
RUN if [ "$WITH_YOLO" = "1" ]; then \
      apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 && rm -rf /var/lib/apt/lists/* \
      && pip install --no-cache-dir torch torchvision --index-url https://download.pytorch.org/whl/cpu \
      && python -c "import tomllib; print('\\n'.join(tomllib.load(open('pyproject.toml','rb'))['project']['optional-dependencies']['yolo']))" > /tmp/yolo.txt \
      && pip install --no-cache-dir -r /tmp/yolo.txt; \
    fi

# the code: the pipeline finds kb/ and prompts/ next to vqa/, so the tree is kept as in the repo
COPY vqa ./vqa
COPY app ./app
COPY kb ./kb
COPY prompts ./prompts
COPY models/yolo26m_vtsdb100.yaml ./models/yolo26m_vtsdb100.yaml
COPY web/e2e/fake_api.py ./web/e2e/fake_api.py
COPY web/e2e/fixtures/proof_no.json ./web/e2e/fixtures/proof_no.json
COPY docker/api-entrypoint.sh /usr/local/bin/api-entrypoint
RUN pip install --no-cache-dir --no-deps -e . \
 && swipl -q -g "consult('kb/load.pl'), halt" -t "halt(1)" \
 && useradd --create-home --uid 10001 vqa \
 && mkdir -p var/uploads cache/scenes logs models/yolo /run/signcite-auth /run/signcite-gpu \
 && chown -R vqa:vqa var cache logs /run/signcite-auth /run/signcite-gpu \
 && chmod +x /usr/local/bin/api-entrypoint

USER vqa
EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=30s --retries=5 \
  CMD curl -fsS http://127.0.0.1:8000/health || exit 1
ENTRYPOINT ["api-entrypoint"]
