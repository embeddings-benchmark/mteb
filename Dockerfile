# syntax=docker/dockerfile:1.7
#
# Multi-stage Dockerfile for the mteb FastAPI service.
#
# Stages split so that layer caching keeps the stable work (pip
# install, Chromium) cached while the data-dependent work (HF dataset
# warmup, per-benchmark frame split, OG rendering) is re-run on every
# daily refresh via the DATA_REFRESH build arg:
#
#   base        — python:3.12-bookworm + a non-root user + the
#                 dependencies of `mteb-core` (no torch) and its [api]
#                 extra. Only pyproject.toml feeds this layer.
#   app         — extends `base`; the local checkout installed as
#                 `mteb-core` without re-resolving dependencies.
#   og-deps     — extends `base` with Chromium runtime libs +
#                 Playwright. Independent of the source and the data, so
#                 it stays cached across code changes and refreshes.
#   data        — extends `app`; persists the per-benchmark split to
#                 ``~/.cache/mteb/leaderboard/`` so the runtime first
#                 request skips ~30s of cold work. DATA_REFRESH busts
#                 the cache of these layers daily.
#   og-builder  — extends `og-deps`, copies the warmed caches from
#                 `data`, renders one OG hero PNG per benchmark / task
#                 / model into /og-cache, then exits. Nothing
#                 downstream of this stage ships.
#   runtime     — extends `data`, copies the rendered PNG files out of
#                 og-builder (or an empty dir when OG_MODE=skip). Stays small: no Playwright, no Chromium,
#                 no Node. FastAPI serves the cached PNG files at /og.


# OG_MODE=builder renders the OG hero PNGs; OG_MODE=skip ships an empty
# /og-cache (``/og`` then 404s) and, because BuildKit prunes stages nothing
# depends on, also skips the Chromium / Playwright layers.
ARG OG_MODE=builder


# ─── Stage: base ────────────────────────────────────────────────────
FROM python:3.12-bookworm AS base

RUN apt-get update \
 && apt-get install -y --no-install-recommends curl build-essential ca-certificates \
 && rm -rf /var/lib/apt/lists/* \
 && useradd -m -u 1000 user

ENV PATH="/home/user/.local/bin:$PATH" \
    HOME=/home/user \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    HF_HOME=/home/user/.cache/huggingface \
    XDG_CACHE_HOME=/home/user/.cache

USER user
WORKDIR /home/user/app

# Only what is needed to resolve the dependencies is copied here, so the
# (slow) dependency layer is reused until pyproject.toml changes, not on every
# source edit. The service only reads results / metadata, so it installs as
# `mteb-core` (no torch, transformers or sentence-transformers): the script
# rewrites this image's copy of pyproject.toml only.
COPY --chown=user:user pyproject.toml /home/user/app/pyproject.toml
COPY --chown=user:user scripts/build_core_package.py /home/user/app/scripts/build_core_package.py
RUN pip install --user packaging \
 && python scripts/build_core_package.py --edit-pyproject \
 && python -c "import tomllib; p = tomllib.load(open('pyproject.toml', 'rb'))['project']; print('\n'.join(p['dependencies'] + p['optional-dependencies']['api']))" > /tmp/requirements.txt \
 && pip install --user -r /tmp/requirements.txt


# ─── Stage: app ─────────────────────────────────────────────────────
FROM base AS app

COPY --chown=user:user . /home/user/app
RUN python scripts/build_core_package.py --edit-pyproject \
 && pip install --user --no-deps ".[api]"


# ─── Stage: og-deps ─────────────────────────────────────────────────
FROM base AS og-deps

ENV PLAYWRIGHT_BROWSERS_PATH=/home/user/.cache/playwright \
    OG_DIR=/og-cache

USER root
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libnss3 libnspr4 libatk1.0-0 libatk-bridge2.0-0 libcups2 \
        libxkbcommon0 libatspi2.0-0 libxcomposite1 libxdamage1 \
        libxfixes3 libxrandr2 libgbm1 libdrm2 libasound2 \
        fonts-noto-color-emoji fonts-liberation \
 && rm -rf /var/lib/apt/lists/* \
 && mkdir -p /og-cache && chown user:user /og-cache
USER user

RUN pip install --user "playwright>=1.49.0"
RUN python -m playwright install chromium


# ─── Stage: data ────────────────────────────────────────────────────
FROM app AS data

# Set by CI to the date of the run. Changing it invalidates the layer
# cache from here on, so the daily rebuild re-reads mteb/results and
# re-splits the frames even when the code (and therefore every earlier
# layer) is unchanged.
ARG DATA_REFRESH=0

# Pre-bake the per-benchmark leaderboard frames into the image so the
# runtime skips the cold (HF read + 87-way split) on first request, into
# ``$XDG_CACHE_HOME/mteb/leaderboard/`` (~370 MB across parquets + a manifest).
# ``bake_disk_cache`` streams each benchmark's frame to disk as it's built,
# not collecting them all in memory first -- benchmarks overlap enough that
# doing so can need several GB more than this build container has.
# No ``|| true``: if the bake is killed (OOM) the build must fail here rather
# than ship an image that re-splits the frames at boot and misses the health check.
RUN echo "data refresh: ${DATA_REFRESH}" \
 && python -c "from mteb.api.frames import bake_disk_cache; bake_disk_cache()"


# ─── Stage: og-builder ──────────────────────────────────────────────
FROM og-deps AS og-builder

# Merge the warmed HF + leaderboard caches from the data stage next to
# the Playwright browser cache already present in og-deps.
COPY --from=data --chown=user:user /home/user/.cache /home/user/.cache
COPY --chown=user:user . /home/user/app
RUN python scripts/build_core_package.py --edit-pyproject \
 && pip install --user --no-deps ".[api]"

RUN python scripts/tools/generate_og_images.py --out=/og-cache


# ─── Stage: og-skip ─────────────────────────────────────────────────
FROM base AS og-skip

USER root
RUN mkdir -p /og-cache && chown user:user /og-cache
USER user


# ─── Stage: og-source ───────────────────────────────────────────────
FROM og-${OG_MODE} AS og-source


# ─── Stage: runtime ─────────────────────────────────────────────────
FROM data AS runtime

ENV OG_DIR=/data/og

USER root
RUN mkdir -p /data/og && chown -R user:user /data
COPY --from=og-source --chown=user:user /og-cache /data/og
USER user

EXPOSE 7860

CMD ["uvicorn", "mteb.api.app:app", "--host", "0.0.0.0", "--port", "7860"]
