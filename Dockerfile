# Canto - single-container Docker
#
# Build & run (compose is the primary path):
#   docker compose up -d
#   docker build -t canto:dev .
#
# Hardening notes:
#   - Non-root user (app, uid 1000 by default; override the compose `user:`
#     line with HOST_UID/HOST_GID when the host uid differs).
#   - Chromium runs sandboxed by default (set RENDER_NO_SANDBOX=1 on Cloud Run
#     gVisor where Chromium's user-namespace sandbox is unavailable).
#   - TeX Live with openin_any=p / openout_any=p set in the image (the
#     app-level guard in agent/latex_render.py is the backstop - MiKTeX
#     ignores those env vars).
#   - Proxy headers: uvicorn runs with --proxy-headers and defaults to
#     trusting 127.0.0.1; on Google Cloud Run (K_SERVICE set),
#     FORWARDED_ALLOW_IPS auto-defaults to * unless overridden. Behind other
#     reverse proxies (Caddy/Nginx/Cloudflare), set FORWARDED_ALLOW_IPS
#     explicitly so X-Forwarded-For is honored.
#   - Versions are pinned: base tag below (recommended: pin to a digest),
#     apt packages pinned by the Debian 12 base.
#   - Health check: docker-compose.yml.
#   - Startup warning: server/app.py warns when APP_AUTH_* is unset on a
#     non-local bind (APP_BIND_HOST=0.0.0.0).

# Recommended for production: pin to a digest.
FROM node:22-alpine AS frontend-build
WORKDIR /frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.12-slim-bookworm

# --- non-root user + system dependencies (TeX Live + Chromium + pandoc + fonts) ---
RUN useradd --uid 1000 --create-home --shell /bin/bash app

RUN apt-get update && apt-get install -y --no-install-recommends \
        pandoc \
        fonts-dejavu-core \
        fonts-noto-color-emoji \
        lmodern \
        chromium \
        texlive-latex-base \
        texlive-latex-extra \
        texlive-fonts-recommended \
    && rm -rf /var/lib/apt/lists/*

# TeX Live paranoid file access: never read/write outside the compile dir.
ENV openin_any=p openout_any=p
# Default container posture: non-local bind, local LLM providers disabled.
ENV APP_BIND_HOST=0.0.0.0 ALLOW_LOCAL_LLM_PROVIDERS=false

WORKDIR /app

# Python deps first (build cache layer), then the app code.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

COPY . .
COPY --from=frontend-build /frontend/dist /app/frontend/dist
RUN mkdir -p /app/data && chown -R app:app /app/data

USER app
EXPOSE 8000
CMD ["sh", "-c", "if [ -n \"${K_SERVICE:-}\" ] && [ -z \"${FORWARDED_ALLOW_IPS:-}\" ]; then export FORWARDED_ALLOW_IPS='*'; fi; exec python -m uvicorn server.app:app --host 0.0.0.0 --port \"${PORT:-8000}\" --proxy-headers"]
