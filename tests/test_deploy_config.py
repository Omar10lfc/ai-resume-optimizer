"""Regression tests for Docker, Compose, and Cloud Run deployment config."""

import json
from pathlib import Path
import re

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent


def _active_lines(path: Path) -> list[str]:
    return [
        line.strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]


def _glob_to_regex(pattern: str) -> str:
    out: list[str] = []
    i = 0
    n = len(pattern)
    while i < n:
        if pattern.startswith("**/", i):
            out.append("(?:.*/)?")
            i += 3
        elif pattern.startswith("**", i):
            out.append(".*")
            i += 2
        elif pattern[i] == "*":
            out.append("[^/]*")
            i += 1
        elif pattern[i] == "?":
            out.append("[^/]")
            i += 1
        else:
            out.append(re.escape(pattern[i]))
            i += 1
    return "".join(out)


def _is_ignored(rel_path: str, patterns: list[str]) -> bool:
    """Evaluate a gitignore/dockerignore/gcloudignore pattern list."""
    target = rel_path.lstrip("/")
    ignored = False
    for raw in patterns:
        negated = raw.startswith("!")
        pat = raw[1:] if negated else raw
        dir_only = pat.endswith("/")
        if dir_only:
            pat = pat[:-1]
        anchored = pat.startswith("/") or "/" in pat
        pat = pat.lstrip("/")
        body = _glob_to_regex(pat)
        if anchored:
            regex = rf"^{body}(?:/.*)?$"
        else:
            regex = rf"(?:^|/){body}(?:/.*)?$"
        if re.search(regex, target):
            ignored = not negated
    return ignored


def test_dockerfile_hardening_and_runtime_packages():
    raw = (REPO_ROOT / "Dockerfile").read_text(encoding="utf-8")
    code = "\n".join(_active_lines(REPO_ROOT / "Dockerfile"))

    for pkg in (
        "fonts-dejavu-core",
        "fonts-noto-color-emoji",
        "lmodern",
        "chromium",
        "texlive-latex-base",
        "texlive-latex-extra",
        "texlive-fonts-recommended",
    ):
        assert pkg in code, f"Missing apt package {pkg!r} in Dockerfile"

    assert "pandoc" not in code
    assert "texlive-fonts-extra" not in code
    assert "ENV openin_any=p openout_any=p" in code
    assert "ENV APP_BIND_HOST=0.0.0.0 ALLOW_LOCAL_LLM_PROVIDERS=false" in code
    assert "USER app" in code
    cmd_lines = [line for line in _active_lines(REPO_ROOT / "Dockerfile") if line.startswith("CMD ")]
    assert len(cmd_lines) == 1
    cmd = json.loads(cmd_lines[0][4:])
    assert cmd[:2] == ["sh", "-c"]
    shell_cmd = cmd[2]
    assert 'if [ -n "${K_SERVICE:-}" ] && [ -z "${FORWARDED_ALLOW_IPS:-}" ]; then export FORWARDED_ALLOW_IPS=\'*\'; fi;' in shell_cmd
    assert 'exec python -m uvicorn server.app:app --host 0.0.0.0 --port "${PORT:-8000}" --proxy-headers' in shell_cmd
    assert "--forwarded-allow-ips='*'" not in code
    assert '--forwarded-allow-ips="*"' not in code
    assert "Job Application Optimizer" not in raw
    assert "K_SERVICE" in raw and "FORWARDED_ALLOW_IPS" in raw


def test_dockerignore_excludes_secrets_and_dev_bloat():
    lines = _active_lines(REPO_ROOT / ".dockerignore")
    required = {
        ".env",
        ".env.local",
        ".env.*",
        "!.env.example",
        "venv/",
        ".venv/",
        "**/__pycache__/",
        "**/*.pyc",
        ".mypy_cache/",
        ".pytest_cache/",
        ".ruff_cache/",
        ".hypothesis/",
        ".coverage",
        "data/",
        "backups/",
        "flagged/",
        "draft/",
        "session-*.md",
        "site/",
        "reports/",
        "graphify-out/",
        ".playwright-mcp/",
        ".agents/",
        ".claude/",
        ".github/",
        ".qodo/",
        ".unslop-anything/",
        ".vscode/",
        "docs/",
        "**/tests/",
        "scripts/",
        "traces/",
        "new-traces/",
        "*traces*/",
        "*-traces/",
        "langsmith_export/",
        "tests_out/",
        "scratch/",
        "/dist/",
        "node_modules/",
        "frontend/node_modules/",
        "frontend/dist/",
        "extension/",
        "**/*.sqlite3",
        "**/*.sqlite3-*",
        "**/*.db",
        "CANTO_*.md",
        "IMPLEMENTATION_PLAN.md",
        "DOSSIER_COMPARISON.md",
        "ARCHITECTURE_IMPACT_CANDIDATE1.md",
        "NEXT_STEPS.md",
        "baseline*.json",
        "llm_baseline*.json",
        "make_diagram.py",
        "agent_diagram.png",
        "skills-lock.json",
        "requirements-dev.txt",
        "pytest.ini",
    }
    missing = sorted(required - set(lines))
    assert not missing, f".dockerignore missing entries: {missing}"
    assert "extension/dist/" not in lines

    for ignored_sample in (
        ".env",
        ".env.prod",
        "server/__pycache__/app.pyc",
        "agent/sub/foo.sqlite3",
        "data/nested/cache.db",
        "frontend/tests/app.test.mjs",
        "traces/run.json",
        "langsmith_export/dump.jsonl",
        "extension/dist/content.js",
        "dist/bundle.zip",
    ):
        assert _is_ignored(ignored_sample, lines), f"Expected ignored: {ignored_sample}"

    for keep in (
        ".env.example",
        "frontend/src/main.tsx",
        "frontend/package.json",
        "frontend/package-lock.json",
        "frontend/public/favicon.svg",
        "frontend/tsconfig.json",
        "frontend/vite.config.ts",
        "frontend/index.html",
        "requirements.txt",
        "server/app.py",
        "agent/graphs.py",
        "LICENSE",
        "NOTICE",
    ):
        assert not _is_ignored(keep, lines), f".dockerignore must not exclude {keep!r}"


def test_gcloudignore_protects_secrets_and_keeps_prebuilt_frontend():
    path = REPO_ROOT / ".gcloudignore"
    assert path.exists(), ".gcloudignore does not exist"
    lines = _active_lines(path)

    required = {
        ".git/",
        ".env",
        ".env.local",
        ".env.*",
        "venv/",
        ".venv/",
        "**/__pycache__/",
        "**/*.pyc",
        ".mypy_cache/",
        ".pytest_cache/",
        ".ruff_cache/",
        ".hypothesis/",
        ".coverage",
        "data/",
        "backups/",
        "flagged/",
        "traces/",
        "new-traces/",
        "*traces*/",
        "*-traces/",
        "langsmith_export/",
        "tests_out/",
        "scratch/",
        "draft/",
        "session-*.md",
        "site/",
        "reports/",
        "graphify-out/",
        ".playwright-mcp/",
        ".agents/",
        ".claude/",
        ".github/",
        ".qodo/",
        ".unslop-anything/",
        ".vscode/",
        "docs/superpowers/",
        "tests/",
        "scripts/",
        "/dist/",
        "node_modules/",
        "frontend/node_modules/",
        "frontend/src/",
        "frontend/tests/",
        "extension/",
        "**/*.sqlite3",
        "**/*.sqlite3-*",
        "**/*.db",
        "CANTO_*.md",
        "IMPLEMENTATION_PLAN.md",
        "DOSSIER_COMPARISON.md",
        "ARCHITECTURE_IMPACT_CANDIDATE1.md",
        "NEXT_STEPS.md",
        "baseline*.json",
        "llm_baseline*.json",
        "make_diagram.py",
        "agent_diagram.png",
        "skills-lock.json",
        "requirements-dev.txt",
        "pytest.ini",
        "Dockerfile",
        "docker-compose.yml",
        ".dockerignore",
    }
    missing = sorted(required - set(lines))
    assert not missing, f".gcloudignore missing entries: {missing}"

    assert "dist/" not in lines
    assert "frontend/" not in lines
    assert "frontend/dist/" not in lines

    for ignored_sample in (
        ".env",
        "traces/run.json",
        "new-traces/run.json",
        "my-traces/run.json",
        "langsmith_export/export.jsonl",
        "server/__pycache__/app.pyc",
        "nested/state.sqlite3",
        "nested/state.sqlite3-wal",
        "nested/cache.db",
        "dist/out.zip",
    ):
        assert _is_ignored(ignored_sample, lines), f"Expected ignored: {ignored_sample}"

    for keep in (
        "frontend/dist/index.html",
        "frontend/dist/assets/index.js",
        "agent/graphs.py",
        "server/app.py",
        "requirements.txt",
    ):
        assert not _is_ignored(keep, lines), f".gcloudignore must not exclude {keep!r}"


def test_docker_compose_canto_naming_and_hardening():
    raw = (REPO_ROOT / "docker-compose.yml").read_text(encoding="utf-8")
    code = "\n".join(_active_lines(REPO_ROOT / "docker-compose.yml"))

    assert "Job Application Optimizer" not in raw
    for pattern in (
        r"(?m)^services:$",
        r"(?m)^app:$",
        r"(?m)^image:\s*canto:dev$",
        r"(?m)^container_name:\s*canto$",
        r'(?m)^-\s*"127\.0\.0\.1:8000:8000"$',
        r"(?m)^shm_size:\s*2g$",
        r'(?m)^user:\s*"\$\{HOST_UID:-1000\}:\$\{HOST_GID:-1000\}"$',
        r"(?m)^-\s*APP_BIND_HOST=0\.0\.0\.0$",
        r"(?m)^-\s*ALLOW_SHARED_LOCAL_PROFILE_DB=1$",
        r"http://localhost:8000/api/v1/health",
    ):
        assert re.search(pattern, code), f"docker-compose.yml missing {pattern}"

    assert not re.search(
        r"(?i)ALLOW_LOCAL_LLM_PROVIDERS\s*[:=]\s*['\"]?true\b", code
    ), "ALLOW_LOCAL_LLM_PROVIDERS must not be hardcoded to true"
    dockerfile_code = "\n".join(_active_lines(REPO_ROOT / "Dockerfile"))
    assert "ALLOW_SHARED_LOCAL_PROFILE_DB" not in dockerfile_code


def test_docker_smoke_test_doc_updated_without_fake_results():
    doc = (REPO_ROOT / "docs" / "DOCKER_SMOKE_TEST.md").read_text(encoding="utf-8")

    assert "job-application-optimizer" not in doc
    assert "canto:dev" in doc
    assert "Status: **NOT run**" in doc


def test_docker_publish_workflow_smoke_and_hardening():
    wf_path = REPO_ROOT / ".github" / "workflows" / "docker-publish.yml"
    assert wf_path.exists(), ".github/workflows/docker-publish.yml does not exist"
    data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))

    triggers = data.get("on", data.get(True))
    assert "workflow_dispatch" in triggers
    assert triggers["push"]["branches"] == ["main"]
    assert "Dockerfile" in triggers["push"]["paths"]
    assert "frontend/**" in triggers["push"]["paths"]

    assert data["permissions"] == {"contents": "read"}
    job = data["jobs"]["build-smoke-publish"]
    assert job["permissions"]["packages"] == "write"

    steps = job["steps"]
    meta_step = next(
        s for s in steps if s.get("uses", "").startswith("docker/metadata-action@")
    )
    assert meta_step["with"]["images"] == "ghcr.io/${{ github.repository }}"
    tags_cfg = meta_step["with"]["tags"]
    assert "type=raw,value=latest,enable={{is_default_branch}}" in tags_cfg
    assert "type=sha,prefix=sha-" in tags_cfg

    build_idx = next(
        i for i, s in enumerate(steps) if s.get("uses", "").startswith("docker/build-push-action@")
    )
    build_with = steps[build_idx]["with"]
    assert build_with["platforms"] == "linux/amd64"
    assert build_with["load"] is True
    assert build_with["push"] is False

    login_idx = next(
        i for i, s in enumerate(steps) if s.get("uses", "").startswith("docker/login-action@")
    )
    smoke_idx = next(
        i for i, s in enumerate(steps) if "canto-smoke" in s.get("run", "")
    )
    push_idx = next(
        i for i, s in enumerate(steps) if "docker push" in s.get("run", "")
    )
    assert build_idx < smoke_idx < login_idx < push_idx

    for step in steps:
        assert "${{" not in step.get("run", ""), (
            f"Do not interpolate GitHub expressions in run script for step {step.get('name')!r}"
        )

    smoke_run = steps[smoke_idx]["run"]
    for token in (
        "id -u",
        "openin_any",
        "pdflatex",
        "chromium",
        "PROFILE_DB_PATH=off",
        "CHECKPOINTER_DB_PATH=off",
        "ALLOW_LOCAL_LLM_PROVIDERS=false",
        "API_KEY_REQUIRED",
        "ollama",
    ):
        assert token in smoke_run, f"Smoke step missing {token!r}"
