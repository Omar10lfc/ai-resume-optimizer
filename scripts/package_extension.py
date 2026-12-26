"""Validate and package extension/dist into a deterministic Chrome Web Store zip."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sys
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DIST_DIR = ROOT / "extension" / "dist"
DEFAULT_OUT_DIR = ROOT / "dist"
MAIN_JS_MAX_BYTES = 500_000
REQUIRED_FILES = (
    "manifest.json",
    "sidepanel.html",
    "index.html",
    "background.js",
    "content.js",
    "icons/icon16.png",
    "icons/icon48.png",
    "icons/icon128.png",
)
DISALLOWED_SUFFIXES = (".map", ".env", ".pem", ".key", ".sqlite3")
DISALLOWED_NAMES = frozenset({".DS_Store", "Thumbs.db", ".env"})
FIXED_ZIP_TIME = (2026, 1, 1, 0, 0, 0)
VERSION_RE = re.compile(r"^\d+(?:\.\d+){0,3}$")


def _is_disallowed(rel: Path) -> bool:
    if any(part in {"__tests__", "node_modules"} for part in rel.parts):
        return True
    name = rel.name
    return (
        name in DISALLOWED_NAMES
        or name.endswith(DISALLOWED_SUFFIXES)
        or ".test." in name
        or ".spec." in name
    )


def _reject_symlink(path: Path, label: str) -> None:
    if path.is_symlink():
        raise ValueError(f"Refusing symlink in extension dist: {label}")


def package_extension(dist_dir: Path, out_dir: Path) -> tuple[Path, list[str], str]:
    """Validate dist_dir and write a deterministic POSIX-path zip into out_dir."""
    dist_dir = Path(dist_dir)
    out_dir = Path(out_dir)

    if not dist_dir.is_dir():
        raise ValueError(f"Extension dist directory does not exist: {dist_dir}")

    manifest_path = dist_dir / "manifest.json"
    _reject_symlink(manifest_path, "manifest.json")
    if not manifest_path.is_file():
        raise ValueError(f"Missing required file: {manifest_path}")

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid manifest.json: {exc}") from exc

    if manifest.get("manifest_version") != 3:
        raise ValueError("manifest.json must declare manifest_version 3")

    version = manifest.get("version")
    if not isinstance(version, str) or not VERSION_RE.fullmatch(version.strip()):
        raise ValueError(f"Invalid manifest.json version (expected numeric dot format): {version!r}")
    version = version.strip()

    for rel_str in REQUIRED_FILES:
        target = dist_dir / rel_str
        _reject_symlink(target, rel_str)
        if not target.is_file():
            raise ValueError(f"Missing required extension file: {rel_str}")

    assets_dir = dist_dir / "assets"
    if not assets_dir.is_dir():
        raise ValueError(f"Missing required assets directory: {assets_dir}")

    all_files: list[tuple[str, Path]] = []
    for path in dist_dir.rglob("*"):
        rel = path.relative_to(dist_dir)
        _reject_symlink(path, rel.as_posix())
        if not path.is_file():
            continue
        if _is_disallowed(rel):
            raise ValueError(f"Disallowed file in extension dist: {rel.as_posix()}")
        all_files.append((rel.as_posix(), path))

    woff_files = sorted(
        p.name for _, p in all_files if p.is_relative_to(assets_dir) and p.suffix == ".woff2"
    )
    if len(woff_files) != 2:
        raise ValueError(
            f"Expected exactly 2 .woff2 files in assets/, found {len(woff_files)}: {woff_files}"
        )
    for name in woff_files:
        if "-latin-" not in name or "-latin-ext-" in name:
            raise ValueError(f"Unexpected non-Latin font file in assets/: {name}")

    main_js_files = sorted(
        p
        for _, p in all_files
        if p.is_relative_to(assets_dir) and p.name.startswith("index-") and p.suffix == ".js"
    )
    if len(main_js_files) != 1:
        raise ValueError(
            f"Expected exactly 1 main index-*.js in assets/, found {[p.name for p in main_js_files]}"
        )
    main_js_size = main_js_files[0].stat().st_size
    if main_js_size >= MAIN_JS_MAX_BYTES:
        raise ValueError(
            f"Main bundle {main_js_files[0].name} is {main_js_size} bytes (limit: < {MAIN_JS_MAX_BYTES})"
        )

    all_files.sort(key=lambda item: item[0])
    out_dir.mkdir(parents=True, exist_ok=True)
    zip_path = out_dir / f"canto-extension-v{version}.zip"
    if zip_path.resolve().parent != out_dir.resolve():
        raise ValueError(f"Output zip path escapes out_dir: {zip_path}")

    tmp_path = zip_path.with_suffix(zip_path.suffix + ".tmp")
    try:
        with zipfile.ZipFile(tmp_path, mode="w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
            for arcname, file_path in all_files:
                info = zipfile.ZipInfo(filename=arcname, date_time=FIXED_ZIP_TIME)
                info.compress_type = zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                zf.writestr(info, file_path.read_bytes())
        tmp_path.replace(zip_path)
    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()
        raise

    sha256 = hashlib.sha256(zip_path.read_bytes()).hexdigest()
    return zip_path, [arcname for arcname, _ in all_files], sha256


def main() -> int:
    dist_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_DIST_DIR
    out_dir = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_OUT_DIR
    try:
        zip_path, entries, sha256 = package_extension(dist_dir, out_dir)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    size_bytes = zip_path.stat().st_size
    print(f"Packaged: {zip_path}")
    print(f"Entries: {len(entries)}")
    print(f"Bytes: {size_bytes}")
    print(f"SHA-256: {sha256}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
