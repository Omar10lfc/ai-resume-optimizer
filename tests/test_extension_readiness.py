"""Extension readiness guards: least-privilege MV3 permissions + store assets."""
from datetime import datetime
import json
from pathlib import Path
import re
import struct
import zipfile

from agent.prose_guard import scan_prohibited_terms
from scripts.package_extension import package_extension

ROOT = Path(__file__).resolve().parents[1]


def _manifest():
    return json.loads((ROOT / "extension" / "manifest.json").read_text(
        encoding="utf-8"))


def test_no_blanket_host_permission():
    m = _manifest()
    host = m.get("host_permissions", [])
    assert not any("https://*/*" in p or "http://*/*" in p for p in host), \
        "blanket host access must be opt-in, not granted at install"
    optional = m.get("optional_host_permissions", [])
    assert "https://*/*" in optional
    assert "http://*/*" in optional
    assert any("localhost" in p for p in host), \
        "the default local backend must work without a permission prompt"


def test_content_scripts_keep_job_board_matches():
    m = _manifest()
    matches = [p for rule in m["content_scripts"] for p in rule["matches"]]
    for board in ("linkedin.com", "greenhouse.io", "lever.co", "indeed.com",
                  "myworkdayjobs.com", "ashbyhq.com"):
        assert any(board in p for p in matches), board


def test_cloud_backend_permission_requested_at_runtime():
    src = (ROOT / "frontend" / "src" / "api.ts").read_text(encoding="utf-8")
    assert "ensureBackendHostAccess" in src
    assert "chrome.permissions.request" in src
    assert "await ensureBackendHostAccess(updated.backendUrl)" in src


def test_store_assets_present():
    store = ROOT / "extension" / "store"
    for name in ("listing.md", "privacy_policy.md", "promo-tile.png"):
        assert (store / name).is_file(), name


def test_privacy_policy_matches_manifest_permissions():
    manifest_path = ROOT / "extension" / "manifest.json"
    manifest_raw = manifest_path.read_text(encoding="utf-8")
    manifest = json.loads(manifest_raw)
    listing = (ROOT / "extension" / "store" / "listing.md").read_text(
        encoding="utf-8"
    )
    privacy = (ROOT / "extension" / "store" / "privacy_policy.md").read_text(
        encoding="utf-8"
    )

    assert manifest["name"] == "Canto"
    assert manifest["action"]["default_title"] == "Open Canto"
    desc = manifest["description"].strip()
    assert 0 < len(desc) <= 132
    assert set(manifest.get("permissions", [])) == {"sidePanel", "storage"}

    icon_paths = [
        *manifest.get("icons", {}).values(),
        *manifest.get("action", {}).get("default_icon", {}).values(),
    ]
    assert icon_paths, "expected manifest icon declarations"
    for rel_path in icon_paths:
        assert (ROOT / "extension" / rel_path).is_file(), rel_path

    for stale_perm in ("activeTab", "scripting"):
        assert stale_perm not in privacy, stale_perm
        assert stale_perm not in listing, stale_perm

    for expected_perm in (
        "sidePanel",
        "storage",
        "content_scripts",
        "http://localhost/*",
        "http://127.0.0.1/*",
        "https://*/*",
        "http://*/*",
    ):
        assert expected_perm in listing, expected_perm
        assert expected_perm in privacy, expected_perm

    assert "cantoActiveJob" in privacy
    assert "cantoActiveSession" in privacy

    assert "Canto" in listing
    assert "Canto" in privacy
    for old_brand in ("Job Application Optimizer", "Optimize Resume"):
        assert old_brand not in manifest_raw, old_brand
        assert old_brand not in listing, old_brand
        assert old_brand not in privacy, old_brand

    assert scan_prohibited_terms(manifest["description"]) == []
    assert scan_prohibited_terms(listing) == []
    assert scan_prohibited_terms(privacy) == []


def test_extension_sources_and_docs_rebranded():
    content_ts = (ROOT / "extension" / "src" / "content.ts").read_text(
        encoding="utf-8"
    )
    for expected in (
        "Craft in Canto",
        "#1B6B50",
        "#14533E",
        "#E5A952",
        "Hide Canto button",
        "@media (hover: hover) and (pointer: fine)",
        "position: relative",
        "scale(0.97)",
        "Opening Canto...",
        "Captured. Open Canto side panel",
    ):
        assert expected in content_ts, expected
    for forbidden in ("Optimize Resume", "#0e7490", "\u2014", " \u2013 "):
        assert forbidden not in content_ts, forbidden

    background_ts = (ROOT / "extension" / "src" / "background.ts").read_text(
        encoding="utf-8"
    )
    assert "console.log(" not in background_ts
    assert "Job Application Optimizer" not in background_ts

    readme = (ROOT / "extension" / "README.md").read_text(encoding="utf-8")
    assert "Canto" in readme
    for forbidden in ("activeTab", "scripting", "Optimize Resume", "\u2014", " \u2013 "):
        assert forbidden not in readme, forbidden
    assert scan_prohibited_terms(readme) == []

    build_script = (ROOT / "frontend" / "build_extension.mjs").read_text(
        encoding="utf-8"
    )
    assert "Canto" in build_script
    assert "Job Application Optimizer" not in build_script
    assert "'favicon.svg'" in build_script or '"favicon.svg"' in build_script


def test_linkedin_smoke_checklist_rebranded():
    smoke = (ROOT / "extension" / "store" / "LINKEDIN_SMOKE.md").read_text(
        encoding="utf-8"
    )
    for expected in (
        "Canto",
        "Craft in Canto",
        "Clipped from",
        "Resume sheet",
        "Cover letter",
        "Interview guide",
        "Fit & details",
        "Canto settings",
        "Backend offline (check URL or run server)",
    ):
        assert expected in smoke, expected
    for forbidden in (
        "Optimize Resume",
        "Imported Job Posting",
        "\u2014",
        " \u2013 ",
    ):
        assert forbidden not in smoke, forbidden
    assert scan_prohibited_terms(smoke) == []


def test_content_script_uses_single_writer_and_no_dead_get_active_job():
    content_ts = (ROOT / "extension" / "src" / "content.ts").read_text(
        encoding="utf-8"
    )
    assert "GET_ACTIVE_JOB" not in content_ts
    assert "pendingScrapedJob" not in content_ts
    assert "injectTimer" in content_ts
    assert "latestJob" in content_ts


def test_privacy_policy_reflects_erasure_and_click_only_capture():
    privacy = (ROOT / "extension" / "store" / "privacy_policy.md").read_text(
        encoding="utf-8"
    )
    assert "or trigger capture from the side panel" not in privacy
    assert "cantoActiveJob` is not cleared" not in privacy
    assert "\u2014" not in privacy
    assert " \u2013 " not in privacy
    assert scan_prohibited_terms(privacy) == []


def test_store_docs_reflect_multi_provider_byok_and_visible_text_capture():
    privacy = (ROOT / "extension" / "store" / "privacy_policy.md").read_text(
        encoding="utf-8"
    )
    for token in (
        "llmProvider",
        "llmApiKey",
        "llmModel",
        "llmBaseUrl",
        "X-LLM-Provider",
        "X-LLM-Api-Key",
        "X-LLM-Model",
        "X-LLM-Base-Url",
        "X-Groq-Api-Key",
        "hidden",
    ):
        assert token in privacy, token
    assert scan_prohibited_terms(privacy) == []

    listing = (ROOT / "extension" / "store" / "listing.md").read_text(
        encoding="utf-8"
    )
    for token in ("Gemini", "Ollama"):
        assert token in listing, token
    assert scan_prohibited_terms(listing) == []


def test_form_helper_is_draft_only_click_only_and_disclosed():
    manifest = _manifest()
    assert set(manifest.get("permissions", [])) == {"sidePanel", "storage"}
    host = manifest.get("host_permissions", [])
    assert not any("https://*/*" in p or "http://*/*" in p for p in host)

    scanner_ts = (ROOT / "extension" / "src" / "formScanner.ts").read_text(
        encoding="utf-8"
    )
    content_ts = (ROOT / "extension" / "src" / "content.ts").read_text(
        encoding="utf-8"
    )
    background_ts = (ROOT / "extension" / "src" / "background.ts").read_text(
        encoding="utf-8"
    )

    assert "SCAN_FORM_QUESTIONS" in content_ts
    assert "sender?.id !== chrome.runtime.id" in content_ts
    assert "sender?.id &&" not in content_ts
    assert "REQUEST_FORM_SCAN" in background_ts
    assert "SCAN_FORM_QUESTIONS" in background_ts
    assert "sender.id !== chrome.runtime.id" in background_ts
    assert "sender.id &&" not in background_ts
    assert "sender.tab" in background_ts
    assert "lastFocusedWindow: true" in background_ts

    for name, src in (
        ("formScanner.ts", scanner_ts),
        ("content.ts", content_ts),
        ("background.ts", background_ts),
    ):
        for forbidden in (".submit(", ".value =", ".checked =", ".selectedIndex ="):
            assert forbidden not in src, f"{name} must stay draft-only (found {forbidden})"

    privacy = (ROOT / "extension" / "store" / "privacy_policy.md").read_text(
        encoding="utf-8"
    )
    listing = (ROOT / "extension" / "store" / "listing.md").read_text(
        encoding="utf-8"
    )
    for token in ("Scan form questions", "draft", "auto-fill"):
        assert token.lower() in privacy.lower(), f"privacy missing {token}"
    assert "local proof vault" not in privacy.lower()
    privacy_perm_line = next(
        (ln for ln in privacy.splitlines() if ln.startswith("- `content_scripts`")), ""
    )
    assert "form" in privacy_perm_line.lower(), privacy_perm_line
    listing_perm_line = next(
        (ln for ln in listing.splitlines() if ln.startswith("- `content_scripts`")), ""
    )
    assert "form" in listing_perm_line.lower(), listing_perm_line
    assert "Scan form questions" in listing or "application form questions" in listing.lower()
    assert "draft" in listing.lower()
    for doc_name, doc in (("privacy_policy.md", privacy), ("listing.md", listing)):
        assert "\u2014" not in doc, doc_name
        assert " \u2013 " not in doc, doc_name
        assert scan_prohibited_terms(doc) == [], doc_name


def test_privacy_policies_synced_with_support_email_and_v2_features():
    ext_privacy = (ROOT / "extension" / "store" / "privacy_policy.md").read_text(
        encoding="utf-8"
    )
    assert "cantoapp.support@gmail.com" in ext_privacy

    site_privacy = (ROOT / "site" / "src" / "pages" / "privacy.astro").read_text(
        encoding="utf-8"
    )
    for token in (
        "SUPPORT_EMAIL",
        "Scan form questions",
        "Gemini",
        "Ollama",
        "cantoClientId",
        "X-Canto-Client-Id",
        "X-Canto-License-Key",
        "never auto-fills",
        "cantoLocalWorkspaceV1",
        "cantoLicenseCache",
        "JSON",
    ):
        assert token in site_privacy, f"site privacy.astro missing {token}"
    assert "\u2014" not in site_privacy
    assert " \u2013 " not in site_privacy
    assert scan_prohibited_terms(site_privacy) == []

    for token in ("cantoLocalWorkspaceV1", "cantoLicenseCache", "fingerprint", "JSON"):
        assert token in ext_privacy, f"extension privacy_policy.md missing {token}"

    site_data = (ROOT / "site" / "src" / "data" / "site.ts").read_text(encoding="utf-8")
    assert 'export const SUPPORT_EMAIL = "cantoapp.support@gmail.com";' in site_data
    assert "Gemini" in site_data
    assert "\u2014" not in site_data
    assert " \u2013 " not in site_data
    assert scan_prohibited_terms(site_data) == []


def _png_dimensions(path: Path) -> tuple[int, int]:
    data = path.read_bytes()
    assert data[:8] == b"\x89PNG\r\n\x1a\n", f"{path} is not a PNG"
    assert data[12:16] == b"IHDR", f"{path} missing IHDR chunk"
    return struct.unpack(">II", data[16:24])


def test_site_launch_metadata_headers_and_copy():
    astro_config = (ROOT / "site" / "astro.config.mjs").read_text(encoding="utf-8")
    assert 'site: "https://canto-app.pages.dev"' in astro_config

    layout = (ROOT / "site" / "src" / "layouts" / "BaseLayout.astro").read_text(encoding="utf-8")
    for token in (
        'rel="canonical"',
        'property="og:url"',
        'name="twitter:card"',
        "Skip to content",
        'id="main-content"',
        "ogImageUrl",
    ):
        assert token in layout, f"BaseLayout.astro missing {token}"
    assert 'content="/images/' not in layout

    headers = (ROOT / "site" / "public" / "_headers").read_text(encoding="utf-8")
    for token in (
        "! Referrer-Policy",
        "Referrer-Policy: strict-origin-when-cross-origin",
        "X-Content-Type-Options: nosniff",
        "X-Frame-Options: DENY",
        "Permissions-Policy:",
        "Content-Security-Policy:",
        "https://static.cloudflareinsights.com",
        "https://cloudflareinsights.com",
    ):
        assert token in headers, f"_headers missing {token}"

    robots = (ROOT / "site" / "public" / "robots.txt").read_text(encoding="utf-8")
    assert "https://canto-app.pages.dev/sitemap.xml" in robots

    sitemap = (ROOT / "site" / "public" / "sitemap.xml").read_text(encoding="utf-8")
    for url in (
        "https://canto-app.pages.dev/",
        "https://canto-app.pages.dev/privacy/",
        "https://canto-app.pages.dev/terms/",
        "https://canto-app.pages.dev/refunds/",
    ):
        assert url in sitemap, f"sitemap.xml missing {url}"

    for rel in (
        "site/src/pages/index.astro",
        "site/src/pages/privacy.astro",
        "site/src/pages/terms.astro",
        "site/src/pages/refunds.astro",
        "site/src/data/site.ts",
        "site/src/components/AuthorshipStage.tsx",
    ):
        text = (ROOT / rel).read_text(encoding="utf-8")
        assert "\u2014" not in text, rel
        assert " \u2013 " not in text, rel
        assert scan_prohibited_terms(text) == [], rel
        lower = text.lower()
        for forbidden in (
            "behavioural",
            "for the room",
            "support hoops",
            "no hoops",
            "unlock canto for life",
            "-&gt;",
        ):
            assert forbidden not in lower, f"{rel} contains forbidden phrase {forbidden!r}"
        assert not re.search(
            r'(?:^|[.!?]\s+|"|>)[\s]*instead of ',
            text,
            re.IGNORECASE | re.MULTILINE,
        ), f"{rel} opens a sentence/block with 'Instead of '"
        assert not re.search(r"(?<!-)->(?!>)", text), f"{rel} contains ASCII arrow '->'"

    index_page = (ROOT / "site" / "src" / "pages" / "index.astro").read_text(encoding="utf-8")
    terms_page = (ROOT / "site" / "src" / "pages" / "terms.astro").read_text(encoding="utf-8")
    privacy_page = (ROOT / "site" / "src" / "pages" / "privacy.astro").read_text(encoding="utf-8")
    refunds_page = (ROOT / "site" / "src" / "pages" / "refunds.astro").read_text(encoding="utf-8")
    for token in ("Gemini", "OpenRouter"):
        assert token in index_page, f"index.astro missing {token}"
        assert token in terms_page, f"terms.astro missing {token}"
    for token in ("as is", "limitation of liability"):
        assert token in terms_page.lower(), f"terms.astro missing {token}"
    for token in ("Delete local Journey", "Vault data", "Forget local data", "Cloudflare Web Analytics", "cookieless"):
        assert token in privacy_page, f"privacy.astro missing {token}"

    sitemap_dates = dict(
        re.findall(
            r"<loc>https://canto-app\.pages\.dev(/[^<]*)</loc>\s*<lastmod>(\d{4}-\d{2}-\d{2})</lastmod>",
            sitemap,
        )
    )
    assert "/" in sitemap_dates, f"sitemap.xml missing valid / lastmod: {sitemap_dates}"
    datetime.strptime(sitemap_dates["/"], "%Y-%m-%d")
    for route, page_text in (
        ("/privacy/", privacy_page),
        ("/terms/", terms_page),
        ("/refunds/", refunds_page),
    ):
        match = re.search(r"Last updated:\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", page_text)
        assert match, f"{route} missing Last updated date"
        iso_date = datetime.strptime(match.group(1), "%d %B %Y").strftime("%Y-%m-%d")
        assert sitemap_dates.get(route) == iso_date, (
            f"{route} sitemap lastmod {sitemap_dates.get(route)!r} != {iso_date!r}"
        )


def test_store_listing_and_screenshot_parity():
    listing = (ROOT / "extension" / "store" / "listing.md").read_text(encoding="utf-8")
    for token in ("https://canto-app.pages.dev/privacy/", "Delete local Journey & Vault data", "JSON"):
        assert token in listing, f"listing.md missing {token}"
    assert "\u2014" not in listing
    assert " \u2013 " not in listing
    assert scan_prohibited_terms(listing) == []
    assert "Authorship Sheet" in listing
    for forbidden in (
        "authorship provenance view",
        "PROFILE_DB_PATH",
        "cantoLocalWorkspaceV1",
        "->",
    ):
        assert forbidden not in listing, f"listing.md contains {forbidden!r}"

    timeline = (ROOT / "frontend" / "src" / "components" / "StepTimeline.tsx").read_text(
        encoding="utf-8"
    )
    assert "\u2013" not in timeline
    assert "\u2014" not in timeline

    shot1 = ROOT / "extension" / "store" / "screenshot-1.png"
    shot2 = ROOT / "extension" / "store" / "screenshot-2.png"
    site_ws = ROOT / "site" / "public" / "images" / "canto-workspace.png"
    site_settings = ROOT / "site" / "public" / "images" / "canto-settings.png"
    promo = ROOT / "extension" / "store" / "promo-tile.png"

    assert _png_dimensions(shot1) == (1280, 800)
    assert shot1.read_bytes() == site_ws.read_bytes()
    assert _png_dimensions(shot2) == (1280, 800)
    assert shot2.read_bytes() == site_settings.read_bytes()
    assert _png_dimensions(promo) == (440, 280)


def _write_minimal_ext_dist(dist_dir: Path) -> None:
    (dist_dir / "icons").mkdir(parents=True, exist_ok=True)
    (dist_dir / "assets").mkdir(parents=True, exist_ok=True)
    (dist_dir / "manifest.json").write_text(
        json.dumps({"manifest_version": 3, "name": "Canto", "version": "2.0.0"}),
        encoding="utf-8",
    )
    for rel in (
        "sidepanel.html",
        "index.html",
        "background.js",
        "content.js",
        "icons/icon16.png",
        "icons/icon48.png",
        "icons/icon128.png",
    ):
        (dist_dir / rel).write_bytes(b"ok")
    (dist_dir / "assets" / "newsreader-latin-wght-normal.woff2").write_bytes(b"w1")
    (dist_dir / "assets" / "plus-jakarta-sans-latin-wght-normal.woff2").write_bytes(b"w2")
    (dist_dir / "assets" / "index-abc123.js").write_bytes(b"console.log('ok');")


def test_package_extension_validates_and_packs_posix_zip(tmp_path, monkeypatch):
    dist_dir = tmp_path / "dist_in"
    out_dir = tmp_path / "out"
    _write_minimal_ext_dist(dist_dir)

    zip_path, entries, digest = package_extension(dist_dir, out_dir)
    assert zip_path.name == "canto-extension-v2.0.0.zip"
    assert zip_path.is_file()
    assert len(digest) == 64
    assert "manifest.json" in entries
    with zipfile.ZipFile(zip_path) as zf:
        names = zf.namelist()
        assert "manifest.json" in names
        assert all("\\" not in n for n in names)
        info = zf.getinfo("manifest.json")
        assert info.date_time == (2026, 1, 1, 0, 0, 0)
        assert info.external_attr == (0o644 << 16)

    # Deterministic across repeated runs.
    _, _, digest_2 = package_extension(dist_dir, out_dir)
    assert digest_2 == digest

    def _expect_value_error(needle: str) -> None:
        try:
            package_extension(dist_dir, out_dir)
        except ValueError as exc:
            assert needle in str(exc), f"Expected {needle!r} in {exc!r}"
        else:
            raise AssertionError(f"Expected ValueError containing {needle!r}")

    # Disallowed files (.map, .env).
    for bad_name in ("extra.js.map", ".env"):
        bad_file = dist_dir / "assets" / bad_name
        bad_file.write_text("bad", encoding="utf-8")
        _expect_value_error("Disallowed file")
        bad_file.unlink()

    # Wrong woff2 count (3rd font).
    third_font = dist_dir / "assets" / "cyrillic-latin-extra.woff2"
    third_font.write_bytes(b"w3")
    _expect_value_error("Expected exactly 2 .woff2 files")
    third_font.unlink()

    # Non-Latin / latin-ext filename guard (count stays 2).
    latin_font = dist_dir / "assets" / "newsreader-latin-wght-normal.woff2"
    latin_ext = dist_dir / "assets" / "newsreader-latin-ext-wght-normal.woff2"
    latin_font.rename(latin_ext)
    _expect_value_error("Unexpected non-Latin font file")
    latin_ext.rename(latin_font)

    # Nested non-Latin font inside assets/sub/ is caught recursively.
    sub_dir = dist_dir / "assets" / "sub"
    sub_dir.mkdir()
    nested_font = sub_dir / "extra.woff2"
    nested_font.write_bytes(b"w3")
    _expect_value_error("Expected exactly 2 .woff2 files")
    nested_font.unlink()
    sub_dir.rmdir()

    # Main JS bundle size limit (>= 500_000 bytes).
    main_js = dist_dir / "assets" / "index-abc123.js"
    orig_js = main_js.read_bytes()
    main_js.write_bytes(b"x" * 500_000)
    _expect_value_error("500000 bytes")
    main_js.write_bytes(orig_js)

    # Multiple and missing main index-*.js bundles.
    extra_js = dist_dir / "assets" / "index-def456.js"
    extra_js.write_bytes(b"console.log(2);")
    _expect_value_error("Expected exactly 1 main index-*.js")
    extra_js.unlink()
    main_js.unlink()
    _expect_value_error("Expected exactly 1 main index-*.js")
    main_js.write_bytes(orig_js)

    # Missing required file.
    bg_js = dist_dir / "background.js"
    bg_js.unlink()
    _expect_value_error("Missing required extension file: background.js")
    bg_js.write_bytes(b"ok")

    # Manifest version_code & path-traversal version checks.
    manifest_file = dist_dir / "manifest.json"
    orig_manifest = manifest_file.read_text(encoding="utf-8")
    manifest_file.write_text(json.dumps({"manifest_version": 2, "version": "2.0.0"}), encoding="utf-8")
    _expect_value_error("manifest_version 3")
    for bad_ver in ("", "../2.0.0", "2.0.0/evil", "2.0.0-beta"):
        manifest_file.write_text(
            json.dumps({"manifest_version": 3, "version": bad_ver}),
            encoding="utf-8",
        )
        _expect_value_error("Invalid manifest.json version")
    manifest_file.write_text(orig_manifest, encoding="utf-8")

    # Symlink rejection (monkeypatched for privilege-free cross-OS determinism).
    monkeypatch.setattr(Path, "is_symlink", lambda self: self.name == "content.js")
    _expect_value_error("Refusing symlink")
