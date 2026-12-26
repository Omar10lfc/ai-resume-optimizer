"""Extension readiness guards: least-privilege MV3 permissions + store assets."""
import json
from pathlib import Path

from agent.prose_guard import scan_prohibited_terms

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
    assert "[Background] Canto extension installed." in background_ts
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
