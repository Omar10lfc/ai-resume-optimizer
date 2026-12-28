"""Item 3 (follow-up) gap test for commit 39a1fd7: the privacy copy is
factual - old false claims are gone, new truthful copy is present, and the
web privacy & terms page names the provider and states that names, emails
and phone numbers are sent to it unredacted."""

from pathlib import Path

from agent.prose_guard import scan_prohibited_terms

REPO = Path(__file__).resolve().parents[1]
FRONT = REPO / "frontend" / "src"


def test_privacy_copy_is_factual():
    onboarding = (FRONT / "components" / "Onboarding.tsx").read_text(encoding="utf-8")
    app = (FRONT / "App.tsx").read_text(encoding="utf-8")
    privacy_page = (FRONT / "PrivacyTermsPage.tsx").read_text(encoding="utf-8")
    # Old false claims are gone.
    for gone in ("Your data stays with you", "never synced anywhere",
                 "stored only in your browser",
                 "Resume text stays in this browser"):
        assert gone not in onboarding, gone
        assert gone not in app, gone
    # New factual copy is present.
    assert "Your data stays local" not in onboarding
    assert "Saved locally; sent to your model provider" in onboarding
    assert "model provider" in onboarding
    assert "Generated text is reviewable AI output" in onboarding
    assert "Local app · model provider processes data" in app
    assert "Canto · Local app · model provider processes data" in app
    assert "Canto · Hosted workspace · model provider processes data" in app
    assert "<Onboarding open storageMode={storageMode}" in app
    assert "local app's databases" in onboarding
    assert "this browser's storage" in onboarding
    assert "configured backend" in onboarding
    assert "\u2014" not in onboarding
    assert " \u2013 " not in onboarding
    assert scan_prohibited_terms(onboarding) == []
    assert "Privacy & terms" in app
    # Web privacy & terms page: reachable, names the provider, states the
    # unredacted sending of names/emails/phone numbers, has limitations.
    assert "PrivacyTermsPage" in app
    assert "Groq" in privacy_page
    # Normalize the JSX whitespace for the (wrapped) assertion strings.
    normalized_page = " ".join(privacy_page.split())
    assert ("names, emails and phone numbers are sent to the provider "
            "unredacted") in normalized_page
    assert "Limitations" in normalized_page
    for token in (
        "Gemini",
        "Ollama",
        "Polar",
        "Scan form questions",
        "never auto-fills",
        "IndexedDB",
        "cantoLocalWorkspaceV1",
        "cantoLicenseCache",
        "fingerprint",
    ):
        assert token in normalized_page, f"PrivacyTermsPage missing {token}"
    assert "\u2014" not in privacy_page
    assert " \u2013 " not in privacy_page
    assert scan_prohibited_terms(privacy_page) == []
