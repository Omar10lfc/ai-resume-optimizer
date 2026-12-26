# Privacy Policy: Canto (Chrome Extension)

Last updated: 26 December 2026

## What the extension stores locally
Using `chrome.storage.local` (and `chrome.storage.session` for active run recovery) in your browser profile, Canto stores:

- `savedResumeText`: your saved resume text draft.
- `pendingUserNotes`: notes you enter for the current run.
- `pendingScrapedJob`: the most recently captured job posting (title, company, location when available, description, and URL).
- `uiTheme` and `resumeTheme`: your light or dark appearance preference and resume layout theme.
- `onboardedAt`: a flag showing whether you completed or skipped initial onboarding.
- Active run session ID (`cantoActiveSession` in `chrome.storage.session`): used to reconnect to an in-progress or completed run during the current browser session.
- Active run job context (`cantoActiveJob` in `chrome.storage.session`): stores the active run's job mode, text or URL, and title/company for reload recovery, and clears when you reset the workspace, load a saved chapter into Craft, a stored run fails, is missing, or is superseded, or you close the browser.
- Connection settings: `backendUrl`, optional basic-auth username and password (`appAuthUser`, `appAuthPass`), optional BYOK provider settings (`llmProvider`, `llmApiKey`, `llmModel`, `llmBaseUrl`, legacy `customGroqKey`), optional `licenseKey`, and anonymous trial identifier `cantoClientId`.
- Stateless hosted workspace storage (`cantoLocalWorkspaceV1` in `chrome.storage.local`): when connected to a stateless hosted backend (`PROFILE_DB_PATH=off`), Journey chapters, run snapshots, and Proof Vault stories stay in browser storage instead of a server database, with JSON export/import backup in Settings.
- Offline license grace cache (`cantoLicenseCache` in `chrome.storage.local`): stores a 24-hour SHA-256 fingerprint of your backend URL and license key plus its active status so temporary outages do not interrupt access. It never stores a duplicate raw license key.

Nothing is stored on developer-operated servers by the extension itself. In local SQLite mode, application history and Proof Vault items live on the backend server you configure; in stateless hosted mode, they stay in your browser (`cantoLocalWorkspaceV1`).

## Deletion and user controls
- **Settings -> "Forget local data"** (hold for 1.5s or press Enter twice): clears `savedResumeText`, `pendingUserNotes`, `pendingScrapedJob`, `onboardedAt`, `cantoActiveSession`, and `cantoActiveJob`. Connection settings (`backendUrl`, basic-auth credentials, provider/API key settings, license key, and `cantoClientId`) stay intact so you can reconnect; clear those fields manually in Settings if you want them gone.
- **Settings -> "Delete all server data"** (or **"Delete local Journey & Vault data"** in stateless hosted mode; type `DELETE ALL` to confirm): removes saved application chapters, runs, checkpoints, artifacts, and Proof Vault stories from your configured backend server (or clears `cantoLocalWorkspaceV1` in browser storage when stateless hosted mode is active).

## What is transmitted, and to whom
- Resume text, job postings, notes, and any Proof Vault stories you choose to include are sent **only to the backend URL you configure in Settings** (default `http://localhost:8000`) when you run a job check or craft an application.
- Your optional provider settings and API keys (`X-LLM-Provider`, `X-LLM-Api-Key`, `X-LLM-Model`, loopback-only `X-LLM-Base-Url`, legacy `X-Groq-Api-Key`), optional license key (`X-Canto-License-Key`), anonymous trial identifier (`X-Canto-Client-Id`), and basic-auth credentials are sent in request headers to that same configured backend only.
- The backend sends resume and job text (including contact details such as names, emails, and phone numbers unredacted) to your configured cloud or local model provider (Groq by default) to generate tailored resumes, cover letters, and interview prep. Provider-side retention follows that provider's own terms.
- **No analytics, advertising, telemetry, or third-party trackers** are included. We do not sell or share your data.

## Permissions
- `sidePanel`: renders the Canto side panel beside the job posting.
- `storage`: stores your local workspace draft, preferences, captured posting, active session ID, and connection settings in your browser.
- `content_scripts` (static host matches on LinkedIn, Indeed, Greenhouse, Lever, Workday, and Ashby): displays the dismissible "Craft in Canto" button and reads the visible job posting only when you click it; on Greenhouse, Lever, Ashby, Workday, and LinkedIn application pages, reads visible form question labels only when you click "Scan form questions" in the side panel.
- `http://localhost/*` and `http://127.0.0.1/*`: lets the extension reach your default local backend on any port without a permission prompt.
- Optional `https://*/*` and `http://*/*`: requested at runtime only when you save a non-local cloud backend URL in Settings. The extension installs without blanket host access.

## Job board scraping and form helper
The content script checks whether a supported posting is open so it can offer the "Craft in Canto" button, and extracts the visible job title, company, location (when present), description, and URL only when you click the button. Hidden page elements (such as `hidden`, `aria-hidden`, or CSS-hidden blocks) are excluded so only visible posting text is captured.

On Greenhouse, Lever, Ashby, Workday, and LinkedIn application pages, clicking **"Scan form questions"** inside the side panel reads visible form question labels on that click only. Hidden labels, password, file, hidden, submit, search, SSN, card, and CAPTCHA or anti-bot fields are skipped. Scanned questions are held in memory in the side panel to draft copy-ready answers from your active chapter and Proof Vault on your configured backend (scanned form questions themselves are not saved to extension storage or sent to any server), and Canto never auto-fills or submits any form field. It does not scrape in the background, collect browsing history, or transmit page content anywhere except your configured backend.

## Changes to this policy
If Canto changes what it stores, transmits, or requests in permissions, we will update this policy in the repository and update the "Last updated" date above before publishing a new version.

## Contact
For privacy questions or help deleting data, email cantoapp.support@gmail.com or open an issue in the project's repository issue tracker.
