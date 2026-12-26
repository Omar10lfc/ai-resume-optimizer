# Canto Browser Extension (Chrome, Manifest V3)

Wraps the Vite + React frontend as the Canto **side panel**, paired with a
background service worker and a content-script scraper that captures job
descriptions from job boards (LinkedIn, Greenhouse, Lever, Indeed, Workday, Ashby,
plus a generic fallback) in one click.

```
extension/
├── manifest.json          # MV3 spec (sidePanel, storage, least-privilege host permissions)
├── src/
│   ├── background.ts      # Service worker: side panel lifecycle + message relay
│   ├── content.ts         # Floating "Craft in Canto" button + click-only form scan handler
│   ├── formScanner.ts     # Read-only visible form label scanner (Greenhouse, Lever, Ashby, Workday, LinkedIn)
│   └── sites.ts           # Per-site CSS selector registry + generic fallback
├── index.html / sidepanel.html / background.js / content.js / assets/
│                          # Build artifacts mirrored from extension/dist (gitignored)
├── icons/                 # Toolbar + store icons (Icon 1C Sprout Ribbon)
└── store/                 # Chrome Web Store assets, listing, privacy policy, smoke checklist
```

## Build & Load

```bash
cd frontend
npm run build:extension      # builds UI + worker + content script, mirrors to extension/ and extension/dist/
npm run typecheck:extension  # type-only check of extension/src (Vite transpiles without checking)
```

1. Open `chrome://extensions` and enable Developer mode.
2. Click **Load unpacked** and select `extension/` (or `extension/dist/`).
3. Open any job posting and click the floating **"Craft in Canto"** button,
   or click the Canto toolbar icon to open the side panel.

## Backend connection (Settings in the panel header)

- **Backend URL** defaults to `http://localhost:8000`; point it at a cloud
  deployment for hosted use. Server-side CORS accepts extension origins via
  `EXTENSION_ORIGINS` (see `.env.example`).
- **Model provider & API key (BYOK)** is sent per request via `X-LLM-Provider`, `X-LLM-Api-Key`, `X-LLM-Model`, loopback-only `X-LLM-Base-Url` (on local backends), and legacy `X-Groq-Api-Key` for Groq/server-default requests. The server keeps fail-fast validation on its own config when no override key is supplied.
- **Polar license key** is sent as `X-Canto-License-Key` (validated directly with Polar without a local billing database), paired with a 24-hour SHA-256 offline grace cache (`cantoLicenseCache`).
- **Stateless hosted mode (`PROFILE_DB_PATH=off`)** keeps Journey chapters, run snapshots, and Proof Vault stories in browser storage (`cantoLocalWorkspaceV1`) with JSON export/import backup in Settings.
- **Basic auth** is forwarded when the server has `APP_AUTH_USERNAME` /
  `APP_AUTH_PASSWORD` set.

## Permission model (least privilege)

The extension installs with **no blanket web access**. `host_permissions` only
covers `http://localhost/*` and `http://127.0.0.1/*` (any port) so the default
local backend works immediately. Cloud backends live in
`optional_host_permissions`: saving a non-local backend URL in Settings calls
`chrome.permissions.request` for that origin only, from the user gesture.
If permission is denied, the panel reports the backend as offline instead of
silently working. After upgrading from the old blanket-permission build, open
Settings and re-save your cloud URL once to grant the new optional origin.

The job-board content scripts are declared by explicit `matches` in the
manifest (LinkedIn, Greenhouse, Lever, Indeed, Workday, Ashby), not by a broad
host grant.

## Tests and store assets

```bash
cd frontend
npm run test:extension   # Node fixture tests for sites.ts (no external deps)
```

The Node test runner loads `extension/src/sites.ts` and `extension/src/formScanner.ts`
with type stripping and selector-keyed DOM stubs, plus Vite SSR checks for
`content.ts` and `background.ts`: per-board URL matching, selector priority,
field extraction, upsell-footer stripping, click-only form scanning, sender
validation, and the generic fallback.
`tests/test_extension_readiness.py` guards the manifest permission shape and
store documentation parity.

To package a deterministic Chrome Web Store upload zip (`dist/canto-extension-v2.0.0.zip`):

```bash
python scripts/package_extension.py
```

`extension/store/` contains the Chrome Web Store submission assets:
`listing.md` (copy + permission justifications), `privacy_policy.md`,
`promo-tile.png` (440 x 280) and two 1280 x 800 screenshots. The screenshots were
captured from the built UI with demo data (no real PII). `LINKEDIN_SMOKE.md` is
the manual checklist for a logged-in Chrome pass; a live LinkedIn fetch cannot
be automated from a headless environment (LinkedIn returns 429 to anonymous
requests).

## Verification checklist

- Toolbar click opens the side panel; the floating button opens it and pre-fills
  the job description (badge: *Clipped from <Company>*).
- Resume text is persisted (`chrome.storage.local` -> `savedResumeText`) and
  restored on next session; cleared text is purged (or use **Settings -> "Forget local data"**).
- Step 1 / Step 2 stream over SSE from a live backend; PDF/DOCX artifacts
  resolve against the configured backend URL.
- Both flows show an error banner when the backend is offline
  (`"Test connection"` in Settings).

> Note: `manifest.json` requires Chrome >= 114 (Side Panel API). Re-run
> `npm run build:extension` after editing `frontend/src/**`; the panel app is
> built from the frontend sources.
