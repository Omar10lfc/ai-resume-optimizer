# Chrome Web Store listing: Canto

## Store name
Canto

## Short description (<= 132 characters)
Craft tailored resumes, cover letters, and interview prep in your own words right beside job postings.

## Category
Productivity

## Single purpose statement (for CWS dashboard)
Captures job postings into a side panel so you can tailor resumes, cover letters, and interview prep from your own experience.

## Full description
Tailor your resume, cover letter, and interview prep to the role in front of you without leaving the job board.

Canto is a Chrome side panel that reads the job posting on your screen and helps you shape an honest application from your real work. Missing skills appear as clear gaps to review, and ungrounded metrics are never added.

What you can do
- Capture job postings in one click from LinkedIn, Greenhouse, Lever, Indeed, Workday, and Ashby, or paste a link or description from any other site.
- Check requirement fit before writing: see what the role asks for, review gaps honestly, and confirm real experience or add context notes.
- Craft your application: export a tailored one-page PDF, DOCX, and editable LaTeX resume, generate a short cover letter, and inspect the authorship provenance view to see what changed and why.
- Track your Journey: save application chapters across stages, spot recurring field gaps across roles, re-download past PDFs, and open an interview pocket card with tailored talking points and STAR stories.
- Reuse your Vault: save Proof Vault stories once and pull matching examples into future applications.
- Draft application form answers: click **"Scan form questions"** on Greenhouse, Lever, Ashby, Workday, or LinkedIn forms to spot knockout questions (years, degree, visa, salary floor) and copy draft-only answers grounded in your active chapter and Proof Vault. Canto never auto-fills or submits forms.

Privacy and control
- Your saved resume draft, notes, captured posting, and settings stay stored locally in your browser.
- Data is sent only to the backend URL you configure (localhost by default, or a hosted server you choose). There are no ads, no analytics, and no data sale.
- Hold Settings -> "Forget local data" to clear your saved resume, notes, captured posting, active session, and onboarding flag while keeping connection settings.
- Use Settings -> "Delete all server data" (or "Delete local Journey & Vault data" in stateless hosted mode; confirm with DELETE ALL) to remove saved chapters, runs, checkpoints, artifacts, and Proof Vault stories from your backend or browser storage.
- In stateless hosted mode (`PROFILE_DB_PATH=off`), Journey chapters and Proof Vault stories stay in browser storage (`cantoLocalWorkspaceV1`) with JSON export/import backup in Settings.
- Cloud host access is opt-in: Chrome asks for permission only when you save a remote server URL. The extension installs without blanket web access.

Before installing
You need a running Canto backend (local or hosted) and your own model provider option in Settings: a free Groq or Gemini key, a paid OpenAI, Anthropic, or OpenRouter key, or a local Ollama or LM Studio model (when connected to a local backend). Keys stay in browser storage and are sent only to your configured backend.

## Assets
- `promo-tile.png` (440 x 280): Canto store tile.
- `screenshot-1.png` (1280 x 800): Canto Craft workspace view with demo data.
- `screenshot-2.png` (1280 x 800): Canto settings dialog showing Connection, Export & fit, and Data tabs with backend server URL, model provider selector, API key, Polar license key, and connection test.

## Store dashboard URLs
- Homepage URL: https://canto-app.pages.dev/
- Privacy policy URL: https://canto-app.pages.dev/privacy/
- Support email: cantoapp.support@gmail.com

## Permission justification (for the store review form)
- `sidePanel`: renders the Canto workspace beside the job posting.
- `content_scripts` (static host matches on the 6 supported job boards): adds the dismissible "Craft in Canto" trigger to read a job posting only when you click it, and reads visible application form question labels on Greenhouse, Lever, Ashby, Workday, and LinkedIn only when you click "Scan form questions" in the side panel.
- `storage`: persists your resume draft, notes, preferences, settings, and captured posting locally.
- `http://localhost/*`, `http://127.0.0.1/*`: reaches the default local backend on any port.
- Optional `https://*/*`, `http://*/*`: requested only when you configure a cloud backend, so the installed extension has no broad host access by default.
