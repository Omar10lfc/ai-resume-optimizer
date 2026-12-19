# LinkedIn smoke pass: manual checklist

Automated coverage that already exists (run `cd frontend && npm run test:extension`):
- LinkedIn rule matches only `/jobs/` URLs (feed, messaging, and profile URLs return `null` instead of falling through to the generic scraper).
- Title, company, location, and description selectors, selector priority, and upsell-footer stripping.
- Missing-description and upsell-only fall-through, generic fallback, whitespace-only fallback ordering, and Ashby/Workday title splitting.

A **live** pass cannot be completed from a headless/CI environment: unauthenticated requests to `linkedin.com/jobs/` are rejected by LinkedIn (HTTP 429 from this environment; a bogus `/jobs/view/123` returns 404). It needs a logged-in Chrome profile with the unpacked extension loaded.

## Steps

1. `cd frontend && npm run build:extension`, then `chrome://extensions` -> Developer mode -> **Load unpacked** -> select `extension/`.
2. In the same Chrome profile, log in to LinkedIn and open a **single job posting** (URL must contain `/jobs/view/`). Feed and messaging pages return no posting.
3. Wait for the floating **"Craft in Canto"** button (injected at 1.5s, retried at 3.5s, and on SPA navigation).
4. Click it. Expected:
   - the side panel opens;
   - the job form shows the *Clipped from <Company>* badge (or *Clipped from page* when company is absent) with the real title and company;
   - the description is populated and contains no "Job search faster with Premium" upsell text;
   - `chrome.storage.local.pendingScrapedJob` is consumed and cleared by the panel.
5. Click the toolbar icon on another job page: the panel opens even when the floating button is absent.
6. Run **Step 1** and **Step 2** against a live backend; confirm the SSE timeline, the 4 result tabs (`Resume sheet`, `Cover letter`, `Interview guide`, `Fit & details`), and the 4 artifact downloads.
7. Permission review in `chrome://extensions` -> extension **Details** -> *Site access*: the installed extension must **not** have access to all sites. Only localhost and 127.0.0.1 are granted at install.
8. In **Canto settings**, enter a cloud backend URL and click **Save settings**. Chrome should prompt for that origin only; accept and click **Test connection**. Deny it once and confirm **Test connection** reports `Backend offline (check URL or run server)` instead of silently working.

## Known limits
- LinkedIn frequently changes its class names; if the description stays empty on a `/jobs/` page, the generic fallback runs and the **Source** badge reads *Generic Web Scraper*.
- LinkedIn job search and feed URLs often require login and may render no posting; use a direct `/jobs/view/` URL.
- The extension sends scraped page text only to the backend URL you configured (see `store/privacy_policy.md`).
