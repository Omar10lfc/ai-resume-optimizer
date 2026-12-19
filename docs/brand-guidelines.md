# Canto Brand Guidelines v1.0

> Last updated: 2026-12-08
> Status: Ready for Approval

## Quick Reference

| Element | Value |
|---------|-------|
| Product Name | **Canto** |
| Positioning Line | Your career, in your own words. |
| Brand Metaphor | A job search owned like a novel you write chapter by chapter, learning from every try until reaching the golden point. |
| Primary Mark | **Icon 1C (Sprout Ribbon)**: notched forest emerald bookmark, sweeping negative-space `C` journey curve, warm golden-ochre point. |
| Primary Brand Color | Forest Emerald `#1B6B50` (Light) / Sage Emerald `#4EC498` (Dark) |
| Milestone Accent | Golden Ochre `#9A5616` text / `#B4691E` mark (Light) / Honey Gold `#E5A952` (Dark) |
| Typography | `Newsreader Variable` (editorial headings, wordmark, Resume Sheet) + `Plus Jakarta Sans Variable` (all UI, prose, `tabular-nums`) |
| Voice | Warm, Honest, Direct, Quietly Hopeful |

---

## 1. Color Palette

Zero violet or lavender appears anywhere in Canto's brand or UI tokens. Every text and control pairing meets WCAG 2.1 AA (`>= 4.5:1` for normal text, `>= 3:1` for large text and UI components).

### Light Mode (Botanical Daylight)

| Token | Name | Hex / Value | Usage | Contrast Verified |
|-------|------|-------------|-------|-------------------|
| `--canvas` | Soft Linen | `#F6F8F5` | Page background | Base |
| `--surface` | Crisp Paper | `#FFFFFF` | Primary cards, sheets, header | Base |
| `--raised` | Crisp Paper | `#FFFFFF` | Popovers, interactive pills | Base |
| `--raised-hover` | Morning Mist | `#EFF4F0` | Subtle hover surface | Base |
| `--inset` | Sage Linen | `#EDF2EE` | Inputs, segmented tracks, inset panels | Base |
| `--line` | Pale Eucalyptus | `#DDE5DF` | Hairline 1px borders and dividers | Subtle divider |
| `--line-strong` | Stone Sage | `#C2D1C7` | Strong borders, input hover | `>= 3:1` vs dark ink |
| `--ink` | Deep Pine Ink | `#13221C` | Primary headings, body text, wordmark | `15.8:1` on `#FFFFFF`, `14.7:1` on `#F6F8F5` (AAA) |
| `--ink-2` | Muted Pine | `#3A5046` | Secondary copy, field labels | `8.4:1` on `#FFFFFF`, `7.8:1` on `#F6F8F5` (AAA) |
| `--ink-3` | Quiet Sage Slate | `#526A60` | Metadata, timestamps, helper copy | `5.7:1` on `#FFFFFF`, `5.3:1` on `#F6F8F5` (AA+) |
| `--accent` | Forest Emerald | `#1B6B50` | Active links, icons, active tab text | `6.3:1` on `#FFFFFF`, `5.8:1` on `#F6F8F5` (AA+) |
| `--accent-strong` | Deep Spruce | `#14533E` | Hover text and active icon emphasis | `8.9:1` on `#FFFFFF` (AAA) |
| `--accent-fill` | Forest Emerald | `#1B6B50` | Primary button fill, progress bars | `#FFFFFF` text is `6.3:1` (AA+) |
| `--accent-fill-hover` | Deep Spruce | `#14533E` | Primary button hover fill | `#FFFFFF` text is `8.9:1` (AAA) |
| `--accent-contrast` | Paper White | `#FFFFFF` | Text on `--accent-fill` | `6.3:1` (AA+) |
| `--accent-tint` | Emerald Wash | `rgba(27, 107, 80, 0.10)` | Verified proof tint, active subtle wash | Pairs with `--accent` |
| `--gold` | Ochre Ink | `#9A5616` | Milestone text (`Applied`, `Offer`), warm cues | `5.5:1` on `#FFFFFF`, `5.1:1` on `#F6F8F5` (AA+) |
| `--gold-mark` | Honey Ochre | `#B4691E` | Icon 1C golden point, milestone borders | `4.1:1` UI graphical AA |
| `--gold-tint` | Warm Honey Wash | `rgba(180, 105, 30, 0.12)` | Milestone pill background | Pairs with `--gold` |
| `--ok` | Forest Emerald | `#1B6B50` | Confirmed truth, grounded proof | `6.3:1` (AA+) |
| `--warn` | Ochre Ink | `#9A5616` | Gentle cautions, partial fit | `5.5:1` (AA+) |
| `--danger` | Crimson Ink | `#B4233C` | Destructive actions, real errors | `6.1:1` on `#FFFFFF` (AA+) |
| `--info` | Deep Slate Blue | `#1E4E8C` | Neutral informational status | `8.3:1` on `#FFFFFF` (AAA) |

### Dark Mode (Deep Slate-Pine)

| Token | Name | Hex / Value | Usage | Contrast Verified |
|-------|------|-------------|-------|-------------------|
| `--canvas` | Slate Pine | `#0F1714` | Dark page & side-panel background | Base |
| `--surface` | Dark Moss | `#15201B` | Cards, sheets, sticky bar | Base |
| `--raised` | Elevated Pine | `#1B2A24` | Modals, popovers, interactive controls | Base |
| `--raised-hover` | Pine Hover | `#22352D` | Hover surface | Base |
| `--inset` | Deep Forest Well | `#0C1310` | Inputs, tracks | Base |
| `--line` | Dark Sage Line | `#25372F` | 1px borders and dividers | Subtle divider |
| `--line-strong` | Moss Border | `#354D43` | Strong control borders | UI component border |
| `--ink` | Soft Mist | `#EDF2EF` | Primary text, headings, wordmark | `15.6:1` on `#0F1714`, `14.3:1` on `#15201B` (AAA) |
| `--ink-2` | Mist Sage | `#B2C5BC` | Secondary copy, labels | `9.4:1` on `#15201B` (AAA) |
| `--ink-3` | Quiet Lichen | `#8EA69B` | Metadata, helper copy | `6.4:1` on `#15201B` (AA+) |
| `--accent` | Bright Sage | `#4EC498` | Active text, links, icons | `8.3:1` on `#15201B` (AAA) |
| `--accent-strong` | Soft Mint | `#74D8B2` | Hover emphasis | `10.5:1` on `#15201B` (AAA) |
| `--accent-fill` | Emerald Action | `#2E9B74` | Primary button fill | `#081510` text is `6.2:1` (AA+) |
| `--accent-fill-hover` | Brighter Emerald | `#38B085` | Primary button hover | `#081510` text is `7.7:1` (AAA) |
| `--accent-contrast` | Deep Pine Black | `#081510` | Text on dark `--accent-fill` | `6.2:1` (AA+) |
| `--accent-tint` | Dark Sage Wash | `rgba(78, 196, 152, 0.14)` | Active/verified subtle wash | Pairs with `--accent` |
| `--gold` | Luminous Honey | `#E5A952` | Milestone text, active stage, golden point | `8.8:1` on `#15201B` (AAA) |
| `--gold-mark` | Luminous Honey | `#E5A952` | Icon 1C golden point, highlight dot | `8.8:1` (AAA) |
| `--gold-tint` | Dark Honey Wash | `rgba(229, 169, 82, 0.15)` | Milestone pill wash | Pairs with `--gold` |
| `--ok` | Bright Sage | `#4EC498` | Confirmed proof | `8.3:1` (AAA) |
| `--warn` | Luminous Honey | `#E5A952` | Gentle cautions | `8.8:1` (AAA) |
| `--danger` | Soft Coral Red | `#F87171` | Errors, destructive actions | `6.4:1` on `#15201B` (AA+) |
| `--info` | Soft Sky | `#7FB3FF` | Informational notes | `7.8:1` on `#15201B` (AAA) |

---

## 2. Typography

### Strict 2-Family, Self-Hosted MV3-Safe Stack

Chrome Manifest V3 blocks remote font CDNs inside extension pages (`sidepanel.html`). Canto self-hosts **exactly two** variable font families via Vite (`@fontsource-variable/newsreader` and `@fontsource-variable/plus-jakarta-sans`), bundled locally into both `frontend/dist/assets/` and `extension/dist/assets/`.

```css
--font-serif: 'Newsreader Variable', Georgia, 'Iowan Old Style', 'Palatino Linotype', serif;
--font-sans: 'Plus Jakarta Sans Variable', ui-sans-serif, system-ui, -apple-system, 'Segoe UI', sans-serif;
```

- **No 3rd monospace font in standard UI:** All scores, counts, dates, and character counters use `var(--font-sans)` with `font-variant-numeric: tabular-nums`. System monospace is permitted only inside raw LaTeX/diff code views.
- **Sentence case everywhere:** Never use tracked-out `ALL CAPS` micro-labels or pre-heading eyebrow kickers.
- **Readable measure:** Body prose stays `<= 65ch`.

### Strict 3-Size Body Scale (Navbar Wordmark & Page `<h1>` Exempt)

| Role | Token | Size | Weight | Line Height | Tracking | Family |
|------|-------|------|--------|-------------|----------|--------|
| Navbar Wordmark | `.canto-wordmark` | `20px` (`1.25rem`) | `600` | `1.1` | `-0.02em` | `--font-serif` |
| Page Title (`<h1>`) | `.canto-h1` | `24px–28px` (`1.5rem–1.75rem`) | `600` | `1.2` | `-0.025em` | `--font-serif` |
| Section Heading | `--text-heading` | `18px` (`1.125rem`) | `600` | `1.3` | `-0.02em` | `--font-serif` (workspace headings) / `--font-sans` (compact modals) |
| Body & Lists | `--text-body` | `15px` (`0.9375rem`) | `400` / `600` | `1.55` | `0` | `--font-sans` (or `--font-serif` inside Resume Sheet) |
| Compact Controls & Metadata | `--text-sm` | `13px` (`0.8125rem`) | `400` / `600` | `1.4` | `0` | `--font-sans` |

**Minimum text size above the fold:** `13px` (`0.8125rem`). Do not introduce `< 13px` labels above the fold or intermediate `20px–24px` body steps.

---

## 3. Logo & Mark — Icon 1C (Sprout Ribbon)

### Meaning
- **Notched Emerald Bookmark:** Marks the chapter you are actively writing in your career journey.
- **Sweeping Negative-Space `C` Curve:** The path of learning, revising, and growing across applications.
- **Warm Golden Point:** The goal and role you are working toward, waiting ahead with quiet assurance.

### Canonical Vector Geometry (`viewBox="0 0 64 64"`)

```xml
<!-- Standard (24px–128px) -->
<svg viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <path d="M16 25C16 13.5 24.5 6 38.5 6C44.5 6 48 8.8 48 13.5V56.8C48 58.25 46.32 59.05 45.2 58.13L32 47.4L18.8 58.13C17.68 59.05 16 58.25 16 56.8V25Z" fill="#1B6B50"/>
  <path d="M39.5 14.5C29.5 16.5 24 23.2 24 32.2C24 36.8 26.8 39.8 31.5 39.8C35.2 39.8 38.2 37.7 39.5 34.8" stroke="#FFFFFF" stroke-width="3.8" stroke-linecap="round"/>
  <circle cx="38.5" cy="25.5" r="3.8" fill="#B4691E"/>
</svg>
```

*Optical `16px` toolbar variant* thickens the curve stroke to `5.0` and dot radius to `4.5` so the `C` curve and golden point stay unmistakable at `16×16` on both light and dark browser chrome.

### Variants & Export Targets

| Variant | File | Usage |
|---------|------|-------|
| React Component | `frontend/src/components/CantoMark.tsx` | App header, side panel, onboarding |
| Web Favicon | `frontend/public/favicon.svg` | Browser tab icon |
| Extension Icons | `extension/icons/icon16.png`, `icon48.png`, `icon128.png` | Chrome/Edge toolbar & Web Store |
| Content Trigger Icon | Inline SVG inside `extension/src/content.ts` | Floating `"Craft in Canto"` job-board pill |

### Clear Space, Minimum Size & Don'ts
- **Clear space:** At least `25%` of mark height on all sides.
- **Minimum sizes:** `16px` (optical toolbar icon), `24px` (standard UI icon), `96px` (horizontal icon + wordmark lockup).
- **Don'ts:** Never replace the mark with generic AI sparkles; never add drop shadows, neon glows, or gradients; never skew, rotate, or recolor outside the Forest Emerald + Golden Ochre palette.

---

## 4. Voice & Tone

### Personality Traits

| Trait | We Are | We Are Not |
|-------|--------|------------|
| **Warm & Encouraging** | Steady, human, quietly reassuring | Cheesy, pep-rally, patronizing |
| **Honest & Grounded** | Transparent about gaps, loyal to real evidence | Inventive, salesy, buzzword-heavy |
| **Direct & Crisp** | Short plain sentences, verb + object actions | Wordy, academic, technical jargon |
| **Respectful of Ownership** | "Your chapter", "your voice", "your proof" | "Our AI wrote this for you" |

### UI Copy Rules
- **Buttons:** Always a clear verb + object (`"Craft my application"`, `"Save for later"`, `"Save to Vault"`, `"Download PDF"`, `"Open interview guide"`).
- **Headings:** Benefit or clear purpose in sentence case (`"What your field is asking for"`, `"Your living proof"`, `"Review what fits"`).
- **No em-dashes or spaced en-dashes** in generated UI microcopy (preserve user-supplied resume/JD text verbatim).
- **No developer chrome on main screens:** Never expose `"LangGraph pipeline"`, `"Provider online"`, `"ATS · cover letter · interview prep"`, or `"JSON"` in primary navigation.

### Prohibited Terms (Both UI Copy AND Generated Resumes / Cover Letters)

| Avoid | Use Instead |
|-------|-------------|
| `spearheaded`, `orchestrated`, `championed` | `built`, `led`, `shipped`, `designed`, `ran` |
| `leveraged`, `utilized` | `used`, `applied`, `built with` |
| `synergistic`, `transformative`, `cutting-edge`, `dynamic`, `robust`, `seamless` | Concrete tool, scale, constraint, or measurable result |
| `passionate`, `results-driven`, `detail-oriented`, `uniquely positioned`, `thrilled` | Specific project, curiosity, or real problem solved |
| `delve`, `tapestry`, `testament to`, `resonates deeply`, `fostered` | Direct plain English |
| `AI-powered`, `magic`, `supercharge`, `revolutionize` | Describe the concrete outcome plainly |

### Sample UI Copy Rewrites

| Before | After (Canto) |
|--------|---------------|
| `AI Resume Optimizer · LangGraph pipeline` | `Canto · Your career, in your own words` |
| `Provider online` (header badge) | *(Hidden when healthy; quiet banner only if backend is unreachable)* |
| `Optimize Resume` (floating job-board pill) | `Craft in Canto` |
| `One panel, four deliverables` (onboarding) | `Every application, in your own words` |
| `Missing Skills (5)` | `What this role asks for (5)` |
| `ATS Score: 54%` (harsh red header badge) | `Strengths matched · 3 quick gaps to review` (with calm numeric breakdown inside details) |

---

## 5. Iconography & Imagery

- **UI Icons:** `@phosphor-icons/react` (regular weight `1.5px` stroke for calm editorial feel; bold only inside active controls/badges). No raw emoji in production UI controls.
- **No decorative stock photography** inside the workspace; let typography, paper-like surfaces, and real user content carry the screen.
- **Store Promo & Screenshots:** Recapture `extension/store/screenshot-1.png` (`1280×800`), `screenshot-2.png` (`1280×800`), and `promo-tile.png` (`440×280`) directly from the shipped Canto UI using Botanical Daylight colors and Icon 1C.

---

## 6. Component & Layout Rules

- **Opening format:** Workspace-first. Opens directly into live **Craft**, **Journey**, or **Vault** content with zero marketing hero banner.
- **Equal edges:** Header, main workspace, and footer share one centered `max-w-5xl` container (`px-3 sm:px-6`) with equal left and right edges.
- **No nested card cages:** Maximum one bordered `.panel` surface depth. Separate inner subsections using whitespace, `1px solid var(--line)` dividers, or `--inset` surface tint.
- **No decorative non-interactive chips:** Bordered capsules/pills are strictly for interactive controls (stage toggles, selectable Vault tags, truth-check chips) or genuine semantic verification states.
- **Border Radius Scale:** `--radius-sm: 6px` (compact controls), `--radius-md: 10px` (buttons, inputs), `--radius-lg: 14px` (panels, sheets), `9999px` (interactive pills).
- **Spacing Scale:** `4 / 8 / 12 / 16 / 24 / 32px`; minimum interactive tap target `>= 24px` compact inline and `>= 44px` on primary mobile/toolbar controls.

---

## 7. Changelog

| Version | Date | Summary |
|---------|------|---------|
| 1.0 | 2026-12-08 | Initial Canto brand guidelines (Botanical Daylight palette, Icon 1C Sprout Ribbon, 2-font self-hosted typography, anti-AI-slop voice). |
