# Canto Frontend

React 19, TypeScript, Vite, and Tailwind CSS v4 app shared by the web UI and the Chrome MV3 side panel extension.

## Scripts

Run these commands from `frontend/`:

| Command | Script / action |
| :--- | :--- |
| `npm run dev` | Start the Vite dev server (`vite`). |
| `npm run lint` | Run Oxlint across the frontend (`oxlint`). |
| `npm run build` | Typecheck project references and build the web bundle (`tsc -b && vite build`). |
| `npm run preview` | Preview the built web bundle (`vite preview`). |
| `npm run typecheck:extension` | Typecheck the extension sources (`tsc -p tsconfig.extension.json`). |
| `npm run build:extension` | Build the Chrome extension bundle into `../extension/dist` (`node build_extension.mjs`). |
| `npm run test` | Run all Node tests (`node --experimental-strip-types --test --test-concurrency=1 tests/*.test.mjs`). |
| `npm run test:extension` | Run the extension scraper tests (`node --experimental-strip-types --test tests/extension_scraper.test.mjs`). |

## Additional checks and packaging

- CI (`.github/workflows/ci.yml`) runs `npm run lint`, `npm run build`, `npm run typecheck:extension`, `npm run test`, `npm audit --omit=dev --audit-level=high`, and `npm run build:extension` from `frontend/`, followed by a font check verifying `dist/assets` and `extension/dist/assets` each contain 2 Latin `.woff2` files.
- `npx tsc -b --noEmit` (run from `frontend/`): standalone typecheck across the TypeScript project references without emitting build artifacts.
- `python scripts/package_extension.py` (run from repo root): validate `extension/dist` and write a deterministic Chrome Web Store zip into `dist/`.

## Notes

- Bundled typography stays Latin-only (`@fontsource-variable/newsreader` and `@fontsource-variable/plus-jakarta-sans`).
- See the root [README.md](../README.md) for backend setup, environment variables, and extension packaging details.
