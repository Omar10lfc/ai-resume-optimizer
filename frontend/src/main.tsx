import { StrictMode, Suspense, lazy } from 'react'
import { createRoot } from 'react-dom/client'
import './fonts.css'
import './index.css'
import { initTheme } from './lib/theme'
import { ErrorBoundary } from './components/ErrorBoundary'
import App from './App.tsx'

// Applied before the first paint so the page never flashes the wrong theme.
// Bundled module code — no inline scripts, so MV3 CSP stays intact.
initTheme()

const BreakUiHarness = import.meta.env.DEV
  ? lazy(() => import('./dev/BreakUiHarness'))
  : null

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <ErrorBoundary>
      {BreakUiHarness ? (
        <Suspense fallback={<App />}>
          <BreakUiHarness />
        </Suspense>
      ) : (
        <App />
      )}
    </ErrorBoundary>
  </StrictMode>,
)
