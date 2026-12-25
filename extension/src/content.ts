import { scrapeCurrentPage, type ScrapedJob } from "./sites";
import { scanApplicationForm } from "./formScanner";

const CONTAINER_ID = "canto-trigger-container";
const BUTTON_ID = "canto-trigger-btn";
const HIDE_BUTTON_ID = "canto-hide-btn";
const STYLE_ID = "canto-trigger-style";

const IDLE_BUTTON_HTML = `
  <svg width="18" height="18" viewBox="0 0 64 64" fill="none" aria-hidden="true" focusable="false" style="display:inline-block; vertical-align:middle; flex-shrink:0;">
    <path d="M16 25C16 13.5 24.5 6 38.5 6C44.5 6 48 8.8 48 13.5V56.8C48 58.25 46.32 59.05 45.2 58.13L32 47.4L18.8 58.13C17.68 59.05 16 58.25 16 56.8V25Z" fill="rgba(255, 255, 255, 0.16)"/>
    <path d="M39.5 14.5C29.5 16.5 24 23.2 24 32.2C24 36.8 26.8 39.8 31.5 39.8C35.2 39.8 38.2 37.7 39.5 34.8" stroke="#FFFFFF" stroke-width="5.0" stroke-linecap="round"/>
    <circle cx="38.5" cy="25.5" r="4.5" fill="#E5A952"/>
  </svg>
  <span>Craft in Canto</span>
`;

let resetTimer: number | null = null;
let injectTimer: number | null = null;
let latestJob: ScrapedJob | null = null;
let dismissedForUrl: string | null = null;

function ensureStyles() {
  if (document.getElementById(STYLE_ID)) return;
  const style = document.createElement("style");
  style.id = STYLE_ID;
  style.textContent = `
    #${CONTAINER_ID} {
      position: fixed;
      bottom: 24px;
      right: 24px;
      z-index: 2147483647;
      display: inline-flex;
      align-items: stretch;
      border-radius: 9999px;
      background-color: #1B6B50;
      color: #ffffff;
      border: 1px solid rgba(19, 34, 28, 0.22);
      box-shadow: 0 4px 14px rgba(19, 34, 28, 0.24), 0 1px 3px rgba(19, 34, 28, 0.16);
      font-family: system-ui, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
      line-height: 1.2;
      transition: background-color 160ms cubic-bezier(0.23, 1, 0.32, 1);
    }
    #${BUTTON_ID}, #${HIDE_BUTTON_ID} {
      appearance: none;
      background: transparent;
      border: none;
      color: inherit;
      font: inherit;
      line-height: 1.2;
      margin: 0;
      box-sizing: border-box;
      min-height: 40px;
      cursor: pointer;
      display: inline-flex;
      align-items: center;
      justify-content: center;
      gap: 6px;
      transition: background-color 160ms cubic-bezier(0.23, 1, 0.32, 1), transform 160ms cubic-bezier(0.23, 1, 0.32, 1);
    }
    #${BUTTON_ID} {
      padding: 10px 14px 10px 16px;
      font-size: 13px;
      font-weight: 600;
      letter-spacing: -0.01em;
      border-radius: 9999px 0 0 9999px;
      white-space: nowrap;
    }
    #${HIDE_BUTTON_ID} {
      min-width: 36px;
      padding: 0 12px 0 10px;
      font-size: 15px;
      font-weight: 600;
      border-left: 1px solid rgba(255, 255, 255, 0.24);
      border-radius: 0 9999px 9999px 0;
    }
    @media (hover: hover) and (pointer: fine) {
      #${BUTTON_ID}:hover, #${HIDE_BUTTON_ID}:hover {
        background-color: #14533E;
      }
    }
    #${BUTTON_ID}:active, #${HIDE_BUTTON_ID}:active {
      transform: scale(0.97);
    }
    #${BUTTON_ID}:focus-visible, #${HIDE_BUTTON_ID}:focus-visible {
      position: relative;
      z-index: 1;
      outline: none;
      box-shadow: 0 0 0 2px #ffffff, 0 0 0 4px #1B6B50;
    }
    @media (prefers-reduced-motion: reduce) {
      #${CONTAINER_ID}, #${BUTTON_ID}, #${HIDE_BUTTON_ID} {
        transition: background-color 160ms ease;
      }
      #${BUTTON_ID}:active, #${HIDE_BUTTON_ID}:active {
        transform: none;
      }
    }
  `;
  (document.head || document.documentElement).appendChild(style);
}

function removeTriggerContainer() {
  if (resetTimer !== null) {
    window.clearTimeout(resetTimer);
    resetTimer = null;
  }
  document.getElementById(CONTAINER_ID)?.remove();
}

function setFeedbackState(container: HTMLElement, btn: HTMLButtonElement, label: string, bg: string) {
  if (resetTimer !== null) {
    window.clearTimeout(resetTimer);
  }
  btn.textContent = label;
  container.style.backgroundColor = bg;
  resetTimer = window.setTimeout(() => {
    resetTimer = null;
    if (!btn.isConnected) return;
    btn.innerHTML = IDLE_BUTTON_HTML;
    container.style.backgroundColor = "";
  }, 2500);
}

function injectTriggerButton() {
  if (document.getElementById(CONTAINER_ID) || !document.body) return;
  ensureStyles();

  const container = document.createElement("div");
  container.id = CONTAINER_ID;

  const btn = document.createElement("button");
  btn.id = BUTTON_ID;
  btn.type = "button";
  btn.innerHTML = IDLE_BUTTON_HTML;

  const hideBtn = document.createElement("button");
  hideBtn.id = HIDE_BUTTON_ID;
  hideBtn.type = "button";
  hideBtn.setAttribute("aria-label", "Hide Canto button");
  hideBtn.title = "Hide on this posting";
  hideBtn.textContent = "×";

  hideBtn.addEventListener("click", () => {
    dismissedForUrl = window.location.href;
    removeTriggerContainer();
  });

  btn.addEventListener("click", () => {
    const freshJob = scrapeCurrentPage() || (latestJob?.url === window.location.href ? latestJob : null);
    if (!freshJob) {
      removeTriggerContainer();
      return;
    }

    // Broadcast to background service worker (single storage writer) and open side panel
    if (typeof chrome !== "undefined" && chrome.runtime && chrome.runtime.sendMessage) {
      try {
        chrome.runtime.sendMessage(
          { type: "JOB_EXTRACTED", job: freshJob },
          (response?: { ok?: boolean; opened?: boolean }) => {
            const runtimeErr = chrome.runtime.lastError;
            if (!runtimeErr && response?.opened) {
              setFeedbackState(container, btn, "Opening Canto...", "#14533E");
            } else {
              setFeedbackState(container, btn, "Captured. Open Canto side panel", "#14533E");
            }
          },
        );
      } catch {
        setFeedbackState(container, btn, "Reload page to reconnect Canto", "#14533E");
      }
    } else {
      setFeedbackState(container, btn, "Captured. Open Canto side panel", "#14533E");
    }
  });

  container.appendChild(btn);
  container.appendChild(hideBtn);
  document.body.appendChild(container);
}

// Check for job posting after page load and SPA navigation
function checkAndInject() {
  const currentUrl = window.location.href;
  if (dismissedForUrl && dismissedForUrl === currentUrl) {
    return;
  }
  if (dismissedForUrl && dismissedForUrl !== currentUrl) {
    dismissedForUrl = null;
  }

  const job = scrapeCurrentPage();
  if (job && job.description.length > 200) {
    latestJob = job;
    injectTriggerButton();
  } else {
    latestJob = null;
    removeTriggerContainer();
  }
}

// Initial check with delay for dynamic single-page applications (LinkedIn/Greenhouse)
window.setTimeout(checkAndInject, 1500);
window.setTimeout(checkAndInject, 3500);

// Coalesce SPA URL checks rather than inspecting every DOM mutation synchronously.
let lastUrl = window.location.href;
let urlPollTimer: number | null = null;

function scheduleSpaUrlCheck(delayMs = 450) {
  if (urlPollTimer !== null) return;
  urlPollTimer = window.setTimeout(() => {
    urlPollTimer = null;
    if (window.location.href !== lastUrl) {
      lastUrl = window.location.href;
      latestJob = null;
      removeTriggerContainer();
      if (injectTimer !== null) {
        window.clearTimeout(injectTimer);
      }
      injectTimer = window.setTimeout(() => {
        injectTimer = null;
        checkAndInject();
      }, 600);
    }
  }, delayMs);
}

window.addEventListener("popstate", () => scheduleSpaUrlCheck(100));
window.addEventListener("hashchange", () => scheduleSpaUrlCheck(100));

if (document.body) {
  const observer = new MutationObserver(() => {
    scheduleSpaUrlCheck(450);
  });
  observer.observe(document.body, { childList: true, subtree: true });
}

if (typeof chrome !== "undefined" && chrome.runtime?.onMessage?.addListener) {
  chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
    if (sender?.id && chrome.runtime.id && sender.id !== chrome.runtime.id) return;
    if (!message || typeof message !== "object") return;
    if ((message as { type?: unknown }).type !== "SCAN_FORM_QUESTIONS") return;
    sendResponse(scanApplicationForm());
  });
}
