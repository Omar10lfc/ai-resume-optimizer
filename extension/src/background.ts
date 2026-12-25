/**
 * Background Service Worker (Manifest V3)
 * Manages the Side Panel lifecycle, cross-tab messaging, and storage synchronization.
 */

// Configure side panel to open when clicking the toolbar action icon
chrome.runtime.onInstalled.addListener(() => {
  if (chrome.sidePanel && chrome.sidePanel.setPanelBehavior) {
    chrome.sidePanel
      .setPanelBehavior({ openPanelOnActionClick: true })
      .catch((err) => console.warn("[Background] Failed to set side panel behavior:", err));
  }

  // Set default settings if not already present
  chrome.storage.local.get(["backendUrl"], (data) => {
    const readErr = chrome.runtime.lastError;
    if (readErr) {
      console.warn("[Background] Failed to read default settings:", readErr.message);
      return;
    }
    if (!data?.backendUrl) {
      chrome.storage.local.set({
        backendUrl: "http://localhost:8000",
      });
    }
  });

  console.log("[Background] Canto extension installed.");
});

// Fallback: if setPanelBehavior failed to stick (or a future Chrome change),
// a plain action click must still open the panel. When openPanelOnActionClick
// is active, Chrome never dispatches onClicked, so this is dormant insurance.
chrome.action?.onClicked?.addListener((tab) => {
  if (!chrome.sidePanel?.open) return;
  const target = tab?.windowId != null
    ? { windowId: tab.windowId }
    : tab?.id != null ? { tabId: tab.id } : undefined;
  if (!target) return;
  chrome.sidePanel.open(target).catch((err) =>
    console.warn("[Background] Could not open side panel on action click:", err));
});

// Relay messages between content script and side panel
const UNSUPPORTED_SCAN_RESPONSE = {
  ok: false as const,
  reason: "unsupported_page" as const,
  message:
    "Open a Greenhouse, Lever, Ashby, Workday, or LinkedIn application page to scan form questions.",
};

chrome.runtime.onMessage.addListener((message, sender, sendResponse) => {
  if (sender.id && chrome.runtime.id && sender.id !== chrome.runtime.id) return;
  if (!message || typeof message !== "object") return;
  const payload = message as { type?: unknown; job?: unknown };

  if (payload.type === "REQUEST_FORM_SCAN") {
    if (!chrome.tabs?.query || !chrome.tabs?.sendMessage) {
      sendResponse(UNSUPPORTED_SCAN_RESPONSE);
      return;
    }
    try {
      chrome.tabs.query({ active: true, currentWindow: true }, (tabs) => {
        const queryErr = chrome.runtime.lastError;
        const tabId = tabs?.[0]?.id;
        if (queryErr || typeof tabId !== "number") {
          sendResponse(UNSUPPORTED_SCAN_RESPONSE);
          return;
        }
        try {
          chrome.tabs.sendMessage(tabId, { type: "SCAN_FORM_QUESTIONS" }, (response) => {
            const sendErr = chrome.runtime.lastError;
            if (
              sendErr ||
              !response ||
              typeof response !== "object" ||
              typeof (response as { ok?: unknown }).ok !== "boolean"
            ) {
              sendResponse(UNSUPPORTED_SCAN_RESPONSE);
              return;
            }
            sendResponse(response);
          });
        } catch {
          sendResponse(UNSUPPORTED_SCAN_RESPONSE);
        }
      });
    } catch {
      sendResponse(UNSUPPORTED_SCAN_RESPONSE);
      return;
    }
    return true;
  }

  if (
    payload.type !== "JOB_EXTRACTED" ||
    typeof payload.job !== "object" ||
    payload.job === null ||
    Array.isArray(payload.job) ||
    typeof (payload.job as { description?: unknown }).description !== "string"
  ) {
    return;
  }
  const job = payload.job;

  // Open side panel immediately on the incoming message turn so Chrome
  // preserves the user-gesture context from the page button click.
  let opened = false;
  const openPromise =
    sender.tab?.id && chrome.sidePanel?.open
      ? chrome.sidePanel
          .open({ tabId: sender.tab.id })
          .then(() => {
            opened = true;
          })
          .catch((err) => {
            console.warn("[Background] Could not open side panel programmatically:", err);
          })
      : Promise.resolve();

  // 1. Cache the most recently scraped job
  chrome.storage.local.set({ pendingScrapedJob: job }, () => {
    const storageErr = chrome.runtime.lastError;
    if (storageErr) {
      console.warn("[Background] Failed to persist scraped job:", storageErr.message);
      void openPromise.then(() => {
        sendResponse({ ok: false, opened });
      });
      return;
    }

    // 2. Notify any already-open side panel
    chrome.runtime.sendMessage({
      type: "JOB_DETECTED",
      job,
    }).catch(() => {
      // Ignored if side panel is not yet open
    });

    void openPromise.then(() => {
      sendResponse({ ok: true, opened });
    });
  });

  return true;
});

