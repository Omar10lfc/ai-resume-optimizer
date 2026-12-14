/**
 * Unified local persistence across Chrome Extension (`chrome.storage.local`)
 * and Web SPA (`localStorage`). Never throws when storage is restricted.
 */

export function isExtension(): boolean {
  return typeof chrome !== "undefined" && !!chrome.storage?.local;
}

/** Synchronous web-only read for initial React state (no-op in extension mode). */
export function readWebValue(webKey: string): string {
  try {
    if (isExtension()) return "";
    return localStorage.getItem(webKey) || "";
  } catch {
    return "";
  }
}

export async function writeStorageValue(
  extKey: string,
  webKey: string,
  value: string,
): Promise<void> {
  try {
    if (isExtension()) {
      await chrome.storage.local.set({ [extKey]: value });
    } else {
      localStorage.setItem(webKey, value);
    }
  } catch {
    // storage unavailable or quota exceeded
  }
}

export async function removeStorageValues(
  extKeys: string[],
  webKeys: string[],
): Promise<void> {
  try {
    if (isExtension()) {
      await chrome.storage.local.remove(extKeys);
    } else {
      for (const key of webKeys) {
        localStorage.removeItem(key);
      }
    }
  } catch {
    // ignore
  }
}

function hasSessionExtensionStorage(): boolean {
  return typeof chrome !== "undefined" && !!chrome.storage?.session;
}

/** Read a session-scoped string from `chrome.storage.session` or `sessionStorage`. */
export async function readSessionValue(key: string): Promise<string> {
  try {
    if (hasSessionExtensionStorage()) {
      const data = (await chrome.storage.session.get([key])) as Record<string, unknown>;
      return typeof data?.[key] === "string" ? data[key] : "";
    }
    const val = globalThis.sessionStorage?.getItem(key);
    return typeof val === "string" ? val : "";
  } catch {
    return "";
  }
}

/** Persist a session-scoped string into `chrome.storage.session` or `sessionStorage`. */
export async function writeSessionValue(key: string, value: string): Promise<void> {
  try {
    if (hasSessionExtensionStorage()) {
      await chrome.storage.session.set({ [key]: value });
    } else {
      globalThis.sessionStorage?.setItem(key, value);
    }
  } catch {
    // session storage unavailable or quota exceeded
  }
}

/** Remove a session-scoped key from `chrome.storage.session` or `sessionStorage`. */
export async function removeSessionValue(key: string): Promise<void> {
  try {
    if (hasSessionExtensionStorage()) {
      await chrome.storage.session.remove([key]);
    } else {
      globalThis.sessionStorage?.removeItem(key);
    }
  } catch {
    // ignore
  }
}
