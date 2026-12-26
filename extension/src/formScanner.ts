/**
 * Click-only, read-only form question scanner for supported ATS pages.
 * Reads visible question labels only when triggered by the user from the side panel.
 * Never mutates field state, submits forms, or touches sensitive/anti-bot controls.
 */

import { extractVisibleText, isHiddenElement } from "./sites.ts";

export type AtsFormSite = "Greenhouse" | "Lever" | "Ashby" | "Workday" | "LinkedIn";
export type FormFieldKind = "text" | "select" | "choice";

export interface ScannedFormQuestion {
  id: string;
  label: string;
  fieldKind: FormFieldKind;
  required: boolean;
}

export type FormScanResult =
  | {
      ok: true;
      site: AtsFormSite;
      url: string;
      questions: ScannedFormQuestion[];
    }
  | {
      ok: false;
      reason: "unsupported_page";
      message: string;
    };

const MAX_QUESTIONS = 40;
const MAX_LABEL_CHARS = 240;

const SKIP_INPUT_TYPES = new Set([
  "hidden",
  "submit",
  "button",
  "reset",
  "image",
  "file",
  "password",
  "search",
]);

const SKIP_LABEL_DESCENDANT_TAGS = new Set([
  "INPUT",
  "SELECT",
  "TEXTAREA",
  "OPTION",
  "OPTGROUP",
  "BUTTON",
  "DATALIST",
]);

const ANTI_BOT_RE =
  /\b(?:captcha|recaptcha|hcaptcha|turnstile|bot[-_\s]?check|cf-turnstile)\b/i;

const SENSITIVE_FIELD_RE =
  /\b(?:password|passcode|ssn|social\s+security|tax\s+id|national\s+id|credit\s*card|card\s+number|cvv|cvc|iban|routing\s+number|bank\s+account|cc-(?:number|csc|exp|name|type))\b/i;

function isHost(hostname: string, domain: string): boolean {
  const host = hostname.toLowerCase();
  return host === domain || host.endsWith(`.${domain}`);
}

export function detectAtsFormHost(url: string): AtsFormSite | null {
  let parsed: URL;
  try {
    parsed = new URL(url);
  } catch {
    return null;
  }
  const { hostname, pathname } = parsed;
  if (isHost(hostname, "greenhouse.io")) return "Greenhouse";
  if (isHost(hostname, "jobs.lever.co")) return "Lever";
  if (isHost(hostname, "ashbyhq.com")) return "Ashby";
  if (
    isHost(hostname, "myworkdayjobs.com") ||
    (isHost(hostname, "workday.com") && /\/jobs?(?:\/|$)/i.test(pathname))
  ) {
    return "Workday";
  }
  if (isHost(hostname, "linkedin.com") && /^\/jobs(?:\/|$)/i.test(pathname)) {
    return "LinkedIn";
  }
  return null;
}

function isInvisibleOrControlCode(code: number): boolean {
  if (code < 32 || code === 127) return true;
  if (code >= 0x80 && code <= 0x9f) return true;
  if (code === 0x00ad || code === 0x2060 || code === 0xfeff) return true;
  if (code >= 0x200b && code <= 0x200f) return true;
  if (code >= 0x202a && code <= 0x202e) return true;
  if (code >= 0x2066 && code <= 0x2069) return true;
  if (code >= 0xe0000 && code <= 0xe007f) return true;
  return false;
}

function stripControlChars(raw: string): string {
  let out = "";
  for (const ch of raw) {
    const code = ch.codePointAt(0);
    if (code === undefined) continue;
    if (code === 9 || code === 10 || code === 13) {
      out += " ";
    } else if (!isInvisibleOrControlCode(code)) {
      out += ch;
    }
  }
  return out;
}

/** Extract visible label text while skipping nested form controls and option lists. */
function extractLabelText(elem: Element | null): string {
  if (!elem || isHiddenElement(elem)) return "";
  const children = (elem as { childNodes?: ArrayLike<Node> }).childNodes;
  if (!children) {
    return extractVisibleText(elem);
  }
  let out = "";
  for (let i = 0; i < children.length; i += 1) {
    const child = children[i] as {
      nodeType?: number;
      nodeValue?: string | null;
      textContent?: string | null;
      tagName?: string;
      childNodes?: ArrayLike<Node>;
    };
    if (!child) continue;
    if (child.nodeType === 8) continue;
    if (child.nodeType === 3 || (!child.tagName && !child.childNodes)) {
      out += child.nodeValue ?? child.textContent ?? "";
      continue;
    }
    const tag = (child.tagName || "").toUpperCase();
    if (SKIP_LABEL_DESCENDANT_TAGS.has(tag)) continue;
    const childEl = child as unknown as Element;
    if (isHiddenElement(childEl)) continue;
    if (tag === "BR") {
      out += " ";
      continue;
    }
    out += extractLabelText(childEl);
  }
  return out;
}

export function sanitizeFormLabel(raw: string | null | undefined): string {
  if (!raw) return "";
  const cleaned = stripControlChars(raw)
    .replace(/\s+/g, " ")
    .trim()
    .replace(/\s*\*+\s*$/, "")
    .trim();
  if (cleaned.length <= MAX_LABEL_CHARS) return cleaned;
  return cleaned.slice(0, MAX_LABEL_CHARS).trimEnd();
}

function isNodeOrAncestorHidden(elem: Element | null): boolean {
  let curr: Element | null = elem;
  let guard = 0;
  while (curr && guard < 32) {
    if (isHiddenElement(curr)) return true;
    curr = (curr as { parentElement?: Element | null }).parentElement ?? null;
    guard += 1;
  }
  return false;
}

function findAncestorByTag(elem: Element, tagName: string): Element | null {
  const target = tagName.toUpperCase();
  let curr: Element | null = (elem as { parentElement?: Element | null }).parentElement ?? null;
  let guard = 0;
  while (curr && guard < 32) {
    if ((curr.tagName || "").toUpperCase() === target) return curr;
    curr = (curr as { parentElement?: Element | null }).parentElement ?? null;
    guard += 1;
  }
  return null;
}

function findChildLegend(fieldset: Element): Element | null {
  const children = (fieldset as { childNodes?: ArrayLike<Node> }).childNodes;
  if (!children) return null;
  for (let i = 0; i < children.length; i += 1) {
    const child = children[i] as { tagName?: string } | undefined;
    if (child && (child.tagName || "").toUpperCase() === "LEGEND") {
      return child as unknown as Element;
    }
  }
  return null;
}

function getFieldKind(elem: Element): FormFieldKind {
  const tag = (elem.tagName || "").toUpperCase();
  if (tag === "SELECT") return "select";
  if (tag === "INPUT") {
    const type = ((elem as { type?: string }).type || elem.getAttribute?.("type") || "").toLowerCase();
    if (type === "radio" || type === "checkbox") return "choice";
  }
  return "text";
}

function resolveRawLabel(
  elem: Element,
  fieldKind: FormFieldKind,
  labelByFor: Map<string, Element>,
): string {
  // For radio/checkbox groups inside a fieldset, prefer the shared legend question.
  if (fieldKind === "choice") {
    const fieldset = findAncestorByTag(elem, "FIELDSET");
    const legend = fieldset ? findChildLegend(fieldset) : null;
    if (legend && !isNodeOrAncestorHidden(legend)) {
      const legendText = extractLabelText(legend);
      if (legendText.trim()) return legendText;
    }
  }

  const ariaLabel = elem.getAttribute?.("aria-label");
  if (ariaLabel && ariaLabel.trim()) return ariaLabel;

  const labelledBy = elem.getAttribute?.("aria-labelledby");
  if (labelledBy && labelledBy.trim() && typeof document.getElementById === "function") {
    const parts: string[] = [];
    for (const id of labelledBy.trim().split(/\s+/)) {
      const ref = document.getElementById(id);
      if (ref && !isNodeOrAncestorHidden(ref)) {
        const text = extractLabelText(ref).trim();
        if (text) parts.push(text);
      }
    }
    if (parts.length > 0) return parts.join(" ");
  }

  const elemId = elem.getAttribute?.("id") || (elem as { id?: string }).id || "";
  if (elemId) {
    const forLabel = labelByFor.get(elemId);
    if (forLabel && !isNodeOrAncestorHidden(forLabel)) {
      const text = extractLabelText(forLabel);
      if (text.trim()) return text;
    }
  }

  const wrappingLabel = findAncestorByTag(elem, "LABEL");
  if (wrappingLabel && !isNodeOrAncestorHidden(wrappingLabel)) {
    const text = extractLabelText(wrappingLabel);
    if (text.trim()) return text;
  }

  const placeholder = elem.getAttribute?.("placeholder");
  if (placeholder && placeholder.trim()) return placeholder;

  return "";
}

function isSensitiveOrBotField(elem: Element, label: string): boolean {
  const haystack = stripControlChars([
    elem.getAttribute?.("name") || "",
    elem.getAttribute?.("id") || "",
    elem.getAttribute?.("autocomplete") || "",
    elem.getAttribute?.("aria-label") || "",
    label,
  ].join(" "));
  return ANTI_BOT_RE.test(haystack) || SENSITIVE_FIELD_RE.test(haystack);
}

function isRequiredField(elem: Element, rawLabel: string): boolean {
  if ((elem as { required?: unknown }).required === true) return true;
  if (elem.hasAttribute?.("required")) return true;
  const ariaReq = elem.getAttribute?.("aria-required");
  if (ariaReq && ariaReq.trim().toLowerCase() === "true") return true;
  return /\*\s*$/.test(stripControlChars(rawLabel).trim());
}

export function scanApplicationForm(): FormScanResult {
  const url = typeof window !== "undefined" ? window.location.href : "";
  const site = detectAtsFormHost(url);
  if (!site) {
    return {
      ok: false,
      reason: "unsupported_page",
      message:
        "Open a Greenhouse, Lever, Ashby, Workday, or LinkedIn application page to scan form questions.",
    };
  }

  const labelByFor = new Map<string, Element>();
  const labels = document.querySelectorAll?.("label") ?? [];
  for (let i = 0; i < labels.length; i += 1) {
    const lbl = labels[i];
    const htmlFor = lbl.getAttribute?.("for");
    if (htmlFor && !labelByFor.has(htmlFor)) {
      labelByFor.set(htmlFor, lbl);
    }
  }

  const controls = document.querySelectorAll?.("input, textarea, select") ?? [];
  const questions: ScannedFormQuestion[] = [];
  const seen = new Map<string, ScannedFormQuestion>();

  for (let i = 0; i < controls.length; i += 1) {
    const elem = controls[i];
    if (isNodeOrAncestorHidden(elem)) continue;

    const tag = (elem.tagName || "").toUpperCase();
    if (tag === "INPUT") {
      const inputType = (
        elem.getAttribute?.("type") ||
        (elem as { type?: string }).type ||
        "text"
      ).toLowerCase();
      if (SKIP_INPUT_TYPES.has(inputType)) continue;
    }

    const fieldKind = getFieldKind(elem);
    const rawLabel = resolveRawLabel(elem, fieldKind, labelByFor);
    const label = sanitizeFormLabel(rawLabel);
    if (!label) continue;
    if (isSensitiveOrBotField(elem, label)) continue;

    const required = isRequiredField(elem, rawLabel);
    const key = label.toLowerCase();
    const existing = seen.get(key);
    if (existing) {
      if (required) existing.required = true;
      continue;
    }

    if (questions.length >= MAX_QUESTIONS) break;
    const item: ScannedFormQuestion = {
      id: `q-${questions.length + 1}`,
      label,
      fieldKind,
      required,
    };
    seen.set(key, item);
    questions.push(item);
  }

  return {
    ok: true,
    site,
    url,
    questions,
  };
}
