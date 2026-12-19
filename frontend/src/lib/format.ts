const INT_FORMATTER = new Intl.NumberFormat();
const EN_PLURAL = new Intl.PluralRules("en");
const DATE_TIME_FORMATTER = new Intl.DateTimeFormat(undefined, {
  dateStyle: "medium",
  timeStyle: "short",
});

/** Locale-formatted integer or em-dash for null / non-finite numbers. */
export function formatInt(n: number | null | undefined): string {
  if (n === null || n === undefined || !Number.isFinite(n)) return "—";
  return INT_FORMATTER.format(Math.round(n));
}

/** Count + English plural noun using Intl.PluralRules and grouped digits. */
export function plural(
  count: number,
  singular: string,
  pluralForm = `${singular}s`,
): string {
  if (!Number.isFinite(count)) return `— ${pluralForm}`;
  const rounded = Math.trunc(count);
  const category = EN_PLURAL.select(Math.abs(rounded));
  const noun = category === "one" ? singular : pluralForm;
  return `${INT_FORMATTER.format(rounded)} ${noun}`;
}

/** Auto-scaled B / KB / MB byte size readout. */
export function formatBytes(bytes: number): string {
  if (!Number.isFinite(bytes) || bytes < 0) return "—";
  if (bytes < 1024) return `${INT_FORMATTER.format(Math.round(bytes))} B`;
  if (bytes < 1024 * 1024) {
    return `${INT_FORMATTER.format(Math.round(bytes / 1024))} KB`;
  }
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

/** Integer percent clamped strictly into [0, 100], or null when missing/NaN. */
export function clampPercent(n: number | null | undefined): number | null {
  if (n === null || n === undefined || !Number.isFinite(n)) return null;
  return Math.min(100, Math.max(0, Math.round(n)));
}

/** Preserves start and trailing filename suffix/extension when truncating. */
export function middleTruncate(value: string, maxLen = 44): string {
  if (!value || value.length <= maxLen || maxLen < 8) return value;
  const keepEnd = Math.min(maxLen - 2, Math.max(4, Math.floor((maxLen - 1) * 0.42)));
  const keepStart = maxLen - 1 - keepEnd;
  return `${value.slice(0, keepStart)}…${value.slice(value.length - keepEnd)}`;
}

/** Checks whether a unix timestamp in seconds is finite and within JS Date range. */
export function isValidTimestamp(
  unixSeconds: number | null | undefined,
): unixSeconds is number {
  return (
    typeof unixSeconds === "number" &&
    Number.isFinite(unixSeconds) &&
    unixSeconds > 86400 &&
    unixSeconds <= 8.64e12
  );
}

/** Formats unix seconds into a localized date/time, guarding 0/epoch/NaN/out-of-range. */
export function formatTimestamp(unixSeconds: number | null | undefined): string {
  if (!isValidTimestamp(unixSeconds)) {
    return "—";
  }
  const d = new Date(unixSeconds * 1000);
  if (Number.isNaN(d.getTime())) return "—";
  return DATE_TIME_FORMATTER.format(d);
}
