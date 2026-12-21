import React from "react";
import { sanitizeUiText } from "../lib/authorship";
import type { CraftHint } from "../types";

export interface CraftChecksPanelProps {
  hints: CraftHint[];
}

export const CraftChecksPanel: React.FC<CraftChecksPanelProps> = ({ hints }) => {
  if (!hints.length) return null;

  return (
    <div className="space-y-3">
      <p className="text-[13px] text-ink-2 leading-relaxed max-w-[65ch]">
        Optional writing and formatting suggestions computed locally from your draft, target job description, and engineering checklist.
      </p>
      <ul className="divide-y divide-line border-t border-line">
        {hints.map((hint, idx) => {
          const excerpt = hint.excerpt ? sanitizeUiText(hint.excerpt) : "";
          return (
            <li key={`${hint.category}-${idx}`} className="py-3 space-y-1">
              <div className="flex flex-wrap items-baseline gap-2">
                <span className="px-2 py-0.5 rounded-sm2 bg-inset border border-line text-[13px] font-medium text-ink-2 shrink-0">
                  {sanitizeUiText(hint.label)}
                </span>
                <span className="flex-1 min-w-[180px] text-[13px] text-ink leading-relaxed [overflow-wrap:anywhere]">
                  {sanitizeUiText(hint.detail)}
                </span>
              </div>
              {excerpt && (
                <p className="text-[13px] text-ink-3 leading-relaxed [overflow-wrap:anywhere]">
                  &ldquo;{excerpt}&rdquo;
                </p>
              )}
            </li>
          );
        })}
      </ul>
    </div>
  );
};
