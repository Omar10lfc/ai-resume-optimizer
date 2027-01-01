import { useState } from "react";
import { Eye, EyeSlash } from "@phosphor-icons/react";

export interface KeyRevealProps {
  id: string;
  value: string;
  onChange: (value: string) => void;
  placeholder?: string;
  ariaDescribedBy?: string;
  revealLabel?: string;
  hideLabel?: string;
  className?: string;
}

/**
 * Re-tokenized masked credential field inspired by react-bits/Micro/KeyReveal.
 * Keeps BYOK keys and passphrases masked by default with an accessible show/hide toggle.
 */
export function KeyReveal({
  id,
  value,
  onChange,
  placeholder,
  ariaDescribedBy,
  revealLabel = "Show API key",
  hideLabel = "Hide API key",
  className,
}: KeyRevealProps) {
  const [revealed, setRevealed] = useState(false);

  return (
    <div className="relative">
      <input
        id={id}
        type={revealed ? "text" : "password"}
        autoComplete="off"
        spellCheck={false}
        aria-describedby={ariaDescribedBy}
        value={value}
        onChange={(e) => onChange(e.target.value)}
        placeholder={placeholder}
        className={className ? `input input-sm pr-10 ${className}` : "input input-sm pr-10"}
      />
      <button
        type="button"
        aria-label={revealed ? hideLabel : revealLabel}
        aria-pressed={revealed}
        aria-controls={id}
        onClick={() => setRevealed((prev) => !prev)}
        className="absolute right-1 top-1/2 -translate-y-1/2 min-h-8 min-w-8 inline-flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover cursor-pointer"
      >
        {revealed ? (
          <EyeSlash weight="regular" className="w-4 h-4" aria-hidden="true" />
        ) : (
          <Eye weight="regular" className="w-4 h-4" aria-hidden="true" />
        )}
      </button>
    </div>
  );
}
