export interface CantoMarkProps {
  size?: number;
  optical?: "auto" | "16" | "standard";
  className?: string;
}

/**
 * Canonical Canto Icon 1C (Sprout Ribbon) mark.
 * Automatically switches to thicker 16px optical geometry at small sizes.
 */
export function CantoMark({
  size = 24,
  optical = "auto",
  className = "",
}: CantoMarkProps) {
  const useOptical16 = optical === "16" || (optical === "auto" && size <= 18);
  const strokeWidth = useOptical16 ? 5.0 : 3.8;
  const dotRadius = useOptical16 ? 4.5 : 3.8;

  return (
    <svg
      width={size}
      height={size}
      viewBox="0 0 64 64"
      fill="none"
      aria-hidden="true"
      className={className ? `shrink-0 ${className}` : "shrink-0"}
    >
      <path
        d="M16 25C16 13.5 24.5 6 38.5 6C44.5 6 48 8.8 48 13.5V56.8C48 58.25 46.32 59.05 45.2 58.13L32 47.4L18.8 58.13C17.68 59.05 16 58.25 16 56.8V25Z"
        fill="var(--accent-fill, #1B6B50)"
      />
      <path
        d="M39.5 14.5C29.5 16.5 24 23.2 24 32.2C24 36.8 26.8 39.8 31.5 39.8C35.2 39.8 38.2 37.7 39.5 34.8"
        stroke="var(--surface, #FFFFFF)"
        strokeWidth={strokeWidth}
        strokeLinecap="round"
        fill="none"
      />
      <circle
        cx="38.5"
        cy="25.5"
        r={dotRadius}
        fill="var(--gold-mark, #B4691E)"
      />
    </svg>
  );
}
