export interface SpringCheckProps {
  className?: string;
  label?: string;
}

/**
 * Pure SVG + CSS one-shot confirmation check inspired by react-bits/Micro/SpringCheck.
 * Animates once on mount and collapses cleanly under prefers-reduced-motion.
 */
export function SpringCheck({ className, label }: SpringCheckProps) {
  return (
    <svg
      viewBox="0 0 16 16"
      fill="none"
      className={className ? `spring-check ${className}` : "spring-check"}
      aria-hidden={label ? undefined : true}
      role={label ? "img" : undefined}
      aria-label={label}
    >
      <circle
        cx="8"
        cy="8"
        r="6.5"
        stroke="currentColor"
        strokeWidth="1.5"
        className="spring-check-ring"
      />
      <path
        d="M5 8.2L7.1 10.3L11.2 5.9"
        pathLength="1"
        stroke="currentColor"
        strokeWidth="1.7"
        strokeLinecap="round"
        strokeLinejoin="round"
        className="spring-check-tick"
      />
    </svg>
  );
}
