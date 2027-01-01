import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type KeyboardEvent as ReactKeyboardEvent,
  type MouseEvent as ReactMouseEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";

export interface HoldButtonProps {
  label: string;
  armedLabel?: string;
  doneLabel?: string;
  done?: boolean;
  holdMs?: number;
  describedBy?: string;
  onConfirm: () => void;
  className?: string;
}

/**
 * Re-tokenized hold-to-confirm control inspired by react-bits/Micro/HoldButton.
 * Pointer users hold for `holdMs` (default 1.5s); keyboard users press Enter/Space twice
 * (Escape or blur disarms cleanly).
 */
export function HoldButton({
  label,
  armedLabel = "Press Enter again to confirm",
  doneLabel = "Done",
  done = false,
  holdMs = 1500,
  describedBy,
  onConfirm,
  className,
}: HoldButtonProps) {
  const [holding, setHolding] = useState(false);
  const [keyboardArmed, setKeyboardArmed] = useState(false);
  const timerRef = useRef<number | null>(null);
  const pointerActiveRef = useRef(false);
  const onConfirmRef = useRef(onConfirm);

  useEffect(() => {
    onConfirmRef.current = onConfirm;
  }, [onConfirm]);

  const cancelHold = useCallback((clearPointer = false) => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
    if (clearPointer) {
      pointerActiveRef.current = false;
    }
    setHolding(false);
  }, []);

  useEffect(() => {
    return () => {
      if (timerRef.current !== null) {
        window.clearTimeout(timerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    if (!holding) return;
    const onWindowBlur = () => cancelHold(true);
    window.addEventListener("blur", onWindowBlur);
    return () => window.removeEventListener("blur", onWindowBlur);
  }, [holding, cancelHold]);

  const handlePointerDown = (e: ReactPointerEvent<HTMLButtonElement>) => {
    if (!(e.button === 0 || e.pointerType !== "mouse")) return;
    pointerActiveRef.current = true;
    setKeyboardArmed(false);
    cancelHold(false);
    setHolding(true);
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      pointerActiveRef.current = false;
      setHolding(false);
      onConfirmRef.current();
    }, holdMs);
  };

  const handleKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "Escape" && keyboardArmed) {
      e.preventDefault();
      e.stopPropagation();
      e.nativeEvent.stopImmediatePropagation();
      setKeyboardArmed(false);
      return;
    }
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      if (e.repeat) return;
      if (keyboardArmed) {
        cancelHold(true);
        setKeyboardArmed(false);
        onConfirmRef.current();
      } else {
        cancelHold(true);
        setKeyboardArmed(true);
      }
    }
  };

  const handleClick = (e: ReactMouseEvent<HTMLButtonElement>) => {
    if (pointerActiveRef.current || e.detail !== 0) {
      pointerActiveRef.current = false;
      return;
    }
    if (keyboardArmed) {
      setKeyboardArmed(false);
      onConfirmRef.current();
    } else {
      setKeyboardArmed(true);
    }
  };

  const baseClass =
    "btn btn-sm btn-secondary text-danger hold-confirm-btn select-none min-h-9";

  return (
    <>
      <button
        type="button"
        data-holding={holding ? "true" : undefined}
        onPointerDown={handlePointerDown}
        onPointerUp={() => cancelHold(false)}
        onPointerLeave={() => cancelHold(true)}
        onPointerCancel={() => cancelHold(true)}
        onKeyDown={handleKeyDown}
        onKeyUp={(e) => {
          if (e.key === " ") e.preventDefault();
        }}
        onBlur={() => {
          cancelHold(true);
          setKeyboardArmed(false);
        }}
        onClick={handleClick}
        aria-describedby={describedBy}
        className={className ? `${baseClass} ${className}` : baseClass}
      >
        <span aria-hidden="true" className="hold-confirm-overlay bg-danger/20" />
        <span className="relative z-10">
          {keyboardArmed ? armedLabel : done ? doneLabel : label}
        </span>
      </button>
      <span className="sr-only" aria-live="polite">
        {keyboardArmed ? `${armedLabel}.` : done ? `${doneLabel}.` : ""}
      </span>
    </>
  );
}
