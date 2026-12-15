import { useCallback, useEffect, useRef, useState, type ElementType, type FC, type FocusEvent as ReactFocusEvent } from "react";
import { CheckCircle, Info, Warning, WarningCircle, X } from "@phosphor-icons/react";
import type { Toast, ToastTone } from "../lib/useToasts";

/**
 * Toast stack: the single polite aria-live region for transient feedback.
 * Each toast owns its own interruptible exit transition and auto-dismiss
 * timer that pauses on pointer hover, keyboard focus, or hidden tabs.
 */

interface ToastStackProps {
  toasts: Toast[];
  onDismiss: (id: number) => void;
}

const TONE_META: Record<ToastTone, { icon: ElementType; className: string }> = {
  info: { icon: Info, className: "text-info" },
  success: { icon: CheckCircle, className: "text-ok" },
  warn: { icon: Warning, className: "text-warn" },
  danger: { icon: WarningCircle, className: "text-danger" },
};

export const ToastStack: FC<ToastStackProps> = ({ toasts, onDismiss }) => {
  return (
    <div
      aria-live="polite"
      role="status"
      className="fixed bottom-4 right-4 left-4 sm:left-auto z-[60] flex flex-col items-end gap-2 sm:w-full sm:max-w-sm pointer-events-none"
    >
      {toasts.map((toast) => {
        const meta = TONE_META[toast.tone];
        return (
          <ToastItem
            key={toast.id}
            toast={toast}
            icon={meta.icon}
            iconClass={meta.className}
            onDismiss={onDismiss}
          />
        );
      })}
    </div>
  );
};

const ToastItem: FC<{
  toast: Toast;
  icon: ElementType;
  iconClass: string;
  onDismiss: (id: number) => void;
}> = ({ toast, icon: Icon, iconClass, onDismiss }) => {
  const [leaving, setLeaving] = useState(false);

  const leavingRef = useRef(false);
  const timerRef = useRef<number | null>(null);
  const exitTimerRef = useRef<number | null>(null);
  const remainingRef = useRef<number>(toast.ttlMs ?? 5000);
  const startedAtRef = useRef<number | null>(null);
  const hoveredRef = useRef(false);
  const focusedRef = useRef(false);
  const onDismissRef = useRef(onDismiss);

  useEffect(() => {
    onDismissRef.current = onDismiss;
  }, [onDismiss]);

  const clearAutoTimer = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearTimeout(timerRef.current);
      timerRef.current = null;
    }
  }, []);

  const beginDismiss = useCallback(() => {
    if (leavingRef.current) return;
    leavingRef.current = true;
    clearAutoTimer();
    startedAtRef.current = null;
    setLeaving(true);
    exitTimerRef.current = window.setTimeout(() => {
      exitTimerRef.current = null;
      onDismissRef.current(toast.id);
    }, 180);
  }, [clearAutoTimer, toast.id]);

  const syncTimer = useCallback(() => {
    clearAutoTimer();
    if (
      leavingRef.current ||
      document.hidden ||
      hoveredRef.current ||
      focusedRef.current
    ) {
      if (startedAtRef.current !== null) {
        const elapsed = Date.now() - startedAtRef.current;
        remainingRef.current = Math.max(0, remainingRef.current - elapsed);
        startedAtRef.current = null;
      }
      return;
    }

    const delay = Math.max(0, remainingRef.current);
    if (delay === 0) {
      beginDismiss();
      return;
    }

    startedAtRef.current = Date.now();
    timerRef.current = window.setTimeout(() => {
      timerRef.current = null;
      startedAtRef.current = null;
      remainingRef.current = 0;
      beginDismiss();
    }, delay);
  }, [beginDismiss, clearAutoTimer]);

  useEffect(() => {
    syncTimer();
    document.addEventListener("visibilitychange", syncTimer);
    return () => {
      document.removeEventListener("visibilitychange", syncTimer);
      clearAutoTimer();
    };
  }, [clearAutoTimer, syncTimer]);

  useEffect(() => {
    return () => {
      if (exitTimerRef.current !== null) {
        window.clearTimeout(exitTimerRef.current);
      }
    };
  }, []);

  const handleMouseEnter = () => {
    hoveredRef.current = true;
    syncTimer();
  };

  const handleMouseLeave = () => {
    hoveredRef.current = false;
    syncTimer();
  };

  const handleFocus = () => {
    focusedRef.current = true;
    syncTimer();
  };

  const handleBlur = (e: ReactFocusEvent<HTMLDivElement>) => {
    if (!e.currentTarget.contains(e.relatedTarget as Node | null)) {
      focusedRef.current = false;
      syncTimer();
    }
  };

  return (
    <div
      data-leaving={leaving ? "true" : undefined}
      onMouseEnter={handleMouseEnter}
      onMouseLeave={handleMouseLeave}
      onFocus={handleFocus}
      onBlur={handleBlur}
      className="toast-item pointer-events-auto flex w-full items-start gap-2.5 px-3.5 py-2.5 rounded-md2 bg-raised border border-line-strong shadow-pop"
    >
      <Icon weight="bold" className={`w-4.5 h-4.5 shrink-0 mt-0.5 ${iconClass}`} />
      <p className="flex-1 min-w-0 text-[13px] text-ink leading-relaxed [overflow-wrap:anywhere]">
        {toast.message}
      </p>
      <button
        type="button"
        onClick={beginDismiss}
        aria-label="Dismiss notification"
        className="w-7 h-7 flex items-center justify-center rounded-sm2 text-ink-3 hover:text-ink hover:bg-raised-hover press-scale cursor-pointer shrink-0"
      >
        <X weight="bold" className="w-3.5 h-3.5" />
      </button>
    </div>
  );
};
