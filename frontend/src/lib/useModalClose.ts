import { useCallback, useEffect, useRef, useState } from "react";

const MODAL_EXIT_MS = 160;

/**
 * Coordinates the 160ms exit transition before calling `onClose`.
 * Prevents duplicate triggers and clears pending timers on unmount.
 */
export function useModalClose(
  onClose: () => void,
  beforeClose?: () => void,
): { leaving: boolean; requestClose: () => void } {
  const [leaving, setLeaving] = useState(false);
  const leavingRef = useRef(false);
  const unmountedRef = useRef(false);
  const closeTimerRef = useRef<number | null>(null);
  const onCloseRef = useRef(onClose);
  const beforeCloseRef = useRef(beforeClose);

  useEffect(() => {
    onCloseRef.current = onClose;
  }, [onClose]);

  useEffect(() => {
    beforeCloseRef.current = beforeClose;
  }, [beforeClose]);

  useEffect(() => {
    unmountedRef.current = false;
    return () => {
      unmountedRef.current = true;
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
      }
    };
  }, []);

  const requestClose = useCallback(() => {
    if (leavingRef.current) return;
    leavingRef.current = true;
    setLeaving(true);
    beforeCloseRef.current?.();
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closeTimerRef.current = null;
      if (!unmountedRef.current) {
        onCloseRef.current();
      }
    }, MODAL_EXIT_MS);
  }, []);

  return { leaving, requestClose };
}
