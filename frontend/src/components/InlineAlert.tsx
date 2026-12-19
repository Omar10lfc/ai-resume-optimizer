import { WarningCircle } from "@phosphor-icons/react";

export interface InlineAlertProps {
  id?: string;
  message: string;
  actionLabel?: string;
  onAction?: () => void;
}

/** Shared inline error alert, with optional action button for view-level recovery. */
export function InlineAlert({ id, message, actionLabel, onAction }: InlineAlertProps) {
  const content = (
    <span className="inline-flex items-start gap-1.5 min-w-0 [overflow-wrap:anywhere]">
      <WarningCircle weight="bold" className="w-4 h-4 shrink-0 mt-0.5" aria-hidden="true" />
      <span>{message}</span>
    </span>
  );
  if (actionLabel && onAction) {
    return (
      <div
        id={id}
        role="alert"
        className="flex flex-wrap items-center justify-between gap-2 px-4 py-3 rounded-md2 bg-danger-tint border border-danger/25 text-[13px] text-danger"
      >
        {content}
        <button type="button" onClick={onAction} className="btn btn-secondary btn-sm min-h-9 shrink-0">
          {actionLabel}
        </button>
      </div>
    );
  }
  return (
    <p
      id={id}
      role="alert"
      className="inline-flex items-start gap-1.5 text-[13px] text-danger leading-snug [overflow-wrap:anywhere]"
    >
      {content}
    </p>
  );
}
