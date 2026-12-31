import type { ComponentProps } from "react";
import { Dialog } from "@base-ui/react/dialog";
import { Switch } from "@base-ui/react/switch";
import { Popover } from "@base-ui/react/popover";
import { Collapsible } from "@base-ui/react/collapsible";

function joinClasses(base: string, extra?: string): string {
  return extra && extra.trim() ? `${base} ${extra}` : base;
}

export function CantoDialogBackdrop({
  className,
  ...props
}: ComponentProps<typeof Dialog.Backdrop>) {
  return (
    <Dialog.Backdrop
      {...props}
      className={
        typeof className === "function"
          ? (state) => joinClasses("base-backdrop", className(state))
          : joinClasses("base-backdrop", className)
      }
    />
  );
}

export function CantoDialogPopup({
  className,
  ...props
}: ComponentProps<typeof Dialog.Popup>) {
  return (
    <Dialog.Popup
      {...props}
      className={
        typeof className === "function"
          ? (state) => joinClasses("base-dialog-popup", className(state))
          : joinClasses("base-dialog-popup", className)
      }
    />
  );
}

export function CantoPopoverPopup({
  className,
  ...props
}: ComponentProps<typeof Popover.Popup>) {
  return (
    <Popover.Popup
      {...props}
      className={
        typeof className === "function"
          ? (state) => joinClasses("base-popover-popup", className(state))
          : joinClasses("base-popover-popup", className)
      }
    />
  );
}

export function CantoSwitch({
  className,
  ...props
}: ComponentProps<typeof Switch.Root>) {
  return (
    <Switch.Root
      {...props}
      className={
        typeof className === "function"
          ? (state) => joinClasses("base-switch-root", className(state))
          : joinClasses("base-switch-root", className)
      }
    >
      <Switch.Thumb className="base-switch-thumb" />
    </Switch.Root>
  );
}

/**
 * Collapsible panel animated via CSS grid-template-rows (`0fr -> 1fr`).
 * Apply vertical padding to children rather than this element so collapsed height reaches 0.
 */
export function CantoCollapsiblePanel({
  className,
  children,
  ...props
}: ComponentProps<typeof Collapsible.Panel>) {
  return (
    <Collapsible.Panel
      {...props}
      className={
        typeof className === "function"
          ? (state) => joinClasses("base-collapsible-panel", className(state))
          : joinClasses("base-collapsible-panel", className)
      }
    >
      <div>{children}</div>
    </Collapsible.Panel>
  );
}
