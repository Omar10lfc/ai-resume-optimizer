import { useRef, type ElementType, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { Popover } from "@base-ui/react/popover";
import { Check, Monitor, Moon, Sun } from "@phosphor-icons/react";
import { CantoPopoverPopup } from "./ui/CantoPrimitives";
import type { ThemePref } from "../lib/theme";

const THEME_OPTIONS: ReadonlyArray<{ pref: ThemePref; icon: ElementType; label: string }> = [
  { pref: "system", icon: Monitor, label: "System" },
  { pref: "light", icon: Sun, label: "Light" },
  { pref: "dark", icon: Moon, label: "Dark" },
];

export type ThemeInitialFocus = "first" | "last" | "selected";

export interface ThemeMenuPopoverProps {
  open: boolean;
  onOpenChange: (open: boolean) => void;
  pref: ThemePref;
  onSelectPref: (pref: ThemePref) => void;
  initialFocusTarget?: ThemeInitialFocus;
  onRequestFocusTarget?: (target: ThemeInitialFocus) => void;
}

export function ThemeMenuPopover({
  open,
  onOpenChange,
  pref,
  onSelectPref,
  initialFocusTarget = "selected",
  onRequestFocusTarget,
}: ThemeMenuPopoverProps) {
  const themeItemRefs = useRef<Array<HTMLButtonElement | null>>([]);

  const handleTriggerKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      onRequestFocusTarget?.("first");
      onOpenChange(true);
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      onRequestFocusTarget?.("last");
      onOpenChange(true);
    }
  };

  const handleThemeItemKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>, index: number) => {
    if (e.key === "ArrowDown" || e.key === "ArrowRight") {
      e.preventDefault();
      themeItemRefs.current[(index + 1) % THEME_OPTIONS.length]?.focus();
    } else if (e.key === "ArrowUp" || e.key === "ArrowLeft") {
      e.preventDefault();
      themeItemRefs.current[(index - 1 + THEME_OPTIONS.length) % THEME_OPTIONS.length]?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      themeItemRefs.current[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      themeItemRefs.current[THEME_OPTIONS.length - 1]?.focus();
    }
  };

  const resolveInitialFocus = () => {
    if (initialFocusTarget === "first") return themeItemRefs.current[0];
    if (initialFocusTarget === "last") {
      return themeItemRefs.current[THEME_OPTIONS.length - 1];
    }
    const idx = THEME_OPTIONS.findIndex((opt) => opt.pref === pref);
    return themeItemRefs.current[idx >= 0 ? idx : 0];
  };

  const ActiveThemeIcon =
    THEME_OPTIONS.find((opt) => opt.pref === pref)?.icon ?? Monitor;

  return (
    <Popover.Root open={open} onOpenChange={onOpenChange}>
      <Popover.Trigger
        id="theme-menu-trigger"
        aria-label={`Color theme (${pref})`}
        title="Color theme"
        onKeyDown={handleTriggerKeyDown}
        className="w-8 h-8 md:w-9 md:h-9 flex items-center justify-center rounded-md2 border border-line bg-inset text-ink-2 hover:text-ink hover:border-line-strong press-scale cursor-pointer"
      >
        <ActiveThemeIcon weight="regular" className="w-4 h-4" />
      </Popover.Trigger>

      <Popover.Portal>
        <Popover.Positioner align="end" sideOffset={8} collisionPadding={8} className="z-[80]">
          <CantoPopoverPopup
            aria-label="Color theme"
            initialFocus={resolveInitialFocus}
            className="w-40 p-1 rounded-md2 border-line-strong"
          >
            <div role="radiogroup" aria-label="Color theme">
              {THEME_OPTIONS.map(({ pref: optionPref, icon: Icon, label }, index) => {
                const isChecked = pref === optionPref;
                return (
                  <button
                    key={optionPref}
                    ref={(el) => {
                      themeItemRefs.current[index] = el;
                    }}
                    type="button"
                    role="radio"
                    aria-checked={isChecked}
                    tabIndex={isChecked ? 0 : -1}
                    onClick={() => {
                      onSelectPref(optionPref);
                      onOpenChange(false);
                    }}
                    onKeyDown={(e) => handleThemeItemKeyDown(e, index)}
                    className={`w-full min-h-9 px-2.5 py-1.5 rounded-sm2 flex items-center gap-2 text-[13px] font-medium text-left press-scale cursor-pointer ${
                      isChecked
                        ? "bg-accent-tint text-accent"
                        : "text-ink-2 hover:text-ink hover:bg-raised-hover"
                    }`}
                  >
                    <Icon
                      weight={isChecked ? "bold" : "regular"}
                      className="w-4 h-4 shrink-0"
                    />
                    <span className="flex-1">{label}</span>
                    {isChecked && (
                      <Check weight="bold" className="w-3.5 h-3.5 shrink-0" aria-hidden="true" />
                    )}
                  </button>
                );
              })}
            </div>
          </CantoPopoverPopup>
        </Popover.Positioner>
      </Popover.Portal>
    </Popover.Root>
  );
}
