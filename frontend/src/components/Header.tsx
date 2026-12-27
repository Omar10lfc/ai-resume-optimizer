import { useCallback, useEffect, useRef, useState, type ElementType, type FC, type KeyboardEvent as ReactKeyboardEvent, type MouseEvent as ReactMouseEvent } from "react";
import { ArrowClockwise, Check, Gear, Monitor, Moon, Sun } from "@phosphor-icons/react";
import { CantoMark } from "./CantoMark";
import { useTheme, type ThemePref } from "../lib/theme";
import type { WorkspaceSpace } from "../types";

export interface HeaderProps {
  activeSpace?: WorkspaceSpace;
  onSelectSpace?: (space: WorkspaceSpace) => void;
  onReset?: () => void;
  onOpenSettings?: () => void;
  isProcessing: boolean;
  journeyCount?: number;
  vaultCount?: number;
}

const SPACES: ReadonlyArray<{ id: WorkspaceSpace; label: string }> = [
  { id: "craft", label: "Craft" },
  { id: "journey", label: "Journey" },
  { id: "vault", label: "Vault" },
];

const THEME_OPTIONS: ReadonlyArray<{ pref: ThemePref; icon: ElementType; label: string }> = [
  { pref: "system", icon: Monitor, label: "System" },
  { pref: "light", icon: Sun, label: "Light" },
  { pref: "dark", icon: Moon, label: "Dark" },
];

export const Header: FC<HeaderProps> = ({
  activeSpace = "craft",
  onSelectSpace,
  onReset,
  onOpenSettings,
  isProcessing,
  journeyCount,
  vaultCount,
}) => {
  const { pref, resolved, setPref } = useTheme();
  const [transitionMode, setTransitionMode] = useState<"pointer" | "keyboard">("pointer");
  const [themeOpen, setThemeOpen] = useState(false);
  const [themeClosing, setThemeClosing] = useState(false);

  const tabRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const themeTriggerRef = useRef<HTMLButtonElement>(null);
  const themeMenuRef = useRef<HTMLDivElement>(null);
  const themeItemRefs = useRef<Array<HTMLButtonElement | null>>([]);
  const closeTimerRef = useRef<number | null>(null);
  const closingRef = useRef(false);
  const pendingFocusModeRef = useRef<"selected" | "first" | "last" | null>(null);

  useEffect(() => {
    return () => {
      if (closeTimerRef.current !== null) {
        window.clearTimeout(closeTimerRef.current);
      }
    };
  }, []);

  const selectSpace = (next: WorkspaceSpace, mode: "pointer" | "keyboard") => {
    setTransitionMode(mode);
    onSelectSpace?.(next);
  };

  const handleTabKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>, index: number) => {
    let nextIndex: number | null = null;
    if (e.key === "ArrowRight") {
      nextIndex = (index + 1) % SPACES.length;
    } else if (e.key === "ArrowLeft") {
      nextIndex = (index - 1 + SPACES.length) % SPACES.length;
    } else if (e.key === "Home") {
      nextIndex = 0;
    } else if (e.key === "End") {
      nextIndex = SPACES.length - 1;
    }
    if (nextIndex === null) return;

    e.preventDefault();
    const target = SPACES[nextIndex].id;
    selectSpace(target, "keyboard");
    tabRefs.current[nextIndex]?.focus();
  };

  const openThemeMenu = (focusTarget: "selected" | "first" | "last" | null = null) => {
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
      closeTimerRef.current = null;
    }
    closingRef.current = false;
    pendingFocusModeRef.current = focusTarget;
    setThemeClosing(false);
    setThemeOpen(true);
  };

  const startCloseThemeMenu = useCallback((restoreFocus: boolean) => {
    if (closingRef.current) return;
    closingRef.current = true;
    setThemeClosing(true);
    if (restoreFocus) {
      themeTriggerRef.current?.focus();
    }
    if (closeTimerRef.current !== null) {
      window.clearTimeout(closeTimerRef.current);
    }
    closeTimerRef.current = window.setTimeout(() => {
      closingRef.current = false;
      setThemeOpen(false);
      setThemeClosing(false);
      closeTimerRef.current = null;
    }, 160);
  }, []);

  useEffect(() => {
    if (!themeOpen || themeClosing) return;
    const focusMode = pendingFocusModeRef.current;
    pendingFocusModeRef.current = null;
    if (!focusMode) return;

    let targetIndex = 0;
    if (focusMode === "last") {
      targetIndex = THEME_OPTIONS.length - 1;
    } else if (focusMode === "selected") {
      const idx = THEME_OPTIONS.findIndex((opt) => opt.pref === pref);
      targetIndex = idx >= 0 ? idx : 0;
    }
    themeItemRefs.current[targetIndex]?.focus();
  }, [themeOpen, themeClosing, pref]);

  useEffect(() => {
    if (!themeOpen) return;
    const onKeyDown = (e: KeyboardEvent) => {
      if (e.key === "Escape") {
        e.preventDefault();
        startCloseThemeMenu(true);
      }
    };
    const onPointerDown = (e: PointerEvent) => {
      const target = e.target as Node | null;
      if (!target) return;
      if (
        themeMenuRef.current?.contains(target) ||
        themeTriggerRef.current?.contains(target)
      ) {
        return;
      }
      startCloseThemeMenu(false);
    };
    document.addEventListener("keydown", onKeyDown);
    document.addEventListener("pointerdown", onPointerDown);
    return () => {
      document.removeEventListener("keydown", onKeyDown);
      document.removeEventListener("pointerdown", onPointerDown);
    };
  }, [themeOpen, startCloseThemeMenu]);

  const handleThemeTriggerClick = (e: ReactMouseEvent<HTMLButtonElement>) => {
    if (themeOpen && !themeClosing) {
      startCloseThemeMenu(false);
      return;
    }
    openThemeMenu(e.detail === 0 ? "selected" : null);
  };

  const handleThemeTriggerKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      if (!themeOpen || themeClosing) {
        openThemeMenu("first");
      } else {
        themeItemRefs.current[0]?.focus();
      }
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      if (!themeOpen || themeClosing) {
        openThemeMenu("last");
      } else {
        themeItemRefs.current[THEME_OPTIONS.length - 1]?.focus();
      }
    }
  };

  const handleThemeMenuKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>, index: number) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      themeItemRefs.current[(index + 1) % THEME_OPTIONS.length]?.focus();
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      themeItemRefs.current[(index - 1 + THEME_OPTIONS.length) % THEME_OPTIONS.length]?.focus();
    } else if (e.key === "Home") {
      e.preventDefault();
      themeItemRefs.current[0]?.focus();
    } else if (e.key === "End") {
      e.preventDefault();
      themeItemRefs.current[THEME_OPTIONS.length - 1]?.focus();
    } else if (e.key === "Tab") {
      startCloseThemeMenu(false);
    }
  };

  const activeIndex = Math.max(
    0,
    SPACES.findIndex((space) => space.id === activeSpace),
  );
  const ActiveThemeIcon =
    THEME_OPTIONS.find((opt) => opt.pref === pref)?.icon ?? Monitor;

  const countForSpace = (id: WorkspaceSpace): number | undefined => {
    if (id === "journey" && typeof journeyCount === "number" && journeyCount > 0) {
      return journeyCount;
    }
    if (id === "vault" && typeof vaultCount === "number" && vaultCount > 0) {
      return vaultCount;
    }
    return undefined;
  };

  return (
    <header className="w-full border-b border-line bg-surface/85 backdrop-blur-md sticky top-0 z-40">
      <div className="max-w-5xl mx-auto w-full px-3 sm:px-6 min-h-12 md:min-h-14 py-1.5 md:py-2 flex flex-wrap md:flex-nowrap items-center justify-between gap-1.5 md:gap-3">
        {/* Brand lockup */}
        <div className="flex items-center gap-2 min-w-0 shrink-0 order-1 md:flex-1">
          <CantoMark size={22} />
          <span className="canto-wordmark">Canto</span>
        </div>

        {/* 3-segment workspace navigation */}
        <div className="w-full md:w-auto md:min-w-[276px] order-3 md:order-2">
          <div
            role="tablist"
            aria-label="Workspace spaces"
            className="relative grid grid-cols-3 p-0.5 md:p-1 rounded-md2 bg-inset border border-line"
          >
            <div aria-hidden="true" className="pointer-events-none absolute inset-0.5 md:inset-1">
              <div
                className={`h-full w-1/3 rounded-sm2 bg-raised shadow-card border border-line/60 ${
                  transitionMode === "pointer"
                    ? "transition-transform duration-[200ms] ease-[var(--ease-in-out)] motion-reduce:transition-none"
                    : "transition-none"
                }`}
                style={{ transform: `translateX(${activeIndex * 100}%)` }}
              />
            </div>

            {SPACES.map((space, index) => {
              const isActive = space.id === activeSpace;
              const count = countForSpace(space.id);
              return (
                <button
                  key={space.id}
                  id={`space-tab-${space.id}`}
                  ref={(el) => {
                    tabRefs.current[index] = el;
                  }}
                  type="button"
                  role="tab"
                  aria-selected={isActive}
                  aria-controls="workspace-tabpanel"
                  tabIndex={isActive ? 0 : -1}
                  onClick={() => selectSpace(space.id, "pointer")}
                  onKeyDown={(e) => handleTabKeyDown(e, index)}
                  className={`relative z-10 min-h-8 md:min-h-9 px-2 sm:px-3.5 inline-flex items-center justify-center gap-1.5 rounded-sm2 text-[12.5px] sm:text-[13px] font-medium whitespace-nowrap transition-colors duration-150 motion-reduce:transition-none cursor-pointer ${
                    isActive ? "text-ink" : "text-ink-2 hover:text-ink"
                  }`}
                >
                  <span>{space.label}</span>
                  {count !== undefined && (
                    <span className="font-sans tabular-nums text-xs text-ink-3">
                      {count}
                    </span>
                  )}
                </button>
              );
            })}
          </div>
        </div>

        {/* Utility controls: theme popover, settings, optional reset */}
        <div className="flex items-center justify-end gap-1.5 shrink-0 order-2 md:order-3 md:flex-1">
          <div className="relative">
            <button
              ref={themeTriggerRef}
              id="theme-menu-trigger"
              type="button"
              onClick={handleThemeTriggerClick}
              onKeyDown={handleThemeTriggerKeyDown}
              aria-haspopup="menu"
              aria-expanded={themeOpen && !themeClosing}
              aria-label={`Color theme (${pref})`}
              title="Color theme"
              className="w-8 h-8 md:w-9 md:h-9 flex items-center justify-center rounded-md2 border border-line bg-inset text-ink-2 hover:text-ink hover:border-line-strong press-scale cursor-pointer"
            >
              <ActiveThemeIcon weight="regular" className="w-4 h-4" />
            </button>

            {themeOpen && (
              <div
                ref={themeMenuRef}
                role="menu"
                aria-labelledby="theme-menu-trigger"
                data-leaving={themeClosing ? "true" : undefined}
                className="popover-surface absolute right-0 top-full mt-2 w-40 p-1 rounded-md2 bg-raised border border-line-strong shadow-pop z-50"
              >
                {THEME_OPTIONS.map(({ pref: optionPref, icon: Icon, label }, index) => {
                  const isChecked = pref === optionPref;
                  return (
                    <button
                      key={optionPref}
                      ref={(el) => {
                        themeItemRefs.current[index] = el;
                      }}
                      type="button"
                      role="menuitemradio"
                      tabIndex={-1}
                      aria-checked={isChecked}
                      onClick={(e) => {
                        setPref(optionPref);
                        startCloseThemeMenu(e.detail === 0);
                      }}
                      onKeyDown={(e) => handleThemeMenuKeyDown(e, index)}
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
            )}
          </div>

          {onOpenSettings && (
            <button
              type="button"
              onClick={onOpenSettings}
              title="Settings and connection"
              aria-label="Settings and connection"
              className="w-8 h-8 md:w-9 md:h-9 flex items-center justify-center rounded-md2 text-ink-2 hover:text-ink hover:bg-raised-hover border border-transparent hover:border-line press-scale cursor-pointer"
            >
              <Gear weight="regular" className="w-4 h-4" />
            </button>
          )}

          {onReset && (
            <button
              type="button"
              onClick={onReset}
              disabled={isProcessing}
              aria-label={isProcessing ? "Cannot reset during a run" : "Reset workspace"}
              title={isProcessing ? "Cannot reset during a run" : "Start over (clears results, keeps your resume)"}
              className="h-8 min-w-8 md:h-9 md:min-w-9 px-2 sm:px-3 inline-flex items-center justify-center gap-1.5 rounded-md2 text-[13px] font-medium text-ink-2 hover:text-ink hover:bg-raised-hover border border-transparent hover:border-line press-scale cursor-pointer disabled:opacity-40 disabled:cursor-not-allowed"
            >
              <ArrowClockwise weight="regular" className="w-4 h-4 shrink-0" />
              <span className="hidden sm:inline">Reset</span>
            </button>
          )}
        </div>
      </div>
      {/* current theme's resolved value exposed for e2e/testing hooks */}
      <span data-testid="resolved-theme" data-value={resolved} className="hidden" aria-hidden="true" />
    </header>
  );
};
