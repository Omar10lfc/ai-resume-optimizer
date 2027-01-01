import { lazy, Suspense, useState, type ElementType, type FC, type KeyboardEvent as ReactKeyboardEvent } from "react";
import { Tabs } from "@base-ui/react/tabs";
import { ArrowClockwise, Gear, Monitor, Moon, Sun } from "@phosphor-icons/react";
import { CantoMark } from "./CantoMark";
import { useTheme, type ThemePref } from "../lib/theme";
import type { WorkspaceSpace } from "../types";

const loadThemeMenuPopover = () => import("./ThemeMenuPopover");
const ThemeMenuPopover = lazy(() =>
  loadThemeMenuPopover().then((mod) => ({ default: mod.ThemeMenuPopover })),
);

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
  { id: "insights", label: "Insights" },
];

const THEME_ICONS: Record<ThemePref, ElementType> = {
  system: Monitor,
  light: Sun,
  dark: Moon,
};

function isWorkspaceSpace(value: unknown): value is WorkspaceSpace {
  return (
    value === "craft" ||
    value === "journey" ||
    value === "vault" ||
    value === "insights"
  );
}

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
  const [themePopoverReady, setThemePopoverReady] = useState(false);
  const [themeOpen, setThemeOpen] = useState(false);
  const [themeFocusTarget, setThemeFocusTarget] = useState<"first" | "last" | "selected">("selected");

  const ActiveThemeIcon = THEME_ICONS[pref] ?? Monitor;

  const openLazyThemePopover = (target: "first" | "last" | "selected" = "selected") => {
    setThemeFocusTarget(target);
    setThemePopoverReady(true);
    setThemeOpen(true);
  };

  const handleFallbackThemeKeyDown = (e: ReactKeyboardEvent<HTMLButtonElement>) => {
    if (e.key === "ArrowDown") {
      e.preventDefault();
      openLazyThemePopover("first");
    } else if (e.key === "ArrowUp") {
      e.preventDefault();
      openLazyThemePopover("last");
    }
  };

  const themeTriggerFallback = (
    <button
      id="theme-menu-trigger"
      type="button"
      aria-haspopup="dialog"
      aria-expanded={false}
      aria-busy={themeOpen || undefined}
      aria-label={`Color theme (${pref})`}
      title="Color theme"
      onPointerEnter={() => void loadThemeMenuPopover()}
      onFocus={() => void loadThemeMenuPopover()}
      onClick={() => openLazyThemePopover("selected")}
      onKeyDown={handleFallbackThemeKeyDown}
      className="w-8 h-8 md:w-9 md:h-9 flex items-center justify-center rounded-md2 border border-line bg-inset text-ink-2 hover:text-ink hover:border-line-strong press-scale cursor-pointer"
    >
      <ActiveThemeIcon weight="regular" className="w-4 h-4" />
    </button>
  );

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

        {/* 4-segment workspace navigation */}
        <div className="w-full md:w-auto md:min-w-[388px] order-3 md:order-2">
          <Tabs.Root
            value={activeSpace}
            onValueChange={(val) => {
              if (isWorkspaceSpace(val)) {
                onSelectSpace?.(val);
              }
            }}
          >
            <Tabs.List
              activateOnFocus
              aria-label="Workspace spaces"
              className="relative grid grid-cols-4 p-0.5 md:p-1 rounded-md2 bg-inset border border-line"
            >
              <Tabs.Indicator
                aria-hidden="true"
                className={`pointer-events-none absolute top-0.5 bottom-0.5 md:top-1 md:bottom-1 left-0 rounded-sm2 bg-raised shadow-card border border-line/60 w-(--active-tab-width) translate-x-(--active-tab-left) ${
                  transitionMode === "pointer"
                    ? "transition-[translate,width] duration-[150ms] ease-[var(--ease-out)] motion-reduce:transition-none"
                    : "transition-none"
                }`}
              />

              {SPACES.map((space) => {
                const isActive = space.id === activeSpace;
                const count = countForSpace(space.id);
                return (
                  <Tabs.Tab
                    key={space.id}
                    id={`space-tab-${space.id}`}
                    value={space.id}
                    aria-controls="workspace-tabpanel"
                    onPointerDown={() => setTransitionMode("pointer")}
                    onKeyDown={() => setTransitionMode("keyboard")}
                    className={`relative z-10 min-h-8 md:min-h-9 px-1.5 sm:px-3 inline-flex items-center justify-center gap-1 sm:gap-1.5 rounded-sm2 text-[12px] sm:text-[13px] font-medium whitespace-nowrap transition-colors duration-150 motion-reduce:transition-none cursor-pointer ${
                      isActive ? "text-ink" : "text-ink-2 hover:text-ink"
                    }`}
                  >
                    <span>{space.label}</span>
                    {count !== undefined && (
                      <span className="hidden sm:inline font-sans tabular-nums text-xs text-ink-3">
                        {count}
                      </span>
                    )}
                  </Tabs.Tab>
                );
              })}
            </Tabs.List>
          </Tabs.Root>
        </div>

        {/* Utility controls: theme popover, settings, optional reset */}
        <div className="flex items-center justify-end gap-1.5 shrink-0 order-2 md:order-3 md:flex-1">
          {themePopoverReady ? (
            <Suspense fallback={themeTriggerFallback}>
              <ThemeMenuPopover
                open={themeOpen}
                onOpenChange={(nextOpen) => {
                  setThemeOpen(nextOpen);
                  if (!nextOpen) {
                    setThemeFocusTarget("selected");
                  }
                }}
                pref={pref}
                onSelectPref={setPref}
                initialFocusTarget={themeFocusTarget}
                onRequestFocusTarget={setThemeFocusTarget}
              />
            </Suspense>
          ) : (
            themeTriggerFallback
          )}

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
