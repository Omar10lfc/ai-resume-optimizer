import { useEffect, useState } from "react";
import { MoonIcon, SunIcon } from "@phosphor-icons/react";

type Theme = "light" | "dark";

function readInitialTheme(): Theme {
  if (typeof document !== "undefined") {
    const attr = document.documentElement.dataset.theme;
    if (attr === "dark" || attr === "light") return attr;
  }
  return "light";
}

export function ThemeToggle() {
  const [theme, setTheme] = useState<Theme>("light");
  const [mounted, setMounted] = useState(false);

  useEffect(() => {
    setTheme(readInitialTheme());
    setMounted(true);
  }, []);

  const toggle = () => {
    const next: Theme = theme === "dark" ? "light" : "dark";
    setTheme(next);
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem("canto-site-theme", next);
    } catch {
      // Ignore storage errors in restricted browsing contexts.
    }
  };

  const label = theme === "dark" ? "Switch to light theme" : "Switch to dark theme";

  return (
    <button
      type="button"
      onClick={toggle}
      aria-label={mounted ? label : "Toggle color theme"}
      className="inline-flex h-9 w-9 sm:h-10 sm:w-10 items-center justify-center rounded-sm2 border border-line bg-surface text-ink-2 transition-[background-color,border-color,color,transform] duration-150 hover:bg-raised-hover hover:text-ink active:scale-[0.98] cursor-pointer"
    >
      {mounted && theme === "dark" ? (
        <SunIcon size={18} weight="regular" aria-hidden="true" />
      ) : (
        <MoonIcon size={18} weight="regular" aria-hidden="true" />
      )}
    </button>
  );
}
