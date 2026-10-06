import { useEffect, useState } from "react";

/** Phone and small tablet: the layout stacks and the bottom tab bar replaces the sidebar (matches styles.css). */
export const isNarrow = () => window.matchMedia("(max-width: 900px)").matches;

const KEY = "raasta.theme";
const EVENT = "raasta:theme";
const systemDark = window.matchMedia("(prefers-color-scheme: dark)");

function stored(): "light" | "dark" | null {
  try {
    const v = localStorage.getItem(KEY);
    return v === "light" || v === "dark" ? v : null;
  } catch {
    return null;
  }
}
const effectiveDark = () => (stored() ?? (systemDark.matches ? "dark" : "light")) === "dark";

/** Light or dark: follows the system until the viewer picks one, then remembers it in this browser. */
export function useTheme(): [boolean, () => void] {
  const [dark, setDark] = useState(effectiveDark);
  useEffect(() => {
    const sync = () => setDark(effectiveDark());
    systemDark.addEventListener("change", sync);
    window.addEventListener(EVENT, sync);
    return () => {
      systemDark.removeEventListener("change", sync);
      window.removeEventListener(EVENT, sync);
    };
  }, []);
  const toggle = () => {
    const next = dark ? "light" : "dark";
    document.documentElement.dataset.theme = next;
    try {
      localStorage.setItem(KEY, next);
    } catch {
      /* private mode: the choice lasts for this page only */
    }
    window.dispatchEvent(new Event(EVENT));
  };
  return [dark, toggle];
}
