import { useEffect, useState } from "react";

/** Phone and small tablet: the layout stacks and the bottom tab bar replaces the sidebar (matches styles.css). */
export const isNarrow = () => window.matchMedia("(max-width: 900px)").matches;

const KEY = "raasta.theme";
const EVENT = "raasta:theme";

function stored(): "light" | "dark" | null {
  try {
    const v = localStorage.getItem(KEY);
    return v === "light" || v === "dark" ? v : null;
  } catch {
    return null;
  }
}
const effectiveDark = () => stored() === "dark";

/** Light by default; dark only if the viewer picks it, which is then remembered in this browser. */
export function useTheme(): [boolean, () => void] {
  const [dark, setDark] = useState(effectiveDark);
  useEffect(() => {
    const sync = () => setDark(effectiveDark());
    window.addEventListener(EVENT, sync);
    return () => {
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
