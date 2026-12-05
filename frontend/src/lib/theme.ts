import { useEffect, useState } from "react";

export type ThemeId = "signature" | "winter-chill" | "tropical-punch" | "moonlight";

export type Theme = {
  id: ThemeId;
  name: string;
  ground: string;
  colours: string[];
};

/* The four colours of each palette, exactly as given. */
export const THEMES: Theme[] = [
  {
    id: "signature",
    name: "Signature espresso",
    ground: "#000000",
    colours: ["#16110f", "#e9dcc6", "#c6a585", "#5c4e4e"],
  },
  {
    id: "winter-chill",
    name: "Winter chill",
    ground: "#0b2e33",
    colours: ["#b8e3e9", "#93b1b5", "#4f7c82", "#0b2e33"],
  },
  {
    id: "tropical-punch",
    name: "Tropical punch",
    ground: "#033b3b",
    colours: ["#ff8243", "#ffc0cb", "#fce883", "#069494"],
  },
  {
    id: "moonlight",
    name: "Under the moonlight",
    ground: "#292966",
    colours: ["#ccccff", "#a3a3cc", "#5c5c99", "#292966"],
  },
];

export const THEME_STORAGE_KEY = "metacog.theme";
export const THEME_EVENT = "metacog:theme-change";

export function isThemeId(value: string | null): value is ThemeId {
  return THEMES.some((theme) => theme.id === value);
}

export function readTheme(): ThemeId {
  try {
    const saved = window.localStorage.getItem(THEME_STORAGE_KEY);
    return isThemeId(saved) ? saved : "signature";
  } catch {
    return "signature";
  }
}

export function applyTheme(id: ThemeId) {
  const root = document.documentElement;
  const theme = THEMES.find((item) => item.id === id) ?? THEMES[0];

  if (id === "signature") {
    root.removeAttribute("data-theme");
  } else {
    root.setAttribute("data-theme", id);
  }

  try {
    window.localStorage.setItem(THEME_STORAGE_KEY, id);
  } catch {
    /* Private mode: the theme still holds for this visit. */
  }

  const meta = document.querySelector('meta[name="theme-color"]');

  if (meta) {
    meta.setAttribute("content", theme.ground);
  }

  window.dispatchEvent(new CustomEvent<ThemeId>(THEME_EVENT, { detail: id }));
}

export function useTheme() {
  const [theme, setTheme] = useState<ThemeId>(readTheme);

  useEffect(() => {
    const sync = (event: Event) => {
      setTheme((event as CustomEvent<ThemeId>).detail);
    };

    window.addEventListener(THEME_EVENT, sync);

    return () => window.removeEventListener(THEME_EVENT, sync);
  }, []);

  const select = (id: ThemeId) => {
    applyTheme(id);
    setTheme(id);
  };

  return [theme, select] as const;
}
