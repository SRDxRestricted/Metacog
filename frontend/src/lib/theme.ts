import { useEffect, useState } from "react";

export type ThemeId =
  | "signature"
  | "tropical-punch"
  | "pastel-garden"
  | "pop-art";

export type Theme = {
  id: ThemeId;
  name: string;
  ground: string;
  colours: string[];
};

/* The four colours of each palette, exactly as given. */
export const THEMES: Theme[] = [
  {
    id: "pop-art",
    name: "Pop art",
    ground: "#0d0d12",
    colours: ["#00f0ff", "#ff46a2", "#ffff00", "#ee4b2b"],
  },
  {
    id: "pastel-garden",
    name: "Pastel garden",
    ground: "#221c18",
    colours: ["#c75f71", "#f0b8b8", "#a2ae9d", "#54463a"],
  },
  {
    id: "signature",
    name: "Signature espresso",
    ground: "#000000",
    colours: ["#16110f", "#e9dcc6", "#c6a585", "#5c4e4e"],
  },
  {
    id: "tropical-punch",
    name: "Tropical punch",
    ground: "#033b3b",
    colours: ["#ff8243", "#ffc0cb", "#fce883", "#069494"],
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
