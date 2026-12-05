import { AnimatePresence, motion } from "framer-motion";
import { useEffect, useRef, useState } from "react";
import { THEMES, useTheme } from "../lib/theme";
import { EASE } from "./primitives";

function Swatches({ colours, className = "" }: { colours: string[]; className?: string }) {
  return (
    <span aria-hidden="true" className={`flex overflow-hidden ${className}`}>
      {colours.map((colour) => (
        <span key={colour} className="h-full flex-1" style={{ backgroundColor: colour }} />
      ))}
    </span>
  );
}

export function ThemeSwitcher({ align = "right" }: { align?: "left" | "right" }) {
  const [theme, select] = useTheme();
  const [open, setOpen] = useState(false);
  const wrap = useRef<HTMLDivElement>(null);

  const active = THEMES.find((item) => item.id === theme) ?? THEMES[0];

  useEffect(() => {
    if (!open) {
      return;
    }

    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
      }
    };

    const onPointer = (event: PointerEvent) => {
      if (wrap.current && !wrap.current.contains(event.target as Node)) {
        setOpen(false);
      }
    };

    window.addEventListener("keydown", onKey);
    window.addEventListener("pointerdown", onPointer);

    return () => {
      window.removeEventListener("keydown", onKey);
      window.removeEventListener("pointerdown", onPointer);
    };
  }, [open]);

  return (
    <div ref={wrap} className="relative">
      <button
        type="button"
        onClick={() => setOpen((value) => !value)}
        aria-haspopup="listbox"
        aria-expanded={open}
        aria-label={`Theme: ${active.name}`}
        title={active.name}
        className="flex h-9 w-9 shrink-0 items-center justify-center border border-sand/40 text-sand transition-colors duration-300 hover:border-cream/70 hover:text-cream"
      >
        <Swatches colours={active.colours} className="h-3.5 w-4" />
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            role="listbox"
            aria-label="Theme"
            initial={{ opacity: 0, y: -8 }}
            animate={{ opacity: 1, y: 0 }}
            exit={{ opacity: 0, y: -8 }}
            transition={{ duration: 0.28, ease: EASE }}
            className={`absolute top-[44px] z-50 w-[252px] border border-sand/30 bg-espresso p-1.5 shadow-[0_28px_60px_rgba(0,0,0,0.45)] ${
              align === "left" ? "left-0" : "right-0"
            }`}
          >
            <p className="px-2.5 pb-1.5 pt-1 font-mono text-[8.5px] uppercase tracking-[0.28em] text-sand">
              Theme
            </p>

            <ul>
              {THEMES.map((item) => {
                const on = item.id === theme;

                return (
                  <li key={item.id}>
                    <button
                      type="button"
                      role="option"
                      aria-selected={on}
                      onClick={() => {
                        select(item.id);
                        setOpen(false);
                      }}
                      className={`w-full px-2.5 py-2.5 text-left transition-colors duration-200 ${
                        on ? "bg-cream/10" : "hover:bg-cream/5"
                      }`}
                    >
                      <Swatches colours={item.colours} className="h-1.5 w-full" />
                      <span className="mt-2.5 flex items-baseline justify-between gap-2">
                        <span
                          className={`font-display text-[15px] leading-tight ${
                            on ? "text-cream" : "text-bone"
                          }`}
                        >
                          {item.name}
                        </span>
                        <span className="font-mono text-[8px] uppercase tracking-[0.22em] text-sand">
                          {on ? "In use" : "Apply"}
                        </span>
                      </span>
                    </button>
                  </li>
                );
              })}
            </ul>
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  );
}
