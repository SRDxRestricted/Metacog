import { AnimatePresence, motion, useReducedMotion } from "framer-motion";
import { useEffect, useState } from "react";
import { useSession } from "../lib/auth";
import { EASE, Shell } from "./primitives";
import { ThemeSwitcher } from "./ThemeSwitcher";

const LINKS = [
  { label: "The Problem", href: "#problem" },
  { label: "Library", href: "#/knowledge" },
  { label: "Assistant", href: "#/assistant" },
  { label: "Interview Studio", href: "#/interview" },
  { label: "Skills", href: "#/skills" },
];

export function Nav() {
  const [scrolled, setScrolled] = useState(false);
  const [open, setOpen] = useState(false);
  const { session } = useSession();
  const signedIn = Boolean(session) || import.meta.env.DEV;
  const reduce = useReducedMotion();

  useEffect(() => {
    const onScroll = () => setScrolled(window.scrollY > 24);
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
    return () => window.removeEventListener("scroll", onScroll);
  }, []);

  useEffect(() => {
    if (!open) {
      return;
    }

    const previous = document.body.style.overflow;
    document.body.style.overflow = "hidden";

    const onKey = (event: KeyboardEvent) => {
      if (event.key === "Escape") {
        setOpen(false);
      }
    };

    window.addEventListener("keydown", onKey);

    return () => {
      document.body.style.overflow = previous;
      window.removeEventListener("keydown", onKey);
    };
  }, [open]);

  const solid = scrolled || open;

  return (
    <header
      className={`fixed inset-x-0 top-0 z-50 transition-colors duration-500 ${
        solid
          ? "border-b border-sand/25 bg-ink/85 backdrop-blur-md"
          : "border-b border-transparent"
      }`}
    >
      <Shell className="flex h-[74px] items-center justify-between gap-6">
        <a
          href="#top"
          className="flex shrink-0 items-baseline gap-3 whitespace-nowrap"
          onClick={() => setOpen(false)}
        >
          <span className="font-display text-[23px] leading-none tracking-[0.01em] text-bone">
            Metacog
          </span>
          <span className="hidden font-mono text-[9px] uppercase tracking-[0.3em] text-sand xl:inline">
            knowledge · career
          </span>
        </a>

        <nav aria-label="Primary" className="hidden items-center gap-5 lg:flex xl:gap-8">
          {LINKS.map((link) => (
            <a
              key={link.href}
              href={link.href}
              className="whitespace-nowrap font-mono text-[10px] uppercase tracking-[0.22em] text-sand transition-colors duration-300 hover:text-cream"
            >
              {link.label}
            </a>
          ))}
        </nav>

        <div className="flex shrink-0 items-center gap-2">
          <ThemeSwitcher />
          <a
            href={signedIn ? "#/dashboard" : "#/auth"}
            className="hidden items-center gap-2 whitespace-nowrap bg-cream px-5 py-3 font-mono text-[10px] uppercase tracking-[0.24em] text-ink transition-colors duration-300 hover:bg-linen sm:inline-flex"
          >
            {signedIn ? "Dashboard" : "Get started"}
            <span aria-hidden="true">→</span>
          </a>
          <button
            type="button"
            onClick={() => setOpen((value) => !value)}
            aria-expanded={open}
            aria-controls="mobile-menu"
            className="flex h-11 w-11 items-center justify-center border border-sand/40 text-cream transition-colors duration-300 hover:border-cream/70 lg:hidden"
          >
            <span className="sr-only">{open ? "Close menu" : "Open menu"}</span>
            <span aria-hidden="true" className="font-mono text-sm leading-none">
              {open ? "×" : "≡"}
            </span>
          </button>
        </div>
      </Shell>

      <AnimatePresence>
        {open && (
          <motion.div
            id="mobile-menu"
            initial={reduce ? undefined : { opacity: 0, y: -12 }}
            animate={reduce ? undefined : { opacity: 1, y: 0 }}
            exit={reduce ? undefined : { opacity: 0, y: -12 }}
            transition={{ duration: 0.4, ease: EASE }}
            className="lg:hidden"
          >
            <nav aria-label="Sections" className="border-t border-sand/25 bg-espresso">
              <Shell className="flex flex-col pb-8 pt-2">
                {LINKS.map((link, index) => (
                  <a
                    key={link.href}
                    href={link.href}
                    onClick={() => setOpen(false)}
                    className="flex items-baseline gap-5 border-b border-sand/20 py-4"
                  >
                    <span className="font-mono text-[10px] tracking-[0.24em] text-cream">
                      {String(index + 1).padStart(2, "0")}
                    </span>
                    <span className="font-display text-2xl text-bone">{link.label}</span>
                  </a>
                ))}
                <a
                  href={signedIn ? "#/dashboard" : "#/auth"}
                  onClick={() => setOpen(false)}
                  className="mt-6 inline-flex items-center justify-center gap-2 bg-cream px-5 py-4 font-mono text-[10px] uppercase tracking-[0.24em] text-ink"
                >
                  {signedIn ? "Dashboard" : "Get started"}
                  <span aria-hidden="true">→</span>
                </a>
              </Shell>
            </nav>
          </motion.div>
        )}
      </AnimatePresence>
    </header>
  );
}
