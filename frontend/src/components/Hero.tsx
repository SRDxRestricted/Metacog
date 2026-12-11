import { motion, useReducedMotion, useScroll, useTransform } from "framer-motion";
import { useRef } from "react";
import { useSession } from "../lib/auth";
import { Action, EASE, Reveal, Shell } from "./primitives";

const HEADLINE = ["One mind for", "everything", "you know."];

export function Hero() {
  const section = useRef<HTMLElement>(null);
  const { session } = useSession();
  const signedIn = Boolean(session) || import.meta.env.DEV;
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({
    target: section,
    offset: ["start start", "end start"],
  });
  const imageY = useTransform(scrollYProgress, [0, 1], ["0%", "14%"]);
  const contentOpacity = useTransform(scrollYProgress, [0, 0.8], [1, 0.1]);

  return (
    <section
      ref={section}
      id="top"
      aria-labelledby="hero-title"
      className="relative isolate flex min-h-[100svh] flex-col justify-between overflow-hidden"
    >
      <motion.div
        className="absolute inset-x-0 top-0 -z-20 h-[118%]"
        style={reduce ? undefined : { y: imageY }}
      >
        <img
          src="/images/hero-library.jpg"
          alt="A curved library of wooden shelves rising around an empty reading floor"
          className="photo h-full w-full object-cover"
        />
      </motion.div>

      <div
        aria-hidden="true"
        className="absolute inset-0 -z-10"
        style={{
          backgroundImage:
            "linear-gradient(180deg, rgba(0,0,0,0.9) 0%, rgba(0,0,0,0.52) 34%, rgba(0,0,0,0.92) 82%, #000000 100%)",
        }}
      />
      <div
        aria-hidden="true"
        className="absolute inset-0 -z-10"
        style={{
          backgroundImage:
            "linear-gradient(90deg, rgba(0,0,0,0.92) 0%, rgba(0,0,0,0.44) 52%, rgba(0,0,0,0.06) 100%)",
        }}
      />
      <div aria-hidden="true" className="photo-wash absolute inset-0 -z-10" />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-4 hidden border border-cream/20 lg:block"
      />

      <motion.div
        className="relative flex flex-1 items-end"
        style={reduce ? undefined : { opacity: contentOpacity }}
      >
        <Shell className="pb-14 pt-44 sm:pt-48 lg:pb-16">
          <Reveal distance={14}>
            <p className="flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.32em] text-sand sm:text-[11px]">
              <span aria-hidden="true" className="h-px w-8 bg-cream" />
              Personal knowledge · career intelligence
            </p>
          </Reveal>

          <h1
            id="hero-title"
            className="mt-8 font-display text-[clamp(3rem,8.6vw,7.4rem)] font-normal leading-[0.93] tracking-[-0.02em] text-bone"
          >
            {HEADLINE.map((line, index) => (
              <span key={line} className="block overflow-hidden pb-[0.06em]">
                <motion.span
                  className={index === 1 ? "block italic text-cream" : "block"}
                  initial={reduce ? undefined : { y: "108%" }}
                  animate={reduce ? undefined : { y: "0%" }}
                  transition={{ duration: 1.2, delay: 0.15 + index * 0.1, ease: EASE }}
                >
                  {line}
                </motion.span>
              </span>
            ))}
          </h1>

          <div className="mt-10 grid gap-9 sm:grid-cols-12 sm:items-end">
            <Reveal delay={0.44} className="sm:col-span-7">
              <p className="max-w-[52ch] text-[15px] leading-[1.75] text-taupe sm:text-base">
                Metacog joins the documents you have read, the skills you have built and the
                interviews ahead into one private system — one that answers from your own sources,
                teaches what you keep missing and rehearses the role you want next.
              </p>
            </Reveal>
            <Reveal delay={0.54} className="sm:col-span-5 sm:justify-self-end">
              <div className="flex flex-wrap items-center gap-3">
                <Action href={signedIn ? "#/dashboard" : "#/auth"}>
                  {signedIn ? "Dashboard" : "Get started"}
                </Action>
                <Action href="#how-it-works" variant="outline">
                  How it works
                </Action>
              </div>
            </Reveal>
          </div>
        </Shell>
      </motion.div>

      <div className="relative border-t border-sand/25">
        <Shell className="flex flex-col gap-3 py-6 sm:flex-row sm:items-center sm:justify-between">
          <p className="font-mono text-[10px] uppercase tracking-[0.26em] text-taupe">
            Grounded in your documents
          </p>
          <a
            href="#problem"
            className="group flex items-center gap-3 font-mono text-[10px] uppercase tracking-[0.26em] text-sand transition-colors hover:text-cream"
          >
            Scroll
            <span
              aria-hidden="true"
              className="inline-block h-6 w-px bg-sand transition-transform duration-500 group-hover:translate-y-1"
            />
          </a>
          <p className="font-mono text-[10px] uppercase tracking-[0.26em] text-cream">
            Cited to the page
          </p>
        </Shell>
      </div>
    </section>
  );
}
