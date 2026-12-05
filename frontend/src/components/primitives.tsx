import { motion, useReducedMotion, useScroll, useTransform } from "framer-motion";
import { useRef } from "react";
import type { ReactNode } from "react";

export const EASE: [number, number, number, number] = [0.16, 1, 0.3, 1];

type ShellProps = { children: ReactNode; className?: string };

export function Shell({ children, className = "" }: ShellProps) {
  return (
    <div className={`mx-auto w-full max-w-[1280px] px-6 sm:px-8 lg:px-14 ${className}`}>
      {children}
    </div>
  );
}

type SectionLabelProps = { index: string; children: ReactNode };

export function SectionLabel({ index, children }: SectionLabelProps) {
  return (
    <div className="flex items-center gap-4 font-mono text-[10px] uppercase tracking-[0.32em] text-sand sm:text-[11px]">
      <span className="text-cream">{index}</span>
      <span aria-hidden="true" className="h-px w-10 bg-umber" />
      <span>{children}</span>
    </div>
  );
}

type RevealProps = {
  children: ReactNode;
  delay?: number;
  distance?: number;
  className?: string;
};

export function Reveal({ children, delay = 0, distance = 26, className = "" }: RevealProps) {
  const reduce = useReducedMotion();

  if (reduce) {
    return <div className={className}>{children}</div>;
  }

  return (
    <motion.div
      className={className}
      initial={{ opacity: 0, y: distance }}
      whileInView={{ opacity: 1, y: 0 }}
      viewport={{ once: true, margin: "0px 0px -8% 0px" }}
      transition={{ duration: 0.9, delay, ease: EASE }}
    >
      {children}
    </motion.div>
  );
}

export const FIELD_CLASS =
  "w-full border border-sand/25 bg-ink px-4 py-3 text-sm text-bone placeholder:text-taupe/60 transition-colors duration-300 focus:border-cream/60 focus:outline-none";

const ACTION_STYLES = {
  solid: "bg-cream text-ink hover:bg-linen",
  outline: "border border-sand/50 text-bone hover:border-cream/70 hover:bg-cream/10",
} as const;

type ActionProps = {
  href: string;
  children: ReactNode;
  variant?: keyof typeof ACTION_STYLES;
  className?: string;
};

export function Action({ href, children, variant = "solid", className = "" }: ActionProps) {
  return (
    <a
      href={href}
      className={`group inline-flex items-center justify-center gap-3 px-6 py-3.5 font-mono text-[10px] uppercase tracking-[0.26em] transition-colors duration-500 sm:text-[11px] ${ACTION_STYLES[variant]} ${className}`}
    >
      <span>{children}</span>
      <span aria-hidden="true" className="transition-transform duration-500 group-hover:translate-x-1">
        →
      </span>
    </a>
  );
}

type ParallaxPhotoProps = {
  src: string;
  alt: string;
  className?: string;
  strength?: number;
};

export function ParallaxPhoto({ src, alt, className = "", strength = 30 }: ParallaxPhotoProps) {
  const frame = useRef<HTMLDivElement>(null);
  const reduce = useReducedMotion();
  const { scrollYProgress } = useScroll({
    target: frame,
    offset: ["start end", "end start"],
  });
  const y = useTransform(scrollYProgress, [0, 1], [-strength, strength]);

  return (
    <div ref={frame} className={`relative overflow-hidden bg-espresso ${className}`}>
      <motion.img
        src={src}
        alt={alt}
        loading="lazy"
        decoding="async"
        style={reduce ? undefined : { y }}
        className="photo absolute left-0 top-[-18%] h-[136%] w-full object-cover"
      />
      <div
        aria-hidden="true"
        className="pointer-events-none absolute inset-0"
        style={{
          backgroundImage:
            "linear-gradient(180deg, color-mix(in srgb, var(--color-espresso) 55%, transparent) 0%, color-mix(in srgb, var(--color-espresso) 12%, transparent) 44%, color-mix(in srgb, var(--color-espresso) 72%, transparent) 100%)",
        }}
      />
      <div aria-hidden="true" className="photo-wash pointer-events-none absolute inset-0" />
    </div>
  );
}
