import { Shell } from "./primitives";

const PRODUCT_LINKS = [
  { label: "Knowledge Hub", href: "#knowledge" },
  { label: "Learning Assistant", href: "#assistant" },
  { label: "Interview Studio", href: "#interview" },
  { label: "Skill Intelligence", href: "#skills" },
];

const EXPLORE_LINKS = [
  { label: "The Problem", href: "#problem" },
  { label: "How it works", href: "#how-it-works" },
  { label: "Get started", href: "#get-started" },
];

export function Footer() {
  return (
    <footer className="relative border-t border-sand/25 bg-espresso">
      <Shell className="py-16 sm:py-20">
        <div className="grid gap-12 sm:grid-cols-2 lg:grid-cols-12">
          <div className="lg:col-span-5">
            <a href="#top" className="font-display text-2xl leading-none text-cream">
              Metacog
            </a>
            <p className="mt-5 max-w-[38ch] text-sm leading-relaxed text-taupe">
              One private system for the documents you read, the skills you build and the
              interviews ahead.
            </p>
          </div>

          <nav aria-label="Product" className="lg:col-span-3 lg:col-start-7">
            <h2 className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
              Product
            </h2>
            <ul className="mt-5 space-y-3">
              {PRODUCT_LINKS.map((link) => (
                <li key={link.href}>
                  <a
                    href={link.href}
                    className="text-sm text-taupe transition-colors duration-300 hover:text-cream"
                  >
                    {link.label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>

          <nav aria-label="Explore" className="lg:col-span-2">
            <h2 className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
              Explore
            </h2>
            <ul className="mt-5 space-y-3">
              {EXPLORE_LINKS.map((link) => (
                <li key={link.href}>
                  <a
                    href={link.href}
                    className="text-sm text-taupe transition-colors duration-300 hover:text-cream"
                  >
                    {link.label}
                  </a>
                </li>
              ))}
            </ul>
          </nav>
        </div>

        <div className="mt-14 flex flex-col gap-5 border-t border-sand/20 pt-8 sm:flex-row sm:items-start sm:justify-between">
          <p className="font-mono text-[10px] uppercase tracking-[0.26em] text-sand">
            © 2026 Metacog
          </p>
          <p className="max-w-[52ch] text-xs leading-relaxed text-taupe">
            Answers are generated from the documents you upload and cite the pages they come from.
            Claims that cannot be traced to your own sources are removed.
          </p>
          <a
            href="#top"
            className="font-mono text-[10px] uppercase tracking-[0.26em] text-sand transition-colors duration-300 hover:text-cream"
          >
            Back to top ↑
          </a>
        </div>
      </Shell>
    </footer>
  );
}
