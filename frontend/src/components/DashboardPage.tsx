import { signOut, useSession } from "../lib/auth";
import { Nav } from "./Nav";
import { Reveal, SectionLabel, Shell } from "./primitives";

const MODULES = [
  {
    title: "Knowledge Hub",
    href: "#/knowledge",
    blurb: "Every subject you have uploaded, with the chat that reads across it.",
  },
  {
    title: "Assistant",
    href: "#/assistant",
    blurb: "Ask what to build next and get an answer that cites your own material.",
  },
  {
    title: "Interview Studio",
    href: "#/interview",
    blurb: "Practise questions drawn from the work on your résumé.",
  },
  {
    title: "Skills",
    href: "#/skills",
    blurb: "The ratings you have earned and the next step for each one.",
  },
];

export function DashboardPage() {
  const { session } = useSession();
  const email = session?.user.email ?? "";
  const fullName = (session?.user.user_metadata?.full_name as string | undefined)?.trim();
  const name = fullName ? fullName.split(" ")[0] : email.split("@")[0];

  async function handleSignOut() {
    await signOut();
    window.location.hash = "#/auth";
  }

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <Nav />

      <main id="main" className="pt-[74px]">
        <section className="relative border-b border-sand/25">
          <div aria-hidden="true" className="section-edge" />

          <Shell className="pb-14 pt-14 sm:pt-16">
            <Reveal>
              <SectionLabel index="01">Dashboard</SectionLabel>
            </Reveal>

            <Reveal delay={0.06}>
              <h1 className="mt-8 max-w-[22ch] font-display text-[clamp(2.2rem,4.8vw,4rem)] leading-[1.04] tracking-[-0.01em]">
                Welcome back, <span className="italic text-cream">{name}.</span>
              </h1>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-6 max-w-[62ch] text-[15px] leading-[1.75] text-taupe">
                Signed in as <span className="text-cream">{email}</span>. Your session is stored in
                this browser, so a refresh brings you straight back here.
              </p>
            </Reveal>

            <Reveal delay={0.18}>
              <div className="mt-9 flex flex-wrap gap-3">
                <a
                  href="#/knowledge"
                  className="inline-flex items-center gap-3 bg-cream px-6 py-3.5 font-mono text-[10px] uppercase tracking-[0.26em] text-ink transition-colors duration-300 hover:bg-linen sm:text-[11px]"
                >
                  Open Knowledge Hub
                  <span aria-hidden="true">→</span>
                </a>
                <button
                  type="button"
                  onClick={() => void handleSignOut()}
                  className="inline-flex items-center gap-3 border border-sand/50 px-6 py-3.5 font-mono text-[10px] uppercase tracking-[0.26em] text-bone transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10 sm:text-[11px]"
                >
                  Sign out
                </button>
              </div>
            </Reveal>
          </Shell>
        </section>

        <Shell className="py-14">
          <div className="grid gap-4 sm:grid-cols-2">
            {MODULES.map((module) => (
              <a
                key={module.href}
                href={module.href}
                className="group border border-sand/25 bg-espresso p-6 transition-colors duration-300 hover:border-cream/50"
              >
                <span className="flex items-baseline justify-between gap-4">
                  <span className="font-display text-[22px] text-bone">{module.title}</span>
                  <span
                    aria-hidden="true"
                    className="font-mono text-[11px] text-sand transition-transform duration-300 group-hover:translate-x-1"
                  >
                    →
                  </span>
                </span>
                <span className="mt-3 block text-[14px] leading-[1.7] text-taupe">
                  {module.blurb}
                </span>
              </a>
            ))}
          </div>
        </Shell>
      </main>
    </div>
  );
}
