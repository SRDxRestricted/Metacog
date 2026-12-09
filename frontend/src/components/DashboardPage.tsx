import { useEffect, useState } from "react";
import { listInterviewSessions, type SavedInterview } from "../lib/interviewHistory";
import { listNotes, type Note } from "../lib/workspaces";
import { loadSkillTopics } from "../lib/skillSync";
import {
  rating,
  reviewDue,
  useSkillTopics,
  type Topic,
} from "../lib/skills";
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
  {
    title: "Card review",
    href: "#/review",
    blurb: "Spaced repetition for the cards you saved from the assistant.",
  },
];

export function DashboardPage() {
  const { session } = useSession();
  const email = session?.user.email ?? "";
  const fullName = (session?.user.user_metadata?.full_name as string | undefined)?.trim();
  const firstName = fullName ? fullName.split(" ")[0] : email ? email.split("@")[0] : "";

  const [topics, setTopics] = useSkillTopics();
  const [notes, setNotes] = useState<Note[]>([]);
  const [interviews, setInterviews] = useState<SavedInterview[]>([]);

  useEffect(() => {
    let current = true;

    void listNotes().then((result) => {
      if (current) {
        setNotes(result);
      }
    });

    void listInterviewSessions().then((result) => {
      if (current) {
        setInterviews(result);
      }
    });

    void loadSkillTopics().then((serverTopics) => {
      if (!current || !serverTopics || serverTopics.length === 0) {
        return;
      }

      setTopics((local) => (local.length === 0 ? (serverTopics as Topic[]) : local));
    });

    return () => {
      current = false;
    };
  }, [setTopics]);

  async function handleSignOut() {
    await signOut();
    window.location.hash = "#/auth";
  }

  const noteCount = notes.length;
  const pageCount = notes.reduce((total, note) => total + (note.pages || 0), 0);

  const lastQuiz = topics
    .flatMap((topic) =>
      topic.sessions
        .filter((session) => session.kind === "quiz")
        .map((session) => ({ topic: topic.name, score: session.score, date: session.date })),
    )
    .sort((a, b) => b.date.localeCompare(a.date))[0];

  const dueTopics = topics.filter((topic) => reviewDue(topic, "blended"));
  const weakest = [...topics]
    .map((topic) => ({ topic, value: rating(topic, "blended") }))
    .filter((entry): entry is { topic: Topic; value: number } => entry.value !== null)
    .sort((a, b) => a.value - b.value)[0];

  const lastInterview = interviews
    .filter((item) => item.status === "completed" && item.score !== null)
    .sort((a, b) => (b.completed_at ?? b.created_at).localeCompare(a.completed_at ?? a.created_at))[0];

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
                {firstName ? (
                  <>
                    Welcome back, <span className="italic text-cream">{firstName}.</span>
                  </>
                ) : (
                  <>Welcome back.</>
                )}
              </h1>
            </Reveal>

            <Reveal delay={0.12}>
              <p className="mt-6 max-w-[62ch] text-[15px] leading-[1.75] text-taupe">
                {email ? (
                  <>
                    Signed in as <span className="text-cream">{email}</span>. Your session is stored in
                    this browser, so a refresh brings you straight back here.
                  </>
                ) : (
                  <>You are in development mode, so no session is required.</>
                )}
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
                {email ? (
                  <button
                    type="button"
                    onClick={() => void handleSignOut()}
                    className="inline-flex items-center gap-3 border border-sand/50 px-6 py-3.5 font-mono text-[10px] uppercase tracking-[0.26em] text-bone transition-colors duration-300 hover:border-cream/70 hover:bg-cream/10 sm:text-[11px]"
                  >
                    Sign out
                  </button>
                ) : null}
              </div>
            </Reveal>
          </Shell>
        </section>

        <Shell className="py-10">
          <div className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
            <Stat label="Notes" value={noteCount.toString()} note={`${pageCount} pages indexed`} />
            <Stat
              label="Last quiz"
              value={lastQuiz ? `${lastQuiz.score}` : "—"}
              note={lastQuiz ? `${lastQuiz.topic} · ${lastQuiz.date}` : "No quiz taken yet"}
            />
            <Stat
              label="Topics due"
              value={dueTopics.length.toString()}
              note={dueTopics.length > 0 ? dueTopics.map((topic) => topic.name).slice(0, 2).join(", ") : "Nothing overdue"}
            />
            <Stat
              label="Weakest topic"
              value={weakest ? `${weakest.value}` : "—"}
              note={weakest ? weakest.topic.name : "No ratings yet"}
            />
          </div>
        </Shell>

        {lastInterview ? (
          <Shell className="pb-4">
            <div className="border border-sand/25 bg-cream/[0.03] p-6">
              <p className="font-mono text-[9px] uppercase tracking-[0.26em] text-sand">Last interview</p>
              <p className="mt-3 font-display text-[21px] leading-tight text-bone">
                {lastInterview.title || "Interview"} · {lastInterview.score}
              </p>
              <p className="mt-1.5 text-[12px] leading-relaxed text-taupe">
                {lastInterview.completed_at
                  ? new Date(lastInterview.completed_at).toLocaleDateString()
                  : "Completed"}{" "}
                · {lastInterview.role ?? "no role set"}
              </p>
            </div>
          </Shell>
        ) : null}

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
                <span className="mt-3 block text-[14px] leading-[1.7] text-taupe">{module.blurb}</span>
              </a>
            ))}
          </div>
        </Shell>
      </main>
    </div>
  );
}

function Stat({ label, value, note }: { label: string; value: string; note: string }) {
  return (
    <div className="border border-sand/25 bg-cream/[0.03] p-6">
      <p className="font-mono text-[9px] uppercase tracking-[0.26em] text-sand">{label}</p>
      <p className="mt-3 font-display text-[32px] leading-none text-bone">{value}</p>
      <p className="mt-2 text-[12px] leading-relaxed text-taupe">{note}</p>
    </div>
  );
}
