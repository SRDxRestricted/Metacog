import { useEffect, useState } from "react";
import { AssistantPage } from "./components/AssistantPage";
import { AuthPage } from "./components/AuthPage";
import { DashboardPage } from "./components/DashboardPage";
import { FinalCta } from "./components/FinalCta";
import { Footer } from "./components/Footer";
import { Hero } from "./components/Hero";
import { HowItWorks } from "./components/HowItWorks";
import { InterviewStudio } from "./components/InterviewStudio";
import { InterviewStudioPage } from "./components/InterviewStudioPage";
import { KnowledgeHub } from "./components/KnowledgeHub";
import { KnowledgeHubPage } from "./components/KnowledgeHubPage";
import { LearningAssistant } from "./components/LearningAssistant";
import { Nav } from "./components/Nav";
import { Problem } from "./components/Problem";
import { ReviewPage } from "./components/ReviewPage";
import { SkillIntelligence } from "./components/SkillIntelligence";
import { SkillsPage } from "./components/SkillsPage";
import { WorkspaceChat } from "./components/WorkspaceChat";
import { useSession } from "./lib/auth";

type Route =
  | { page: "home" }
  | { page: "auth" }
  | { page: "dashboard" }
  | { page: "hub" }
  | { page: "workspace"; workspaceId: string }
  | { page: "studio" }
  | { page: "assistant" }
  | { page: "skills" }
  | { page: "review" };

/** Every page except the landing page and the auth page needs a session. */
const PROTECTED: Route["page"][] = [
  "dashboard",
  "hub",
  "workspace",
  "studio",
  "assistant",
  "skills",
];

/**
 * Development only: `bun run dev` opens protected pages without a Supabase
 * session so the UI can be worked on locally. Production builds (`bun run
 * build`) still require a session — `import.meta.env.DEV` is false there.
 */
const DEV_BYPASS_AUTH = import.meta.env.DEV;

function parseRoute(hash: string): Route {
  if (hash.startsWith("#/auth")) {
    return { page: "auth" };
  }

  if (hash === "#/dashboard" || hash === "#/dashboard/") {
    return { page: "dashboard" };
  }

  if (hash === "#/knowledge" || hash === "#/knowledge/") {
    return { page: "hub" };
  }

  if (hash === "#/interview" || hash === "#/interview/") {
    return { page: "studio" };
  }

  if (hash === "#/assistant" || hash === "#/assistant/") {
    return { page: "assistant" };
  }

  if (hash === "#/skills" || hash === "#/skills/") {
    return { page: "skills" };
  }

  if (hash === "#/review" || hash === "#/review/") {
    return { page: "review" };
  }

  const workspace = hash.match(/^#\/knowledge\/([^/?#]+)/);

  if (workspace && workspace[1]) {
    return { page: "workspace", workspaceId: workspace[1] };
  }

  return { page: "home" };
}

function useHashRoute() {
  const [hash, setHash] = useState(() => window.location.hash);

  useEffect(() => {
    const onHashChange = () => setHash(window.location.hash);
    window.addEventListener("hashchange", onHashChange);
    return () => window.removeEventListener("hashchange", onHashChange);
  }, []);

  return hash;
}

function Waiting() {
  return (
    <div className="flex min-h-screen items-center justify-center bg-ink">
      <span className="font-mono text-[10px] uppercase tracking-[0.3em] text-sand">
        Checking your session…
      </span>
    </div>
  );
}

export default function App() {
  const hash = useHashRoute();
  const route = parseRoute(hash);
  const { session, loading } = useSession();

  const needsAuth = PROTECTED.includes(route.page);
  const blocked = needsAuth && !loading && !session && !DEV_BYPASS_AUTH;

  useEffect(() => {
    if (route.page !== "home") {
      window.scrollTo(0, 0);
      return;
    }

    // Section anchors (e.g. #problem) only exist on the home page. When such a
    // link is followed from another page, the route becomes "home" and we still
    // have to scroll to that section ourselves.
    if (hash.startsWith("#") && !hash.startsWith("#/")) {
      const target = hash.slice(1);

      if (!target) {
        return;
      }

      const scroll = () => {
        const element = document.getElementById(target);

        if (element) {
          element.scrollIntoView({ behavior: "smooth", block: "start" });
        }
      };

      scroll();
      const timer = window.setTimeout(scroll, 120);

      return () => window.clearTimeout(timer);
    }
  }, [route.page, hash]);

  // The auth page itself is untouched: sign in and sign out still work when you
  // go there, they are just no longer forced.
  useEffect(() => {
    if (blocked) {
      window.location.hash = "#/auth";
    }
  }, [blocked]);

  if (loading && needsAuth && !DEV_BYPASS_AUTH) {
    return <Waiting />;
  }

  if (blocked) {
    return <Waiting />;
  }

  if (route.page === "auth") {
    return <AuthPage />;
  }

  if (route.page === "dashboard") {
    return <DashboardPage />;
  }

  if (route.page === "hub") {
    return <KnowledgeHubPage />;
  }

  if (route.page === "workspace") {
    return <WorkspaceChat workspaceId={route.workspaceId} />;
  }

  if (route.page === "studio") {
    return <InterviewStudioPage />;
  }

  if (route.page === "assistant") {
    return <AssistantPage />;
  }

  if (route.page === "skills") {
    return <SkillsPage />;
  }

  if (route.page === "review") {
    return <ReviewPage />;
  }

  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-6 focus:top-6 focus:z-[60] focus:bg-bone focus:px-4 focus:py-2 focus:font-mono focus:text-[11px] uppercase tracking-[0.2em] focus:text-ink"
      >
        Skip to content
      </a>

      <Nav />

      <main id="main">
        <Hero />
        <Problem />
        <KnowledgeHub />
        <LearningAssistant />
        <InterviewStudio />
        <SkillIntelligence />
        <HowItWorks />
        <FinalCta />
      </main>

      <Footer />
    </div>
  );
}
