import { FinalCta } from "./components/FinalCta";
import { Footer } from "./components/Footer";
import { Hero } from "./components/Hero";
import { HowItWorks } from "./components/HowItWorks";
import { InterviewStudio } from "./components/InterviewStudio";
import { KnowledgeHub } from "./components/KnowledgeHub";
import { LearningAssistant } from "./components/LearningAssistant";
import { Nav } from "./components/Nav";
import { Problem } from "./components/Problem";
import { SkillIntelligence } from "./components/SkillIntelligence";

export default function App() {
  return (
    <div className="grain relative min-h-screen bg-ink text-bone">
      <a
        href="#main"
        className="sr-only focus:not-sr-only focus:fixed focus:left-6 focus:top-6 focus:z-[60] focus:bg-bone focus:px-4 focus:py-2 focus:font-mono focus:text-[11px] focus:uppercase focus:tracking-[0.2em] focus:text-ink"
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
