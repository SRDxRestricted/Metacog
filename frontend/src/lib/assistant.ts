import type { Workspace } from "./workspaces";

export type Citation = { source: string; page: number };
export type Depth = "plain" | "standard" | "deeper";
export type ModeId = "explanation" | "quiz" | "cards" | "adaptation";

export const MODES: {
  id: ModeId;
  index: string;
  title: string;
  verb: string;
  body: string;
}[] = [
  {
    id: "explanation",
    index: "01",
    title: "Explanation",
    verb: "Generate explanation",
    body: "One passage, three depths, the citation kept.",
  },
  {
    id: "quiz",
    index: "02",
    title: "Quiz",
    verb: "Generate quiz",
    body: "Three questions from the same page.",
  },
  {
    id: "cards",
    index: "03",
    title: "Flashcards",
    verb: "Generate flashcards",
    body: "Four cards, with the passage on the back.",
  },
  {
    id: "adaptation",
    index: "04",
    title: "Adaptation",
    verb: "Generate adaptation",
    body: "The missed card returns before anything new.",
  },
];

export const DEPTHS: { id: Depth; label: string }[] = [
  { id: "plain", label: "Plain" },
  { id: "standard", label: "Standard" },
  { id: "deeper", label: "Deeper" },
];

export type Explanation = {
  depth: Depth;
  body: string;
  citation: Citation;
};

export type QuizOption = { id: string; text: string };

export type QuizQuestion = {
  id: string;
  prompt: string;
  options: QuizOption[];
  answer: string;
  note: string;
  citation: Citation;
};

export type Flashcard = {
  id: string;
  front: string;
  back: string;
  citation: Citation;
};

export type AdaptationRow = { label: string; value: string; note: string };

export type Studio = {
  subject: Workspace;
  topic: string;
  citation: Citation;
  explanation: Explanation[];
  quiz: QuizQuestion[];
  cards: Flashcard[];
  adaptation: AdaptationRow[];
};

const TOPICS: Record<string, string[]> = {
  "historiography-of-empire": [
    "Periodization",
    "The imperial archive",
    "Whig history",
    "Postcolonial readings",
  ],
  "constitutional-law": ["Executive power", "Judicial deference", "Standing and review"],
  "cognitive-neuroscience": ["Encoding", "Consolidation", "Retrieval"],
  "statistics-for-decisions": [
    "Confidence intervals",
    "Null hypothesis testing",
    "Bayesian updating",
  ],
  "modernist-literature": [
    "Interior monologue",
    "Stream of consciousness",
    "The critic's objection",
  ],
};

export function topicsFor(workspace: Workspace): string[] {
  return TOPICS[workspace.id] ?? [];
}

function digest(value: string) {
  let hash = 0;

  for (let index = 0; index < value.length; index += 1) {
    hash = (hash * 31 + value.charCodeAt(index)) % 9973;
  }

  return hash;
}

function lower(value: string) {
  return value.charAt(0).toLowerCase() + value.slice(1);
}

function sentence(value: string) {
  return value.replace(/\.+$/, "");
}

function rotate(options: QuizOption[], by: number): QuizOption[] {
  const offset = ((by % options.length) + options.length) % options.length;

  return [...options.slice(offset), ...options.slice(0, offset)];
}

function quizItem(input: {
  id: string;
  prompt: string;
  correct: string;
  wrong: string[];
  seed: number;
  note: string;
  citation: Citation;
}): QuizQuestion {
  const options = rotate(
    [input.correct, ...input.wrong].map((text, index) => ({
      id: `${input.id}-${index}`,
      text,
    })),
    input.seed,
  );

  const answer = options.find((option) => option.text === input.correct) ?? options[0];

  return {
    id: input.id,
    prompt: input.prompt,
    options,
    answer: answer ? answer.id : "",
    note: input.note,
    citation: input.citation,
  };
}

export function buildStudio(subject: Workspace, topic: string): Studio {
  const page = 14 + (digest(`${subject.id}:${topic}`) % 180);
  const citation: Citation = { source: `${subject.code} · ${subject.source}`, page };
  const claim = sentence(lower(subject.summary));
  const id = `${subject.id}-${digest(topic)}`;

  const explanation: Explanation[] = [
    {
      depth: "plain",
      body: `${topic} is one answer to the question ${subject.code} keeps asking — ${claim}. Open page ${page} of ${subject.source} and put its claim in a single sentence. If you cannot, ${topic} is still a heading rather than a note.`,
      citation,
    },
    {
      depth: "standard",
      body: `${subject.summary} So ${topic} is not the whole of ${subject.title}; it is the part of it you can defend from page ${page}. That paragraph makes the claim and its qualification together, and a note that keeps only the claim reads as a summary.`,
      citation,
    },
    {
      depth: "deeper",
      body: `What page ${page} does not settle is the step after ${topic}. Name the account the passage rules out, then say what would have to be true for that account to survive. That second move — the one the note usually skips — is what the seminar question is actually asking.`,
      citation,
    },
  ];

  const quiz: QuizQuestion[] = [
    quizItem({
      id: `${id}-q1`,
      prompt: `On page ${page} of ${subject.source}, what is being claimed about ${topic}?`,
      correct: `That ${topic} is a decision about what counts as evidence, so it can be argued with.`,
      wrong: [
        `That ${topic} was settled before this course began.`,
        `That ${topic} is only a question of naming.`,
        `That ${topic} carries over unchanged to the other subjects.`,
      ],
      seed: digest(`${topic}:q1`),
      note: "The claim and its qualification sit in the same paragraph.",
      citation,
    }),
    quizItem({
      id: `${id}-q2`,
      prompt: `Which note on ${topic} would ${subject.code} mark as a summary rather than an explanation?`,
      correct: "One that restates the reading without saying which account it belongs to.",
      wrong: [
        "One that quotes the passage before interpreting it.",
        "One that disagrees with the reading and gives the reason.",
        "One that sets two of the course's accounts against each other.",
      ],
      seed: digest(`${topic}:q2`),
      note: "What the course marks is whether the note names the account it comes from.",
      citation,
    }),
    quizItem({
      id: `${id}-q3`,
      prompt: `You have to defend your note on ${topic} in a seminar. What comes first?`,
      correct: "The passage, quoted, before any interpretation of it.",
      wrong: [
        "The conclusion, then the evidence gathered for it.",
        "The objections, then your own position.",
        "A definition, then an example from outside the course.",
      ],
      seed: digest(`${topic}:q3`),
      note: `Page ${page} is the passage you would be asked to read aloud first.`,
      citation,
    }),
  ];

  const cards: Flashcard[] = [
    {
      id: `${id}-c1`,
      front: `${topic} — the claim, in one sentence.`,
      back: `That ${topic} is a decision about evidence made on page ${page}, and that the decision can be argued with.`,
      citation,
    },
    {
      id: `${id}-c2`,
      front: `${topic} — which account does page ${page} rule out?`,
      back: `The one that treats ${topic} as settled before the course began.`,
      citation,
    },
    {
      id: `${id}-c3`,
      front: `${topic} — what counts as a summary here?`,
      back: "A restatement that never names the account it belongs to.",
      citation,
    },
    {
      id: `${id}-c4`,
      front: `${topic} — what does the reading leave open?`,
      back: "The step after the claim: what would have to be true for the ruled-out account to survive.",
      citation,
    },
  ];

  const adaptation: AdaptationRow[] = [
    {
      label: "Starting point",
      value: "Recall, not argument",
      note: `First pass on ${topic}: say the claim in your own words. Miss it and the same card returns unchanged.`,
    },
    {
      label: "Retires first",
      value: `${topic} · recall`,
      note: "Two correct answers in a row and this question leaves the rotation.",
    },
    {
      label: "Returns first",
      value: `${topic} · the qualification`,
      note: "The step most notes drop, so the missed card comes back before anything new is added.",
    },
    {
      label: "Next question",
      value: "One level deeper",
      note: `Every result moves the next ${topic} question; nothing is scored, and nothing leaves this device.`,
    },
  ];

  return { subject, topic, citation, explanation, quiz, cards, adaptation };
}

export function sessionLine(answered: number, correct: number): string {
  if (answered === 0) {
    return "Answer a quiz question above and this order starts moving with your results.";
  }

  if (correct === answered) {
    return `${answered} of ${answered} right. The recall card starts retiring; the qualification card comes back last.`;
  }

  return `${correct} of ${answered} right. The question you missed returns before anything new is added.`;
}
