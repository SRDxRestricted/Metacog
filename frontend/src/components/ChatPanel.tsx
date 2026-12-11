import { useEffect, useId, useRef, useState } from "react";
import type { FormEvent } from "react";
import type { ChatMessage } from "../lib/workspaces";
import { FIELD_CLASS } from "./primitives";
import { RichText } from "./RichText";

/**
 * The answer without its inline `[Source: …]` citations. Each one is shown
 * once, in the list under the answer, so the same page is not named a dozen
 * times inside the text.
 */
function withoutCitations(text: string): string {
  return text
    .replace(/\[Source:[^\]]*\]/g, "")
    .split(/\r?\n/)
    .map((line) => line.replace(/[ \t]{2,}/g, " ").trimEnd())
    .join("\n")
    .trim();
}

type ChatPanelProps = {
  eyebrow: string;
  title: string;
  scope: string;
  messages: ChatMessage[];
  pending: boolean;
  suggestions: string[];
  onSend: (text: string) => void;
  className?: string;
};

export function ChatPanel({
  eyebrow,
  title,
  scope,
  messages,
  pending,
  suggestions,
  onSend,
  className = "",
}: ChatPanelProps) {
  const [draft, setDraft] = useState("");
  const inputId = useId();
  const list = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const node = list.current;

    if (node) {
      node.scrollTop = node.scrollHeight;
    }
  }, [messages.length, pending]);

  const submit = (event: FormEvent<HTMLFormElement>) => {
    event.preventDefault();

    if (!draft.trim() || pending) {
      return;
    }

    onSend(draft);
    setDraft("");
  };

  return (
    <div className={`flex min-h-0 flex-col border border-sand/25 bg-espresso/40 ${className}`}>
      <div className="flex items-start justify-between gap-4 border-b border-sand/25 px-5 py-4">
        <div>
          <p className="font-mono text-[9px] uppercase tracking-[0.3em] text-sand">{eyebrow}</p>
          <p className="mt-1.5 font-display text-xl leading-tight text-bone">{title}</p>
        </div>
        <p className="flex items-center gap-2 font-mono text-[9px] uppercase tracking-[0.24em] text-taupe">
          <span
            aria-hidden="true"
            className={`h-1.5 w-1.5 rounded-full ${pending ? "bg-sand" : "bg-cream"}`}
          />
          {pending ? "Reading" : "Grounded"}
        </p>
      </div>

      <p className="border-b border-sand/20 px-5 py-3 text-[12px] leading-relaxed text-taupe">
        {scope}
      </p>

      <div
        ref={list}
        aria-live="polite"
        className="min-h-0 flex-1 space-y-5 overflow-y-auto px-5 py-6"
      >
        {messages.map((message) =>
          message.role === "user" ? (
            <div
              key={message.id}
              className="ml-auto max-w-[85%] bg-cream px-4 py-3 text-sm leading-relaxed text-ink"
            >
              {message.text}
            </div>
          ) : (
            <div key={message.id} className="max-w-[92%]">
              <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-sand">
                {message.answered === false ? "Metacog · general knowledge" : "Metacog · cited"}
              </p>
              <RichText
                text={withoutCitations(message.text)}
                className="mt-2 text-sm leading-[1.7] text-bone/90"
              />
              {message.answered !== false && message.sources && message.sources.length > 0 ? (
                <ul className="mt-3 space-y-1">
                  {message.sources
                    .filter(
                      (source, index, all) =>
                        all.findIndex(
                          (row) => row.label === source.label && row.page === source.page,
                        ) === index,
                    )
                    .map((source) => (
                    <li
                      key={`${message.id}-${source.label}-${source.page}`}
                      className="font-mono text-[10px] leading-relaxed text-cream/85"
                    >
                      [Source: {source.label}, Page: {source.page}]
                    </li>
                  ))}
                </ul>
              ) : null}
            </div>
          ),
        )}

        {pending ? (
          <div className="flex items-center gap-3 font-mono text-[9px] uppercase tracking-[0.26em] text-sand">
            <span aria-hidden="true" className="flex gap-1">
              <span className="h-1 w-1 animate-pulse rounded-full bg-sand" />
              <span className="h-1 w-1 animate-pulse rounded-full bg-sand [animation-delay:150ms]" />
              <span className="h-1 w-1 animate-pulse rounded-full bg-sand [animation-delay:300ms]" />
            </span>
            Reading your sources
          </div>
        ) : null}

        {messages.length <= 1 && !pending ? (
          <div className="border-t border-sand/20 pt-5">
            <p className="font-mono text-[9px] uppercase tracking-[0.28em] text-taupe">Try asking</p>
            <div className="mt-3 flex flex-wrap gap-2">
              {suggestions.map((suggestion) => (
                <button
                  key={suggestion}
                  type="button"
                  onClick={() => onSend(suggestion)}
                  className="border border-sand/30 px-3 py-2 text-left text-[12px] leading-snug text-taupe transition-colors duration-300 hover:border-cream/60 hover:text-bone"
                >
                  {suggestion}
                </button>
              ))}
            </div>
          </div>
        ) : null}
      </div>

      <form onSubmit={submit} className="border-t border-sand/25 p-4">
        <div className="flex items-center gap-2">
          <label htmlFor={inputId} className="sr-only">
            Ask Metacog
          </label>
          <input
            id={inputId}
            type="text"
            autoComplete="off"
            value={draft}
            onChange={(event) => setDraft(event.target.value)}
            placeholder="Ask a question…"
            className={`${FIELD_CLASS} min-w-0 flex-1`}
          />
          <button
            type="submit"
            disabled={!draft.trim() || pending}
            className="flex h-[46px] w-[46px] shrink-0 items-center justify-center bg-cream text-lg text-ink transition-colors duration-300 hover:bg-linen disabled:cursor-not-allowed disabled:bg-cream/40"
          >
            <span className="sr-only">Send</span>
            <span aria-hidden="true">→</span>
          </button>
        </div>
        <p className="mt-3 font-mono text-[9px] uppercase tracking-[0.24em] text-taupe/80">
          Every answer names its document and page
        </p>
      </form>
    </div>
  );
}
