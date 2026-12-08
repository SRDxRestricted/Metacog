import { Fragment } from "react";
import type { ReactNode } from "react";

/**
 * Renders an answer as the light Markdown the knowledge prompt asks for.
 *
 * The model is told to answer with a short opening sentence, `- ` bullets with a
 * bold lead-in, `**bold**` term names and blank lines between paragraphs. This
 * turns exactly that subset into elements — paragraphs, unordered and ordered
 * lists, bold runs — and shows anything else as plain text, so a message can
 * never inject markup the page did not expect. Citations such as
 * `[Source: handbook, Page: 4]` are plain text and stay inline, where the
 * sentence that uses them put them.
 */

type Block =
  | { kind: "paragraph"; lines: string[] }
  | { kind: "bullets"; items: string[] }
  | { kind: "numbers"; items: string[] };

const BULLET = /^\s*[-*•]\s+(.*)$/;
const NUMBER = /^\s*\d+[.)]\s+(.*)$/;

/** A verified citation, kept on one line so it never splits across two. */
const CITATION = /(\[Source:[^\]]*\])/g;

/** Split the answer into paragraphs and lists, one block per run of lines. */
function toBlocks(text: string): Block[] {
  const blocks: Block[] = [];
  let current: Block | null = null;

  for (const line of text.replace(/\r\n?/g, "\n").split("\n")) {
    const bullet = line.match(BULLET);
    const number = line.match(NUMBER);

    if (!line.trim()) {
      current = null;
      continue;
    }

    if (bullet) {
      if (current?.kind !== "bullets") {
        current = { kind: "bullets", items: [] };
        blocks.push(current);
      }
      current.items.push(bullet[1]);
      continue;
    }

    if (number) {
      if (current?.kind !== "numbers") {
        current = { kind: "numbers", items: [] };
        blocks.push(current);
      }
      current.items.push(number[1]);
      continue;
    }

    if (current?.kind !== "paragraph") {
      current = { kind: "paragraph", lines: [] };
      blocks.push(current);
    }
    current.lines.push(line.trim());
  }

  return blocks;
}

/** `**bold**` runs and unbreakable citations, with everything else as text. */
function inline(text: string, key: string): ReactNode[] {
  return text.split(/(\*\*[^*]+\*\*)/g).map((part, index) => {
    if (part.length > 4 && part.startsWith("**") && part.endsWith("**")) {
      return (
        <strong key={`${key}-${index}`} className="font-semibold text-bone">
          {part.slice(2, -2)}
        </strong>
      );
    }

    return (
      <Fragment key={`${key}-${index}`}>
        {part.split(CITATION).map((chunk, chunkIndex) =>
          chunk.startsWith("[Source:") && chunk.endsWith("]") ? (
            <span key={chunkIndex} className="whitespace-nowrap">
              {chunk}
            </span>
          ) : (
            <Fragment key={chunkIndex}>{chunk}</Fragment>
          ),
        )}
      </Fragment>
    );
  });
}

export function RichText({ text, className = "" }: { text: string; className?: string }) {
  return (
    <div className={className}>
      {toBlocks(text).map((block, index) => {
        if (block.kind === "paragraph") {
          return (
            <p key={index} className={index === 0 ? "" : "mt-3"}>
              {inline(block.lines.join(" "), `p${index}`)}
            </p>
          );
        }

        const ordered = block.kind === "numbers";

        return (
          <ul
            key={index}
            className={`mt-3 space-y-2 pl-4 ${ordered ? "list-decimal" : "list-disc"} marker:text-sand`}
          >
            {block.items.map((item, itemIndex) => (
              <li key={itemIndex} className="pl-1">
                {inline(item, `b${index}-${itemIndex}`)}
              </li>
            ))}
          </ul>
        );
      })}
    </div>
  );
}
