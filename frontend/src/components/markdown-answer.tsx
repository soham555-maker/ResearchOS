"use client";

import ReactMarkdown, { type Components } from "react-markdown";
import remarkGfm from "remark-gfm";
import remarkMath from "remark-math";
import rehypeKatex from "rehype-katex";
import "katex/dist/katex.min.css";
import { remarkCitations } from "@/lib/remark-citations";
import { CitationPill } from "@/components/citation-pill";

// Renders an assistant answer as formatted markdown (bold, lists, headings,
// code, tables via remark-gfm, LaTeX math via remark-math + rehype-katex)
// with inline "[n]" citations swapped for clickable pills (remarkCitations,
// see that file for how the swap works). The system prompt (rag.py) asks the
// model for exactly this: Markdown text + $...$/$$...$$ for all math, never
// plain-text formulas or ASCII diagrams — remark-math is what turns that
// convention into real rendered equations instead of literal dollar signs.
// Every element override uses opacity-scaled `currentColor`-adjacent classes
// (bg-foreground/10, border-foreground/15, ...) rather than fixed grays, so
// this renders correctly on both the user's primary-colored bubble and the
// assistant's muted bubble without a separate dark-mode pass.
export function MarkdownAnswer({
  content,
  messageId,
}: {
  content: string;
  messageId: string;
}) {
  const components: Components = {
    p: ({ children }) => <p className="mb-2 leading-relaxed last:mb-0">{children}</p>,
    strong: ({ children }) => <strong className="font-semibold">{children}</strong>,
    em: ({ children }) => <em className="italic">{children}</em>,
    ul: ({ children }) => (
      <ul className="mb-2 list-disc space-y-1 pl-5 last:mb-0">{children}</ul>
    ),
    ol: ({ children }) => (
      <ol className="mb-2 list-decimal space-y-1 pl-5 last:mb-0">{children}</ol>
    ),
    li: ({ children }) => <li className="leading-relaxed">{children}</li>,
    h1: ({ children }) => <h3 className="mb-1.5 mt-3 text-base font-semibold first:mt-0">{children}</h3>,
    h2: ({ children }) => <h3 className="mb-1.5 mt-3 text-base font-semibold first:mt-0">{children}</h3>,
    h3: ({ children }) => <h4 className="mb-1 mt-2.5 text-sm font-semibold first:mt-0">{children}</h4>,
    a: ({ children, href }) => (
      <a
        href={href}
        target="_blank"
        rel="noopener noreferrer"
        className="underline underline-offset-2 hover:opacity-80"
      >
        {children}
      </a>
    ),
    blockquote: ({ children }) => (
      <blockquote className="mb-2 border-l-2 border-foreground/20 pl-3 italic text-foreground/80 last:mb-0">
        {children}
      </blockquote>
    ),
    code: ({ children, className }) => {
      const isBlock = className?.includes("language-");
      return isBlock ? (
        <code className={className}>{children}</code>
      ) : (
        <code className="rounded bg-foreground/10 px-1 py-0.5 font-mono text-[0.85em]">
          {children}
        </code>
      );
    },
    pre: ({ children }) => (
      <pre className="mb-2 overflow-x-auto rounded-md bg-foreground/10 p-3 text-xs last:mb-0">
        {children}
      </pre>
    ),
    table: ({ children }) => (
      <div className="mb-2 overflow-x-auto last:mb-0">
        <table className="w-full border-collapse text-xs">{children}</table>
      </div>
    ),
    th: ({ children }) => (
      <th className="border border-foreground/15 bg-foreground/5 px-2 py-1 text-left font-semibold">
        {children}
      </th>
    ),
    td: ({ children }) => (
      <td className="border border-foreground/15 px-2 py-1">{children}</td>
    ),
    hr: () => <hr className="my-3 border-foreground/15" />,
    // Custom node produced by remarkCitations — see that file's docstring.
    // @ts-expect-error react-markdown's Components type only knows standard
    // HTML tags; "citation" is a custom hName we inject ourselves.
    citation: ({ n }: { n: number }) => (
      <CitationPill n={n} messageId={messageId} />
    ),
  };

  return (
    <div className="text-sm [&_.katex]:text-[1em]">
      <ReactMarkdown
        remarkPlugins={[remarkGfm, remarkMath, remarkCitations]}
        rehypePlugins={[rehypeKatex]}
        components={components}
      >
        {content}
      </ReactMarkdown>
    </div>
  );
}
