"use client";

// Inline citation marker rendered by MarkdownAnswer wherever "[n]" appeared
// in the model's raw text. Clicking it jumps to and flashes the matching
// source badge below the message — the visual link between "the model said
// this" and "here's exactly where to check" that plain [n] text doesn't give
// you. messageId scopes the DOM id so citation numbers don't collide between
// different messages that both have a "[1]".
export function CitationPill({
  n,
  messageId,
}: {
  n: number;
  messageId: string;
}) {
  function handleClick(e: React.MouseEvent) {
    e.preventDefault();
    const target = document.getElementById(`source-${messageId}-${n}`);
    if (!target) return;
    target.scrollIntoView({ behavior: "smooth", block: "center" });
    target.classList.add("citation-flash");
    window.setTimeout(() => target.classList.remove("citation-flash"), 900);
  }

  return (
    <sup>
      <button
        type="button"
        onClick={handleClick}
        className="mx-0.5 inline-flex h-4 min-w-4 cursor-pointer items-center justify-center rounded-full bg-primary/15 px-1 text-[10px] font-medium leading-none text-primary no-underline transition-colors hover:bg-primary/25"
        aria-label={`Jump to source ${n}`}
      >
        {n}
      </button>
    </sup>
  );
}
