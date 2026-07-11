import { visit } from "unist-util-visit";
import type { Root, Text, PhrasingContent } from "mdast";

// Matches the rag.py citation grammar exactly: consecutive [n] markers like
// "[1]" or "[2][3]" (see CITATION_RE in rag.py). Captures just the digits.
const CITATION_RE = /\[(\d+)\]/g;

// A citation-aware mdast node. `hName`/`hProperties` are the standard
// mdast-to-hast bridge: react-markdown's `components` map picks up any node
// whose hName matches a key, exactly like it does for built-in tags (p, li,
// ...). This is the same mechanism remark-gfm uses for its own custom nodes.
interface CitationNode {
  type: "citation";
  n: number;
  data: { hName: string; hProperties: { n: number } };
}

/**
 * remark plugin: turns literal "[1]" text inside an answer into a distinct
 * mdast node instead of plain text, so react-markdown can render each one as
 * a styled, clickable pill (see CitationPill) instead of bracket characters.
 * Runs on every text node in the tree — citations can appear inside a
 * paragraph, a list item, anywhere prose can.
 */
export function remarkCitations() {
  return (tree: Root) => {
    visit(tree, "text", (node: Text, index, parent) => {
      if (index === undefined || !parent) return;
      if (!CITATION_RE.test(node.value)) return;
      CITATION_RE.lastIndex = 0;

      const out: (Text | CitationNode)[] = [];
      let last = 0;
      let match: RegExpExecArray | null;

      while ((match = CITATION_RE.exec(node.value))) {
        if (match.index > last) {
          out.push({ type: "text", value: node.value.slice(last, match.index) });
        }
        out.push({
          type: "citation",
          n: Number(match[1]),
          data: { hName: "citation", hProperties: { n: Number(match[1]) } },
        });
        last = match.index + match[0].length;
      }
      if (last < node.value.length) {
        out.push({ type: "text", value: node.value.slice(last) });
      }

      parent.children.splice(index, 1, ...(out as PhrasingContent[]));
      return index + out.length; // skip past what we just inserted
    });
  };
}
