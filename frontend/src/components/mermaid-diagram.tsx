import mermaid from "mermaid";
import { use } from "react";

mermaid.initialize({
  startOnLoad: false,
  securityLevel: "strict",
  suppressErrorRendering: true,
  theme: "base",
  themeVariables: {
    darkMode: true,
    background: "#18181b",
    primaryColor: "#27272a",
    primaryTextColor: "#f4f4f5",
    primaryBorderColor: "#71717a",
    lineColor: "#a1a1aa",
    secondaryColor: "#27272a",
    tertiaryColor: "#18181b",
    edgeLabelBackground: "#18181b",
    fontFamily: "ui-sans-serif, system-ui, sans-serif",
    fontSize: "14px",
    dropShadow: "none",
  },
  flowchart: { useMaxWidth: false, nodeSpacing: 32, rankSpacing: 40, padding: 12 },
  sequence: { useMaxWidth: false },
  timeline: { useMaxWidth: false },
  state: { useMaxWidth: false },
  mindmap: { useMaxWidth: false },
});

const drawings = new Map<string, Promise<string | undefined>>();

async function draw(source: string, id: string): Promise<string | undefined> {
  try {
    const isValid = await mermaid.parse(source, { suppressErrors: true });
    if (isValid === false) return undefined;
    const { svg } = await mermaid.render(id, source);
    return svg;
  } catch {
    return undefined;
  }
}

function drawOnce(source: string): Promise<string | undefined> {
  let drawing = drawings.get(source);
  if (drawing === undefined) {
    drawing = draw(source, `answer-diagram-${drawings.size + 1}`);
    drawings.set(source, drawing);
  }
  return drawing;
}

export default function MermaidDiagram({ source }: { source: string }) {
  const svg = use(drawOnce(source));

  if (svg === undefined) {
    return (
      <figure className="flex flex-col gap-2">
        <figcaption className="text-xs text-zinc-400">This diagram could not be drawn.</figcaption>
        <pre>
          <code>{source}</code>
        </pre>
      </figure>
    );
  }

  return (
    <div
      className="w-fit max-w-full overflow-x-auto rounded-lg border border-zinc-700/70 bg-zinc-900 p-4 scheme-dark [&_svg]:block"
      dangerouslySetInnerHTML={{ __html: svg }}
    />
  );
}
