import { Button } from "@base-ui/react";
import type {
  BlockNode,
  InlineNode,
  ListItemNode,
  MarkdownDocument,
  MarkdownExtension,
  ParagraphNode,
  TableCellNode,
} from "@tanstack/markdown";
import { streamingMarkdownExtension } from "@tanstack/markdown/extensions/streaming";
import { Markdown, type MarkdownComponents } from "@tanstack/markdown/react";
import {
  experimental_streamedQuery as streamedQuery,
  queryOptions,
  useQuery,
} from "@tanstack/react-query";
import { Link } from "@tanstack/react-router";
import { CircleAlert, LoaderCircle, Search, Sparkles } from "lucide-react";
import { Children, createContext, lazy, Suspense, use, useMemo, type ReactNode } from "react";

import { LoadingBorder } from "#/components/loading-border";
import { MATH_SEGMENT_PATTERN, MathText } from "#/components/math-text";
import { FigureImage } from "#/components/search-result";
import { documentUrl, streamAnswer, type AnswerEvent, type Candidate } from "#/utils/api";
import { parseAnswerChart, parseAnswerQuote, parseFollowUpQuestions } from "#/utils/schemas";

interface Answer {
  sources: Candidate[];
  text: string;
  errorMessage: string | null;
}

const emptyAnswer: Answer = { sources: [], text: "", errorMessage: null };

const CITATION_PATTERN = /^\[(E\d+(?:[,;]\s*E\d+)*)\]/;
const CITED_NUMBER_PATTERN = /\bE(\d+)\b/g;
const LOCATOR_PATTERN = /^(?:Table|Figure|Fig\.)\s*([A-Z]?\d+)/i;
const TITLE_WORD_PATTERN = /(?:\$[^$]+\$|\S)+/g;
const TERMINAL_PUNCTUATION_PATTERN = /[.!?…]$/;
const LEADING_ARTICLE_PATTERN = /^(?:a|an|the)\s+/i;
const MINOR_WORDS = new Set([
  "a",
  "an",
  "the",
  "and",
  "but",
  "for",
  "nor",
  "or",
  "so",
  "yet",
  "about",
  "above",
  "across",
  "after",
  "against",
  "along",
  "among",
  "around",
  "as",
  "at",
  "before",
  "behind",
  "below",
  "beneath",
  "beside",
  "between",
  "beyond",
  "by",
  "despite",
  "during",
  "except",
  "from",
  "in",
  "inside",
  "into",
  "like",
  "near",
  "of",
  "off",
  "on",
  "onto",
  "out",
  "outside",
  "over",
  "per",
  "since",
  "than",
  "through",
  "to",
  "toward",
  "towards",
  "under",
  "until",
  "up",
  "upon",
  "versus",
  "via",
  "with",
  "within",
  "without",
]);
const SUBTITLE_BOUNDARY_PATTERN = /[:.?!]$/;
const NON_LETTER_PATTERN = /[^\p{L}]/gu;
const FIRST_LETTER_PATTERN = /\p{L}/u;
const LATER_CAPITAL_PATTERN = /\p{Lu}/u;
const MAX_SHORT_TITLE_WORDS = 4;
const SUBTITLE_SEPARATOR_PATTERN = /:\s/;
const TRAILING_PUNCTUATION_PATTERN = /[,;:]$/;
const MAX_RUN_IN_QUOTE_WORDS = 40;
const QUOTATION_MARK_EDGE_PATTERN = /^["“”]+|["“”]+$/g;
const TABLE_TITLE_PATTERN = /^Table\s*\d*\s*[.:]\s*(.+)$/i;
const SOURCE_NOTE_PATTERN = /^Source:/i;
const FIGURE_CAPTION_PATTERN = /^(?:Fig\.|Figure)\s*\d*\s*[.:]?\s*/i;
const SENTENCE_END_PATTERN = /[.!?]["”’)]*$/;
const MLA_MONTHS = [
  "Jan.",
  "Feb.",
  "Mar.",
  "Apr.",
  "May",
  "June",
  "July",
  "Aug.",
  "Sept.",
  "Oct.",
  "Nov.",
  "Dec.",
];

// The title that names each paper in a citation, by document id.
type CitedWorks = Map<string, string>;

interface CitedSource {
  number: number;
  source: Candidate;
}

interface AnswerSourcesContextValue {
  sources: Candidate[];
  works: CitedWorks;
}

const MATH_TAG_NAME = "md-math";
const DISPLAY_MATH_PATTERN = /^\$\$((?:[^$\\]|\\[\s\S])+?)\$\$/;
const INLINE_MATH_PATTERN = /^\$(?!\s)((?:[^$\\\n]|\\.)+?)(?<!\s)\$(?!\d)/;
const BLOCK_MATH_DELIMITERS = [
  { open: "$$", close: "$$" },
  { open: "\\[", close: "\\]" },
];

const MathFormula = lazy(() => import("#/components/math-formula"));

function AnswerMath({ tex, mode }: { tex: string; mode: string }) {
  return (
    <Suspense fallback={<code>{tex}</code>}>
      <MathFormula tex={tex} isDisplay={mode === "display"} />
    </Suspense>
  );
}

const SOURCE_LINK_NAME = "source-link";
const FIGURE_TAG_NAME = "md-figure";
const TABLE_TAG_NAME = "md-table";
const VISUAL_FIGURE_TAG_NAME = "md-visual-figure";
const DIAGRAM_TAG_NAME = "md-diagram";
const CHART_TAG_NAME = "md-chart";
const QUOTE_TAG_NAME = "md-quote";
const FOLLOW_UPS_TAG_NAME = "md-follow-ups";
const VISUAL_TAG_NAMES: Partial<Record<string, string>> = {
  mermaid: DIAGRAM_TAG_NAME,
  chart: CHART_TAG_NAME,
  quote: QUOTE_TAG_NAME,
  followups: FOLLOW_UPS_TAG_NAME,
};
const HIDDEN_WHILE_STREAMING = new Set(["quote", "followups"]);
const QUOTE_EDGE_PATTERN = /^["'“”‘’….\s]+|["'“”‘’….\s]+$/g;
const FENCE_OPENING_PATTERN = /^```([a-z]+)$/;
const FENCE_CLOSING = "```";

const MermaidDiagram = lazy(() => import("#/components/mermaid-diagram"));
const AnswerChart = lazy(() => import("#/components/answer-chart"));

function VisualSource({ source }: { source: string }) {
  return (
    <pre>
      <code>{source}</code>
    </pre>
  );
}

function AnswerDiagram({ source }: { source: string }) {
  return (
    <Suspense fallback={<VisualSource source={source} />}>
      <MermaidDiagram source={source} />
    </Suspense>
  );
}

function AnswerChartBlock({ source }: { source: string }) {
  return (
    <Suspense fallback={<VisualSource source={source} />}>
      <AnswerChart source={source} />
    </Suspense>
  );
}

const AnswerSourcesContext = createContext<AnswerSourcesContextValue>({
  sources: [],
  works: new Map(),
});

function withPeriod(element: string): string {
  return TERMINAL_PUNCTUATION_PATTERN.test(element) ? element : `${element}.`;
}

function capitalizeFirstLetter(text: string): string {
  const index = text.search(FIRST_LETTER_PATTERN);
  if (index === -1) return text;
  return `${text.slice(0, index)}${text.charAt(index).toUpperCase()}${text.slice(index + 1)}`;
}

function isMinorWord(word: string): boolean {
  return MINOR_WORDS.has(word.toLowerCase().replaceAll(NON_LETTER_PATTERN, ""));
}

function mlaTitleCase(title: string): string {
  const isAllCapitals = title === title.toUpperCase() && title !== title.toLowerCase();
  const words = title.match(TITLE_WORD_PATTERN) ?? [];
  return words
    .map((printedWord, index) => {
      if (printedWord.includes("$")) return printedWord;
      const word = isAllCapitals ? printedWord.toLowerCase() : printedWord;
      if (!isAllCapitals && LATER_CAPITAL_PATTERN.test(word.slice(1))) return word;
      const previousWord = words[index - 1];
      const startsSubtitle =
        previousWord !== undefined && SUBTITLE_BOUNDARY_PATTERN.test(previousWord);
      const isEdge = index === 0 || index === words.length - 1 || startsSubtitle;
      if (!isEdge && isMinorWord(word)) return word.toLowerCase();
      return word.split("-").map(capitalizeFirstLetter).join("-");
    })
    .join(" ");
}

function shortTitle(title: string): string {
  const mainTitle = title.split(SUBTITLE_SEPARATOR_PATTERN)[0] ?? title;
  const words = mainTitle.match(TITLE_WORD_PATTERN) ?? [];
  if (words.length <= MAX_SHORT_TITLE_WORDS) return mainTitle;
  const kept = words.slice(0, MAX_SHORT_TITLE_WORDS);
  while (kept.length > 1 && isMinorWord(kept.at(-1) ?? "")) kept.pop();
  return kept.join(" ").replace(TRAILING_PUNCTUATION_PATTERN, "");
}

function uniqueWorks(sources: Candidate[]): Candidate[] {
  const seenDocumentIds = new Set<string>();
  return sources.filter((source) => {
    if (seenDocumentIds.has(source.document_id)) return false;
    seenDocumentIds.add(source.document_id);
    return true;
  });
}

function citedWorks(sources: Candidate[]): CitedWorks {
  const titles = uniqueWorks(sources).map((source) => {
    const title = mlaTitleCase(source.document_title);
    return { documentId: source.document_id, title, short: shortTitle(title) };
  });
  return new Map(
    titles.map(({ documentId, title, short }) => {
      const isUnique = titles.filter((other) => other.short === short).length === 1;
      return [documentId, isUnique ? short : title];
    }),
  );
}

/** Where a table or figure is in its paper, such as "table 4", if its caption says so. */
function sourceLocator(source: Candidate): string | undefined {
  if (source.type === "text") return undefined;
  const number = LOCATOR_PATTERN.exec(source.content)?.[1];
  if (number === undefined) return undefined;
  return source.type === "table" ? `table ${number}` : `fig. ${number}`;
}

/** An MLA citation of one paper without its parentheses, such as “Short Title,” table 4, fig. 2. */
function citationLabel(sources: Candidate[], works: CitedWorks): string {
  const [first] = sources;
  if (first === undefined) return "";
  const title = works.get(first.document_id) ?? first.document_title;
  const locators = [...new Set(sources.map(sourceLocator).filter((locator) => locator))];
  if (locators.length === 0) return `“${title}”`;
  return `“${title},” ${locators.join(", ")}`;
}

function SourceLink({ source, children }: { source: Candidate; children: ReactNode }) {
  return (
    <a
      href={documentUrl(source.document_id)}
      target="_blank"
      rel="noreferrer"
      title={`Open ${source.document_title}`}
      className="font-medium text-green-300"
    >
      {children}
    </a>
  );
}

function InTextCitation({ source }: { source: Candidate }) {
  const { works } = use(AnswerSourcesContext);

  return (
    <SourceLink source={source}>
      (<MathText text={citationLabel([source], works)} />)
    </SourceLink>
  );
}

function AnswerFigure({ number, figureNumber }: { number: string; figureNumber: string }) {
  const source = use(AnswerSourcesContext).sources[Number(number) - 1];
  if (source?.type !== "figure") return null;
  const caption = source.content.replace(FIGURE_CAPTION_PATTERN, "").replace(/\.$/, "");

  return (
    <figure className="flex flex-col gap-2">
      <a
        href={documentUrl(source.document_id)}
        target="_blank"
        rel="noreferrer"
        title={`Open ${source.document_title}`}
        className="w-fit max-w-full rounded-lg focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-green-400"
      >
        <FigureImage candidate={source} />
      </a>
      <figcaption className="max-w-prose text-sm leading-7 text-zinc-300">
        Fig. {figureNumber}. {caption && <MathText text={`${caption} `} />}
        <InTextCitation source={source} />.
      </figcaption>
    </figure>
  );
}

function AnswerTable({
  number,
  title,
  children,
}: {
  number: string;
  title: string;
  children?: ReactNode;
}) {
  const [table, sourceNote] = Children.toArray(children);

  return (
    <figure className="flex flex-col gap-1">
      <figcaption className="text-sm leading-7 text-zinc-300">
        <span className="block">Table {number}</span>
        <span className="block">{mlaTitleCase(title)}</span>
      </figcaption>
      {table}
      {sourceNote && (
        <div className="text-sm leading-7 text-zinc-300 [&>p]:indent-0">{sourceNote}</div>
      )}
    </figure>
  );
}

function AnswerVisualFigure({
  figureNumber,
  children,
}: {
  figureNumber: string;
  children?: ReactNode;
}) {
  const [visual, caption] = Children.toArray(children);

  return (
    <figure className="flex flex-col gap-2">
      {visual}
      <figcaption className="max-w-prose text-sm leading-7 text-zinc-300 [&>p]:inline [&>p]:indent-0">
        Fig. {figureNumber}. {caption}
      </figcaption>
    </figure>
  );
}

function normalizeForQuoteMatch(text: string): string {
  return text
    .normalize("NFKC")
    .replaceAll(/[‘’]/g, "'")
    .replaceAll(/[“”]/g, '"')
    .replaceAll(/[‐‑‒–—]/g, "-")
    .replaceAll(/\s+/g, " ")
    .toLowerCase()
    .trim();
}

function AnswerQuote({ source: quoteJson }: { source: string }) {
  const { sources } = use(AnswerSourcesContext);
  const quote = parseAnswerQuote(quoteJson);
  const quotedSource = quote === undefined ? undefined : sources[quote.source - 1];
  if (quote === undefined || quotedSource === undefined) return null;
  const quotedText = normalizeForQuoteMatch(quote.text.replaceAll(QUOTE_EDGE_PATTERN, ""));
  if (quotedText === "" || !normalizeForQuoteMatch(quotedSource.content).includes(quotedText)) {
    return null;
  }

  if (quote.text.split(/\s+/).length > MAX_RUN_IN_QUOTE_WORDS) {
    return (
      <blockquote>
        {quote.text.replaceAll(QUOTATION_MARK_EDGE_PATTERN, "")}{" "}
        <InTextCitation source={quotedSource} />
      </blockquote>
    );
  }
  return (
    <p>
      “{quote.text.replaceAll(QUOTE_EDGE_PATTERN, "")}” <InTextCitation source={quotedSource} />.
    </p>
  );
}

function FollowUpQuestions({ source: questionsJson }: { source: string }) {
  const questions = parseFollowUpQuestions(questionsJson);
  if (questions === undefined) return null;

  return (
    <nav aria-label="Follow-up questions" className="flex flex-col gap-2 pt-4 font-sans">
      <p className="text-xs font-medium text-zinc-400">Search next</p>
      <div className="flex flex-wrap gap-2">
        {questions.map((question) => (
          <Link
            key={question}
            to="/search"
            search={{ q: question }}
            className="inline-flex items-center gap-2 rounded-full border border-zinc-600 px-3 py-1 text-sm leading-6 text-zinc-200 transition-colors hover:border-green-400 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-green-400"
          >
            <Search aria-hidden="true" className="size-3.5 shrink-0 text-zinc-400" />
            {question}
          </Link>
        ))}
      </div>
    </nav>
  );
}

const streamingExtension = streamingMarkdownExtension();

const markdownComponents = {
  h1: "h3",
  h2: "h4",
  h3: "h5",
  h4: "h6",
  h5: "h6",
  [MATH_TAG_NAME]: AnswerMath,
  [FIGURE_TAG_NAME]: AnswerFigure,
  [TABLE_TAG_NAME]: AnswerTable,
  [VISUAL_FIGURE_TAG_NAME]: AnswerVisualFigure,
  [DIAGRAM_TAG_NAME]: AnswerDiagram,
  [CHART_TAG_NAME]: AnswerChartBlock,
  [QUOTE_TAG_NAME]: AnswerQuote,
  [FOLLOW_UPS_TAG_NAME]: FollowUpQuestions,
} satisfies MarkdownComponents;

const answerTextClassName =
  "flex flex-col font-serif text-base leading-8 text-zinc-100 [&>:is(figure,table,pre)]:my-4 [&>p]:indent-12 [&_:is(h3,h4,h5,h6)]:font-semibold [&_:is(h3,h4,h5,h6)]:text-zinc-50 [&_:is(th,td)]:border-y [&_:is(th,td)]:border-zinc-600 [&_:is(th,td)]:px-2 [&_:is(th,td)]:py-1 [&_:is(ul,ol)]:pl-5 [&_a]:underline-offset-2 [&_a:hover]:underline [&_blockquote]:ml-12 [&_code]:rounded [&_code]:bg-zinc-800 [&_code]:px-1 [&_code]:py-0.5 [&_h3]:text-base [&_hr]:border-zinc-700 [&_ol]:list-decimal [&_pre]:overflow-x-auto [&_pre]:rounded-lg [&_pre]:bg-zinc-800 [&_pre]:p-3 [&_pre_code]:p-0 [&_table]:block [&_table]:overflow-x-auto [&_th]:text-left [&_ul]:list-disc";

const buttonClassName =
  "inline-flex w-fit items-center gap-2 rounded-full bg-green-400 px-4 py-2 text-sm font-medium text-zinc-950 transition-colors hover:bg-green-300 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-green-400";

function reduceAnswer(answer: Answer, event: AnswerEvent): Answer {
  switch (event.type) {
    case "sources":
      return { ...answer, sources: event.sources };
    case "delta":
      return { ...answer, text: answer.text + event.text };
    case "done":
      return answer;
    case "error":
      return { ...answer, errorMessage: event.message };
  }
}

function answerQueryOptions(query: string) {
  return queryOptions({
    queryKey: ["answer", query],
    queryFn: streamedQuery({
      streamFn: ({ signal }) => streamAnswer(query, signal),
      reducer: reduceAnswer,
      initialValue: emptyAnswer,
    }),
    staleTime: Infinity,
  });
}

export function useIsReadingSources(query: string): boolean {
  const answerQuery = useQuery({
    ...answerQueryOptions(query),
    select: (answer: Answer): boolean => {
      return answer.text !== "";
    },
  });

  return answerQuery.isFetching && !answerQuery.data;
}

function findCitedSources({ sources, text }: Answer): Candidate[] {
  const numbers = new Set(
    [...text.matchAll(CITED_NUMBER_PATTERN)].map((match) => Number(match[1])),
  );
  return sources.filter((_, index) => numbers.has(index + 1));
}

export function AnswerPanel({ query }: { query: string }) {
  const answerQuery = useQuery(answerQueryOptions(query));
  const answer = answerQuery.data;
  const isStreaming = answerQuery.fetchStatus === "fetching";
  const citedSources = answer ? findCitedSources(answer) : [];

  return (
    <section
      aria-labelledby="answer-heading"
      aria-busy={isStreaming}
      className="relative flex flex-col gap-4 rounded-xl border border-green-400/30 bg-green-400/5 p-5"
    >
      {isStreaming && <LoadingBorder />}
      <h2
        id="answer-heading"
        className="flex items-center gap-2 text-sm font-semibold text-green-300"
      >
        <Sparkles aria-hidden="true" className="size-4" />
        Answer
      </h2>
      {answerQuery.isError ? (
        <>
          <p role="alert" className="flex items-center gap-2 text-sm text-red-400">
            <CircleAlert aria-hidden="true" className="size-4 shrink-0" />
            {answerQuery.error.message}
          </p>
          <Button className={buttonClassName} onClick={() => void answerQuery.refetch()}>
            Try again
          </Button>
        </>
      ) : (
        <>
          {answer?.text ? (
            <AnswerText query={query} text={answer.text} sources={answer.sources} />
          ) : (
            <p className="flex items-center gap-2 text-sm text-zinc-300">
              <LoaderCircle aria-hidden="true" className="size-4 animate-spin" />
              Reading the sources…
            </p>
          )}
          {answer?.errorMessage && (
            <p role="alert" className="flex items-center gap-2 text-sm text-red-400">
              <CircleAlert aria-hidden="true" className="size-4 shrink-0" />
              {answer.errorMessage}
            </p>
          )}
          {citedSources.length > 0 && <AnswerSources sources={citedSources} />}
        </>
      )}
    </section>
  );
}

function textNode(value: string): InlineNode {
  return { type: "text", value };
}

function mathTextNodes(text: string): InlineNode[] {
  return text
    .split(MATH_SEGMENT_PATTERN)
    .map((part, index) => (index % 2 === 1 ? mathNode(part, "inline") : textNode(part)));
}

function parentheticalNodes(citedSources: CitedSource[], works: CitedWorks): InlineNode[] {
  const citedByDocument = Map.groupBy(citedSources, (cited) => cited.source.document_id);
  const children: InlineNode[] = [textNode("(")];
  for (const [documentId, cited] of citedByDocument) {
    if (children.length > 1) children.push(textNode("; "));
    const label = citationLabel(
      cited.map(({ source }) => source),
      works,
    );
    children.push({
      type: "inlineComponent",
      name: SOURCE_LINK_NAME,
      tagName: "a",
      attributes: { numbers: cited.map(({ number }) => number).join(",") },
      properties: {
        href: documentUrl(documentId),
        target: "_blank",
        rel: "noreferrer",
        title: `Open ${cited[0]?.source.document_title ?? documentId}`,
      },
      children: mathTextNodes(label),
    });
  }
  children.push(textNode(")"));
  return children;
}

function collectCitedNumbers(
  node: BlockNode | InlineNode | ListItemNode | TableCellNode,
  numbers: Set<number>,
): void {
  if (node.type === "inlineComponent" && node.name === SOURCE_LINK_NAME) {
    for (const number of String(node.attributes["numbers"]).split(",")) numbers.add(Number(number));
  }
  let nested: readonly (BlockNode | InlineNode | ListItemNode | TableCellNode)[] = [];
  if (node.type === "list") nested = node.items;
  else if (node.type === "table") nested = [...node.header, ...node.rows.flat()];
  else if ("children" in node) nested = node.children;
  for (const child of nested) collectCitedNumbers(child, numbers);
}

function inlineText(nodes: InlineNode[]): string {
  return nodes
    .map((node) => {
      if (node.type === "text") return node.value;
      return "children" in node ? inlineText(node.children) : "";
    })
    .join("");
}

function splitParagraphs(paragraph: ParagraphNode): ParagraphNode[] {
  const paragraphs: ParagraphNode[] = [];
  let children: InlineNode[] = [];
  let text = "";
  for (const node of paragraph.children) {
    if (node.type !== "text" || !node.value.includes("\n")) {
      children.push(node);
      if (node.type === "text") text += node.value;
      continue;
    }
    for (const [lineIndex, line] of node.value.split("\n").entries()) {
      if (lineIndex > 0 && SENTENCE_END_PATTERN.test(text.trimEnd())) {
        paragraphs.push({ type: "paragraph", children });
        children = [];
        text = "";
      } else if (lineIndex > 0) {
        children.push(textNode(" "));
        text += " ";
      }
      if (line !== "") {
        children.push(textNode(line));
        text += line;
      }
    }
  }
  if (children.length > 0) paragraphs.push({ type: "paragraph", children });
  return paragraphs;
}

function layOutAcademicBlocks(document: MarkdownDocument, sources: Candidate[]): MarkdownDocument {
  const blocks = document.children.flatMap((block): BlockNode[] =>
    block.type === "paragraph" ? splitParagraphs(block) : [block],
  );
  const children: BlockNode[] = [];
  const shownNumbers = new Set<number>();
  let figureCount = 0;
  let tableCount = 0;

  function showCitedFigures(...citing: BlockNode[]): void {
    const citedNumbers = new Set<number>();
    for (const block of citing) collectCitedNumbers(block, citedNumbers);
    for (const number of citedNumbers) {
      const source = sources[number - 1];
      if (source?.type !== "figure" || source.image_id === null) continue;
      if (shownNumbers.has(number)) continue;
      shownNumbers.add(number);
      figureCount += 1;
      children.push({
        type: "component",
        name: "figure",
        tagName: FIGURE_TAG_NAME,
        attributes: {},
        properties: { number: String(number), figureNumber: String(figureCount) },
        children: [],
      });
    }
  }

  for (let index = 0; index < blocks.length; index += 1) {
    const block = blocks[index];
    const next = blocks[index + 1];
    if (block === undefined) continue;

    const tableTitle =
      block.type === "paragraph"
        ? TABLE_TITLE_PATTERN.exec(inlineText(block.children))?.[1]
        : undefined;
    if (tableTitle !== undefined && next?.type === "table") {
      tableCount += 1;
      const wrapped: BlockNode[] = [next];
      const afterTable = blocks[index + 2];
      if (
        afterTable?.type === "paragraph" &&
        SOURCE_NOTE_PATTERN.test(inlineText(afterTable.children))
      ) {
        wrapped.push(afterTable);
        index += 1;
      }
      index += 1;
      children.push({
        type: "component",
        name: "table",
        tagName: TABLE_TAG_NAME,
        attributes: {},
        properties: { number: String(tableCount), title: tableTitle },
        children: wrapped,
      });
      showCitedFigures(...wrapped);
      continue;
    }

    const isVisual =
      block.type === "component" &&
      (block.tagName === DIAGRAM_TAG_NAME || block.tagName === CHART_TAG_NAME);
    if (isVisual) {
      figureCount += 1;
      const wrapped: BlockNode[] = [block];
      if (next?.type === "paragraph" && FIGURE_CAPTION_PATTERN.test(inlineText(next.children))) {
        const [firstChild, ...otherChildren] = next.children;
        wrapped.push(
          firstChild?.type === "text"
            ? {
                ...next,
                children: [
                  textNode(firstChild.value.replace(FIGURE_CAPTION_PATTERN, "")),
                  ...otherChildren,
                ],
              }
            : next,
        );
        index += 1;
      }
      children.push({
        type: "component",
        name: "visual-figure",
        tagName: VISUAL_FIGURE_TAG_NAME,
        attributes: {},
        properties: { figureNumber: String(figureCount) },
        children: wrapped,
      });
      showCitedFigures(...wrapped);
      continue;
    }

    children.push(block);
    showCitedFigures(block);
  }
  return { ...document, children };
}

function citationExtension(sources: Candidate[], works: CitedWorks): MarkdownExtension {
  return {
    name: "citations",
    transformDocument: (document) => layOutAcademicBlocks(document, sources),
    inlineParser: {
      markers: "[",
      parse({ source, index, inLink }) {
        if (inLink) return undefined;
        const match = CITATION_PATTERN.exec(source.slice(index));
        const numberList = match?.[1];
        if (match === null || numberList === undefined) return undefined;

        const citedSources = [...numberList.matchAll(CITED_NUMBER_PATTERN)].flatMap(
          (cited): CitedSource[] => {
            const number = Number(cited[1]);
            const citedSource = sources[number - 1];
            return citedSource === undefined ? [] : [{ number, source: citedSource }];
          },
        );
        if (citedSources.length === 0) return undefined;

        return {
          length: match[0].length,
          node: {
            type: "inlineComponent",
            name: "citation",
            tagName: "span",
            attributes: {},
            properties: { className: "text-green-300" },
            children: parentheticalNodes(citedSources, works),
          },
        };
      },
    },
  };
}

function mathNode(tex: string, mode: "inline" | "display"): InlineNode {
  return {
    type: "inlineComponent",
    name: "math",
    tagName: MATH_TAG_NAME,
    attributes: {},
    properties: { tex: tex.trim(), mode },
    children: [],
  };
}

const mathExtension: MarkdownExtension = {
  name: "math",
  parseBlock({ lines, index, consume }) {
    const firstLine = (lines[index] ?? "").trim();
    const delimiter = BLOCK_MATH_DELIMITERS.find(({ open }) => firstLine.startsWith(open));
    if (delimiter === undefined) return undefined;
    const { open, close } = delimiter;

    if (firstLine !== open) {
      const isWholeLine =
        firstLine.length > open.length + close.length && firstLine.endsWith(close);
      if (!isWholeLine) return undefined;
      consume(1);
      const tex = firstLine.slice(open.length, -close.length);
      return { type: "paragraph", children: [mathNode(tex, "display")] };
    }

    const texLines: string[] = [];
    for (let lineIndex = index + 1; lineIndex < lines.length; lineIndex += 1) {
      const line = (lines[lineIndex] ?? "").trim();
      if (line === "") return undefined;
      if (line.endsWith(close)) {
        texLines.push(line.slice(0, -close.length));
        consume(lineIndex - index + 1);
        return { type: "paragraph", children: [mathNode(texLines.join("\n"), "display")] };
      }
      texLines.push(line);
    }
    consume(lines.length - index);
    return { type: "code", lang: "latex", value: texLines.join("\n") };
  },
  inlineParser: {
    markers: "$",
    parse({ source, index }) {
      const rest = source.slice(index);
      const displayMatch = DISPLAY_MATH_PATTERN.exec(rest);
      const match = displayMatch ?? INLINE_MATH_PATTERN.exec(rest);
      const tex = match?.[1];
      if (match === null || tex === undefined || tex.trim() === "") return undefined;
      return { length: match[0].length, node: mathNode(tex, displayMatch ? "display" : "inline") };
    },
  },
};

const visualExtension: MarkdownExtension = {
  name: "visuals",
  parseBlock({ lines, index, consume }) {
    const language = FENCE_OPENING_PATTERN.exec((lines[index] ?? "").trim())?.[1];
    if (language === undefined) return undefined;
    const closingOffset = lines.slice(index + 1).findIndex((line) => line.trim() === FENCE_CLOSING);
    if (closingOffset === -1) {
      const tagName = VISUAL_TAG_NAMES[language];
      if (tagName === undefined || !HIDDEN_WHILE_STREAMING.has(language)) return undefined;
      consume(lines.length - index);
      return {
        type: "component",
        name: "visual",
        tagName,
        attributes: {},
        properties: { source: "" },
        children: [],
      };
    }
    const source = lines.slice(index + 1, index + 1 + closingOffset).join("\n");
    const isUnlabelledChart = language === "json" && parseAnswerChart(source) !== undefined;
    const tagName = isUnlabelledChart ? CHART_TAG_NAME : VISUAL_TAG_NAMES[language];
    if (tagName === undefined) return undefined;

    consume(closingOffset + 2);
    return {
      type: "component",
      name: "visual",
      tagName,
      attributes: {},
      properties: { source },
      children: [],
    };
  },
};

function removeUrl(): null {
  return null;
}

function AnswerText({
  query,
  text,
  sources,
}: {
  query: string;
  text: string;
  sources: Candidate[];
}) {
  const works = useMemo(() => citedWorks(sources), [sources]);
  const contextValue = useMemo(() => ({ sources, works }), [sources, works]);

  return (
    <div className={answerTextClassName}>
      <h3 className="pb-4 text-center font-normal text-zinc-50">
        <MathText text={mlaTitleCase(query)} />
      </h3>
      <AnswerSourcesContext value={contextValue}>
        <Markdown
          components={markdownComponents}
          extensions={[
            visualExtension,
            mathExtension,
            citationExtension(sources, works),
            streamingExtension,
          ]}
          frontmatter={false}
          headingIds={false}
          urlTransform={removeUrl}
        >
          {text}
        </Markdown>
      </AnswerSourcesContext>
    </div>
  );
}

function WorksCitedEntry({ source }: { source: Candidate }) {
  // An arXiv identifier starts with the year and month: 2503.02283 is from March 2025.
  const year = `20${source.document_id.slice(0, 2)}`;
  const month = MLA_MONTHS[Number(source.document_id.slice(2, 4)) - 1];

  return (
    <>
      “<MathText text={withPeriod(mlaTitleCase(source.document_title))} />”{" "}
      <cite className="text-zinc-200 italic">arXiv</cite>, {month} {year},{" "}
      <SourceLink source={source}>arxiv.org/abs/{source.document_id}</SourceLink>.
    </>
  );
}

function sortKey(source: Candidate): string {
  return source.document_title.replace(LEADING_ARTICLE_PATTERN, "");
}

function AnswerSources({ sources }: { sources: Candidate[] }) {
  const works = uniqueWorks(sources).sort((first, second) =>
    sortKey(first).localeCompare(sortKey(second), undefined, { sensitivity: "base" }),
  );

  return (
    <section
      aria-labelledby="works-cited-heading"
      className="flex flex-col border-t border-green-400/20 pt-4 font-serif text-base leading-8 text-zinc-100"
    >
      <h3 id="works-cited-heading" className="text-center font-normal text-zinc-50">
        Works Cited
      </h3>
      <ul className="flex flex-col">
        {works.map((source) => (
          <li key={source.document_id} className="pl-12 -indent-12">
            <WorksCitedEntry source={source} />
          </li>
        ))}
      </ul>
    </section>
  );
}
