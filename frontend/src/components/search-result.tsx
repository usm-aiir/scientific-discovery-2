import { FileText, ImageIcon, Table } from "lucide-react";
import type { LucideIcon } from "lucide-react";

import { MathText } from "#/components/math-text";
import {
  documentUrl,
  figureImageUrl,
  type Candidate,
  type FigureCandidate,
  type TableCandidate,
} from "#/utils/api";
import { layOutTable } from "#/utils/tables";

const contentTypeLabels = {
  text: "Text",
  table: "Table",
  figure: "Figure",
} satisfies Record<Candidate["type"], string>;

const contentTypeIcons = {
  text: FileText,
  table: Table,
  figure: ImageIcon,
} satisfies Record<Candidate["type"], LucideIcon>;

export function SearchResult({ candidate }: { candidate: Candidate }) {
  const Icon = contentTypeIcons[candidate.type];

  return (
    <article className="flex flex-col gap-3 rounded-xl border border-zinc-700/70 bg-zinc-900/40 p-5">
      <header className="flex flex-wrap items-center gap-x-3 gap-y-1 text-sm text-zinc-400">
        <span className="inline-flex items-center gap-1.5 rounded-full bg-zinc-700/60 px-2.5 py-0.5 text-xs font-medium text-zinc-200">
          <Icon aria-hidden="true" className="size-3.5" />
          {contentTypeLabels[candidate.type]}
        </span>
        <a
          href={documentUrl(candidate.document_id)}
          target="_blank"
          rel="noreferrer"
          className="min-w-0 truncate font-medium text-zinc-200"
        >
          <MathText text={candidate.document_title} />
        </a>
        <span>arXiv:{candidate.document_id}</span>
      </header>
      {candidate.type === "text" ? (
        <p className="line-clamp-6 text-sm leading-6 text-zinc-200">
          <MathText text={candidate.content} />
        </p>
      ) : candidate.type === "table" ? (
        <TableContent candidate={candidate} />
      ) : (
        <FigureContent candidate={candidate} />
      )}
    </article>
  );
}

function TableContent({ candidate }: { candidate: TableCandidate }) {
  const { header, rows, numericColumns } = layOutTable(candidate);

  return (
    <figure className="flex flex-col gap-3">
      {candidate.content && (
        <figcaption className="text-sm leading-6 text-zinc-300">
          <MathText text={candidate.content} />
        </figcaption>
      )}
      {rows.length > 0 && (
        <div className="w-fit max-w-full self-start overflow-x-auto rounded-lg border border-zinc-700/70 scheme-dark">
          <table className="border-separate border-spacing-0 text-left text-sm leading-6 text-zinc-200">
            {header && (
              <thead>
                <tr>
                  {header.map((cell, cellIndex) => (
                    <th
                      key={cellIndex}
                      scope="col"
                      className={`border-zinc-600/70 bg-zinc-700 px-3 py-2 align-bottom font-semibold text-zinc-50 not-first:border-l ${numericColumns[cellIndex] ? "text-right" : ""}`}
                    >
                      <MathText text={cell} />
                    </th>
                  ))}
                </tr>
              </thead>
            )}
            <tbody>
              {rows.map((row, rowIndex) => (
                <tr key={rowIndex} className="even:bg-zinc-700/25">
                  {row.map((cell, cellIndex) => (
                    <td
                      key={cellIndex}
                      className={`border-t border-zinc-700/70 px-3 py-2 align-top not-first:border-l ${numericColumns[cellIndex] ? "text-right tabular-nums" : ""}`}
                    >
                      <MathText text={cell} />
                    </td>
                  ))}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
    </figure>
  );
}

export function FigureImage({ candidate }: { candidate: FigureCandidate }) {
  if (candidate.image_id === null) return null;

  return (
    <img
      src={figureImageUrl(candidate.image_id)}
      alt={candidate.content || `Figure from ${candidate.document_title}`}
      loading="lazy"
      decoding="async"
      className="h-auto max-h-96 w-auto max-w-full self-start rounded-lg bg-white p-2"
    />
  );
}

function FigureContent({ candidate }: { candidate: FigureCandidate }) {
  return (
    <figure className="flex flex-col gap-3">
      <FigureImage candidate={candidate} />
      {candidate.content && (
        <figcaption className="text-sm leading-6 text-zinc-300">
          <MathText text={candidate.content} />
        </figcaption>
      )}
    </figure>
  );
}
