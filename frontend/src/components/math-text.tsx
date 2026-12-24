import { lazy, Suspense } from "react";

const MathFormula = lazy(() => import("#/components/math-formula"));

// The spaces keep prices such as "$5 and $10" as text.
export const MATH_SEGMENT_PATTERN = /\$(?!\s)((?:[^$\\]|\\[\s\S])+?)(?<!\s)\$/;

/** Text from a paper, whose formulas are written as $...$. */
export function MathText({ text }: { text: string }) {
  return text.split(MATH_SEGMENT_PATTERN).map((part, index) =>
    index % 2 === 1 ? (
      <Suspense key={index} fallback={<code>{part}</code>}>
        <MathFormula tex={part} isDisplay={false} />
      </Suspense>
    ) : (
      part
    ),
  );
}
