import { renderToString } from "katex";

import "katex/dist/katex.min.css";
import "katex/contrib/mhchem";

const ERROR_COLOR = "#f87171";
const MAX_SIZE_EMS = 20;

export default function MathFormula({ tex, isDisplay }: { tex: string; isDisplay: boolean }) {
  const html = renderToString(tex, {
    displayMode: isDisplay,
    throwOnError: false,
    errorColor: ERROR_COLOR,
    maxSize: MAX_SIZE_EMS,
    strict: "ignore",
  });

  return (
    <span
      className={isDisplay ? "block overflow-x-auto overflow-y-hidden" : undefined}
      dangerouslySetInnerHTML={{ __html: html }}
    />
  );
}
