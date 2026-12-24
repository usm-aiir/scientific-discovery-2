import {
  barY,
  colorLegend,
  colorLegendItems,
  defineChart,
  dot,
  group,
  lineY,
  text,
} from "@tanstack/charts";
import { Chart } from "@tanstack/charts/react";
import { scaleBand } from "@tanstack/charts/scales/band";
import { scaleLinear } from "@tanstack/charts/scales/linear";
import { scalePoint } from "@tanstack/charts/scales/point";
import { tooltip } from "@tanstack/charts/tooltip";
import { useMemo, type ReactElement } from "react";

import { parseAnswerChart, type AnswerChart as ChartData } from "#/utils/schemas";

const CHART_HEIGHT = 300;
const BAR_END_RADIUS = 4;
const POINT_RADIUS = 5;
const VALUE_LABEL_FONT_SIZE = 12;
const MAX_LABELLED_BARS = 12;
const MIN_CHART_WIDTH = 360;
const LINE_CHART_WIDTH = 640;
const BAR_CHART_MARGIN = 120;
const BAR_SLOT_WIDTH = 44;
const BAR_GROUP_GAP = 36;
const SURFACE_COLOR = "#18181b";
const SERIES_COLORS = ["#3987e5", "#d95926", "#199e70", "#c98500", "#d55181", "#008300"];
const theme = {
  foreground: "#e4e4e7",
  muted: "#a1a1aa",
  grid: "#3f3f46",
  palette: SERIES_COLORS,
};
const pointStyle = { r: POINT_RADIUS, stroke: SURFACE_COLOR, strokeWidth: 2 };

function axis(label: string | null | undefined) {
  return label ? { label } : {};
}

const legend = colorLegend({ items: colorLegendItems({ justify: "start", gap: 16 }) });

function sharedOptions(chart: ChartData) {
  return {
    y: { scale: scaleLinear, nice: true, grid: true, axis: axis(chart.yLabel) },
    color: chart.series.length > 1 ? { legend } : {},
  };
}

function drawNumericChart(chart: ChartData, numbers: number[]): ReactElement {
  const { y: yScale, color } = sharedOptions(chart);
  const rows = chart.series.flatMap((series) =>
    numbers.map((xValue, index) => ({
      x: xValue,
      y: series.values[index] ?? null,
      series: series.name,
    })),
  );
  const xScale = { scale: scaleLinear, nice: true, axis: axis(chart.xLabel) };
  const points = dot(rows, { x: "x", y: "y", z: "series", ...pointStyle });
  const marks =
    chart.type === "line"
      ? [lineY(rows, { x: "x", y: "y", z: "series", strokeWidth: 2 }), points]
      : [points];
  const definition = defineChart({
    marks,
    scales: { x: xScale, y: yScale },
    color,
    theme,
    tooltip,
  });
  return <Chart definition={definition} height={CHART_HEIGHT} ariaLabel={chart.title} />;
}

function drawBarChart(chart: ChartData): ReactElement {
  const { y: yScale, color } = sharedOptions(chart);
  const rows = chart.series.flatMap((series) =>
    chart.x.map((xValue, index) => ({
      x: String(xValue),
      y: series.values[index] ?? null,
      series: series.name,
    })),
  );
  const xScale = { scale: () => scaleBand<string>().padding(0.2), axis: axis(chart.xLabel) };
  const bars = barY(rows, {
    x: "x",
    y: "y",
    z: "series",
    layout: group({ padding: 0.1 }),
    radius: { end: BAR_END_RADIUS },
  });
  const isLabelled = chart.series.length === 1 && rows.length <= MAX_LABELLED_BARS;
  const labels = text(isLabelled ? rows : [], {
    x: "x",
    y: "y",
    text: "y",
    dy: -8,
    fontSize: VALUE_LABEL_FONT_SIZE,
    fill: theme.foreground,
  });
  const definition = defineChart({
    marks: [bars, labels],
    scales: { x: xScale, y: yScale },
    color,
    theme,
    tooltip,
  });
  return <Chart definition={definition} height={CHART_HEIGHT} ariaLabel={chart.title} />;
}

function drawCategoryChart(chart: ChartData): ReactElement {
  const { y: yScale, color } = sharedOptions(chart);
  const rows = chart.series.flatMap((series) =>
    chart.x.map((xValue, index) => ({
      x: String(xValue),
      y: series.values[index] ?? null,
      series: series.name,
    })),
  );
  const xScale = { scale: () => scalePoint<string>().padding(0.5), axis: axis(chart.xLabel) };
  const points = dot(rows, { x: "x", y: "y", z: "series", ...pointStyle });
  const marks =
    chart.type === "line"
      ? [lineY(rows, { x: "x", y: "y", z: "series", strokeWidth: 2 }), points]
      : [points];
  const definition = defineChart({
    marks,
    scales: { x: xScale, y: yScale },
    color,
    theme,
    tooltip,
  });
  return <Chart definition={definition} height={CHART_HEIGHT} ariaLabel={chart.title} />;
}

function drawChart(chart: ChartData): ReactElement {
  if (chart.type === "bar") return drawBarChart(chart);
  const numbers = chart.x.map((value) => (value === "" ? Number.NaN : Number(value)));
  return numbers.every((value) => Number.isFinite(value))
    ? drawNumericChart(chart, numbers)
    : drawCategoryChart(chart);
}

export default function AnswerChart({ source }: { source: string }) {
  const chart = useMemo(() => parseAnswerChart(source), [source]);
  const drawing = useMemo(() => chart && drawChart(chart), [chart]);

  if (chart === undefined || drawing === undefined) {
    return (
      <figure className="flex flex-col gap-2">
        <figcaption className="text-xs text-zinc-400">This chart could not be drawn.</figcaption>
        <pre>
          <code>{source}</code>
        </pre>
      </figure>
    );
  }
  const barGroupWidth = chart.series.length * BAR_SLOT_WIDTH + BAR_GROUP_GAP;
  const maxWidth =
    chart.type === "bar"
      ? Math.max(MIN_CHART_WIDTH, BAR_CHART_MARGIN + chart.x.length * barGroupWidth)
      : LINE_CHART_WIDTH;

  return (
    <figure
      className="flex flex-col gap-3 rounded-lg border border-zinc-700/70 bg-zinc-900 p-4 [--ts-chart-tooltip-background:var(--color-zinc-800)] [--ts-chart-tooltip-border:1px_solid_var(--color-zinc-600)] [--ts-chart-tooltip-color:var(--color-zinc-100)]"
      style={{ maxWidth }}
    >
      <figcaption className="text-sm font-medium text-zinc-100">{chart.title}</figcaption>
      {drawing}
      <details className="text-xs leading-5 text-zinc-400">
        <summary className="w-fit cursor-pointer rounded hover:text-zinc-200 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-green-400">
          Data behind this chart, written by the language model
        </summary>
        <table className="mt-2 text-left tabular-nums">
          <thead>
            <tr>
              <th scope="col" className="pr-4 font-medium">
                {chart.xLabel ?? ""}
              </th>
              {chart.series.map((series) => (
                <th key={series.name} scope="col" className="pr-4 text-right font-medium">
                  {series.name}
                </th>
              ))}
            </tr>
          </thead>
          <tbody>
            {chart.x.map((xValue, index) => (
              <tr key={index}>
                <th scope="row" className="pr-4 font-normal">
                  {xValue}
                </th>
                {chart.series.map((series) => (
                  <td key={series.name} className="pr-4 text-right">
                    {series.values[index] ?? "–"}
                  </td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
      </details>
    </figure>
  );
}
