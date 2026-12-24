import type { TableCandidate } from "#/utils/api";

export interface TableLayout {
  header: string[] | null;
  rows: string[][];
  numericColumns: boolean[];
}

const NUMBER_PATTERN = /^[+\-−±]?\d[\d.,]*%?$/;
const EMPTY_VALUE_PATTERN = /^[-–—]?$/;

function findNumericColumns(rows: string[][], width: number): boolean[] {
  return Array.from({ length: width }, (_, column) => {
    const values = rows
      .map((row) => (row[column] ?? "").trim())
      .filter((value) => !EMPTY_VALUE_PATTERN.test(value));
    return values.length > 0 && values.every((value) => NUMBER_PATTERN.test(value));
  });
}

export function layOutTable({ columns, rows }: TableCandidate): TableLayout {
  const width = Math.max(0, ...rows.map((row) => row.length));
  // Merged cells are stored once, so a first row that is too short would name the wrong columns.
  const isFirstRowHeader = columns === null && rows.length > 1 && rows[0]?.length === width;
  const bodyRows = isFirstRowHeader ? rows.slice(1) : rows;
  return {
    header: columns ?? (isFirstRowHeader ? (rows[0] ?? null) : null),
    rows: bodyRows,
    numericColumns: findNumericColumns(bodyRows, width),
  };
}
