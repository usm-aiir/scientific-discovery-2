import { treaty } from "@elysia/eden";
import type { App } from "@sciencemex/api-gateway";
import {
  answerEventSchema,
  errorSchema,
  searchResponseSchema,
} from "@sciencemex/api-gateway/src/schemas";
import z from "zod";

export const client = treaty<App>("/api", { keepDomain: true, parseDate: false });

export type SearchResponse = z.infer<typeof searchResponseSchema>;
export type Candidate = SearchResponse["items"][number];
export type TableCandidate = Extract<Candidate, { type: "table" }>;
export type FigureCandidate = Extract<Candidate, { type: "figure" }>;
export type AnswerEvent = z.infer<typeof answerEventSchema>;

const answerMessageSchema = z.object({ data: answerEventSchema });

function errorMessage(value: unknown, fallback: string): string {
  const result = errorSchema.safeParse(value);
  return result.success ? result.data.message : fallback;
}

function isAsyncIterable(value: unknown): value is AsyncIterable<unknown> {
  return typeof value === "object" && value !== null && Symbol.asyncIterator in value;
}

function parseResponse<Output>(schema: z.ZodType<Output>, value: unknown): Output {
  const result = schema.safeParse(value);
  if (!result.success) throw new Error("The server returned an unexpected response.");
  return result.data;
}

export async function searchContent(query: string, signal: AbortSignal): Promise<SearchResponse> {
  const { data, error } = await client.v1.search.get({ query: { q: query }, fetch: { signal } });
  if (error) throw new Error(errorMessage(error.value, "Search failed."));
  return parseResponse(searchResponseSchema, data);
}

export async function* streamAnswer(
  query: string,
  signal: AbortSignal,
): AsyncGenerator<AnswerEvent> {
  const { data, error } = await client.v1.answer.post({ q: query }, { fetch: { signal } });
  if (error) throw new Error(errorMessage(error.value, "An answer could not be generated."));
  if (!isAsyncIterable(data)) throw new Error("The server returned an unexpected response.");
  for await (const message of data) {
    yield parseResponse(answerMessageSchema, message).data;
  }
}

export function figureImageUrl(imageId: string): string {
  return `/api/v1/figures/${imageId}`;
}

export function documentUrl(documentId: string): string {
  return `https://arxiv.org/abs/${documentId}`;
}
