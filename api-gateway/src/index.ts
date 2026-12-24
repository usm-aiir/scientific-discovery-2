import { openapi } from "@elysia/openapi";
import { Elysia, sse } from "elysia";
import z from "zod";

import { environment } from "./env";
import {
  errorSchema,
  figureIdSchema,
  figureLengthSchema,
  ndjsonContentTypeSchema,
  pngContentTypeSchema,
  questionSchema,
  searchFailureSchema,
  searchResponseSchema,
} from "./schemas";
import { readAnswerEvents, readUpstreamJson, requestUpstream } from "./upstream";

const MAX_REQUEST_BYTES = 16 * 1024;
// Questions take turns on the GPU, so a search can wait for the ones before it.
const SEARCH_TIMEOUT_MS = 120_000;
const FIGURE_TIMEOUT_MS = 30_000;
const HEALTH_CHECK_TIMEOUT_MS = 2_000;

const upstreamUnavailable = { message: "An internal service is unavailable." };

if (process.argv.includes("--health")) {
  const response = await fetch(`http://127.0.0.1:${environment.PORT}/v1/health`, {
    signal: AbortSignal.timeout(HEALTH_CHECK_TIMEOUT_MS),
  }).catch(() => undefined);
  process.exit(response?.ok ? 0 : 1);
}

function readRawQuery(url: string): Record<string, string | string[]> {
  const searchParams = new URL(url).searchParams;
  const query: Record<string, string | string[]> = {};
  for (const key of new Set(searchParams.keys())) {
    const values = searchParams.getAll(key);
    query[key] = values.length > 1 ? values : (searchParams.get(key) ?? "");
  }
  return query;
}

const app = new Elysia({ serve: { maxRequestBodySize: MAX_REQUEST_BYTES } })
  .use(openapi())
  .get(
    "/v1/health",
    () => {
      return { status: "OK" as const };
    },
    {
      response: {
        200: z.object({
          status: z.literal("OK"),
        }),
      },
    },
  )
  .get(
    "/v1/search",
    async ({ query, request, server, status }) => {
      server?.timeout(request, 0);
      const response = await requestUpstream(new URL("/v1/search", environment.BACKEND_URL), {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query: query.q }),
        signal: AbortSignal.timeout(SEARCH_TIMEOUT_MS),
      });
      if (response?.status === 503) {
        const failure = await readUpstreamJson(response, searchFailureSchema);
        return status(502, failure ? { message: failure.detail } : upstreamUnavailable);
      }
      if (!response?.ok) return status(502, upstreamUnavailable);

      const results = await readUpstreamJson(response, searchResponseSchema);
      if (!results) return status(502, upstreamUnavailable);
      return results;
    },
    {
      transform: ({ query, request }) => {
        Object.assign(query, readRawQuery(request.url));
      },
      query: questionSchema,
      response: { 200: searchResponseSchema, 502: errorSchema },
    },
  )
  .post(
    "/v1/answer",
    async function* ({ body, request, server, status }) {
      // Judging the results and writing the answer take longer than the default idle timeout.
      server?.timeout(request, 0);
      // Tie the upstream request to the client's, so a disconnect stops the next step.
      const response = await requestUpstream(new URL("/v1/answer", environment.BACKEND_URL), {
        method: "POST",
        headers: { "content-type": "application/json" },
        body: JSON.stringify({ query: body.q }),
        signal: request.signal,
      });
      if (!response?.ok || response.body === null) return status(502, upstreamUnavailable);
      const mediaType = response.headers.get("content-type")?.split(";")[0]?.trim();
      if (!ndjsonContentTypeSchema.safeParse(mediaType).success) {
        await response.body.cancel();
        return status(502, upstreamUnavailable);
      }

      for await (const event of readAnswerEvents(response.body)) {
        yield sse({ event: event.type, data: event });
      }
      // Explicit so every path returns a value under noImplicitReturns.
      return undefined;
    },
    { body: questionSchema, response: { 502: errorSchema } },
  )
  .get(
    "/v1/figures/:id",
    async ({ params, status }) => {
      const response = await requestUpstream(
        new URL(`/v1/figures/${params.id}`, environment.BACKEND_URL),
        { signal: AbortSignal.timeout(FIGURE_TIMEOUT_MS) },
      );
      if (response?.status === 404) return status(404, { message: "Figure not found." });
      if (!response?.ok) return status(502, upstreamUnavailable);

      const contentType = pngContentTypeSchema.safeParse(response.headers.get("content-type"));
      const contentLength = figureLengthSchema.safeParse(response.headers.get("content-length"));
      if (!contentType.success || !contentLength.success) {
        await response.body?.cancel();
        return status(502, upstreamUnavailable);
      }
      return new Response(response.body, {
        headers: { "content-type": contentType.data, "cache-control": "public, max-age=86400" },
      });
    },
    {
      params: z.object({ id: figureIdSchema }),
      response: { 404: errorSchema, 502: errorSchema },
    },
  )
  .onError(({ code }) => (code === "NOT_FOUND" ? { message: "Not found." } : undefined))
  .listen(environment.PORT);

export type App = typeof app;

export default app;
