import z from "zod";

import { answerEventSchema, type AnswerEvent } from "./schemas";

const MAX_EVENT_LINE_CHARACTERS = 1_000_000;

const invalidAnswerEvent: AnswerEvent = {
  type: "error",
  message: "The answer service returned an invalid event.",
};

/** Sends a request to an internal service, returning `undefined` if it cannot be reached. */
export async function requestUpstream(url: URL, init: RequestInit): Promise<Response | undefined> {
  try {
    return await fetch(url, init);
  } catch (error) {
    console.error(`Request to ${url.href} failed`, error);
    return undefined;
  }
}

/** Parses and validates a JSON response, returning `undefined` if it is invalid. */
export async function readUpstreamJson<Output>(
  response: Response,
  schema: z.ZodType<Output>,
): Promise<Output | undefined> {
  let body: unknown;
  try {
    body = await response.json();
  } catch (error) {
    console.error(`Response from ${response.url} is not JSON`, error);
    return undefined;
  }
  const result = schema.safeParse(body);
  if (!result.success) {
    console.error(`Response from ${response.url} is invalid`, z.prettifyError(result.error));
    return undefined;
  }
  return result.data;
}

function parseAnswerEvent(line: string): AnswerEvent {
  let value: unknown;
  try {
    value = JSON.parse(line);
  } catch {
    return invalidAnswerEvent;
  }
  const result = answerEventSchema.safeParse(value);
  return result.success ? result.data : invalidAnswerEvent;
}

/**
 * Reads the backend's newline-delimited JSON stream.
 *
 * @yields Validated answer events, ending early with an error event if the stream is invalid.
 */
export async function* readAnswerEvents(
  body: ReadableStream<Uint8Array>,
): AsyncGenerator<AnswerEvent> {
  const decoder = new TextDecoder();
  let bufferedText = "";
  try {
    for await (const chunk of body) {
      bufferedText += decoder.decode(chunk, { stream: true });
      const lines = bufferedText.split("\n");
      bufferedText = lines.pop() ?? "";
      if (bufferedText.length > MAX_EVENT_LINE_CHARACTERS) {
        yield invalidAnswerEvent;
        return;
      }
      for (const line of lines) {
        if (line.trim() === "") continue;
        const event = parseAnswerEvent(line);
        yield event;
        if (event.type === "error" || event.type === "done") return;
      }
    }
  } catch (error) {
    console.error("Reading the answer stream failed", error);
    yield { type: "error", message: "The answer stream was interrupted." };
    return;
  }
  yield { type: "error", message: "The answer stream ended before the answer was complete." };
}
