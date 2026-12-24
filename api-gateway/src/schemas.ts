import z from "zod";

export const errorSchema = z.object({ message: z.string() });

const candidateFields = {
  id: z.string().min(1),
  // The arXiv identifier of the paper, such as "2503.02283".
  document_id: z.string().regex(/^\d{4}\.\d{4,5}(v\d+)?$/),
  document_title: z.string().min(1),
  // The paragraph, or the caption of the table or figure.
  content: z.string(),
  score: z.number(),
};

// An image file's name without its extension, such as "2503.02179_14_b".
export const figureIdSchema = z
  .string()
  .regex(/^\d[\w.-]*$/)
  .max(100);

export const candidateSchema = z.discriminatedUnion("type", [
  z.object({ type: z.literal("text"), ...candidateFields }),
  z.object({
    type: z.literal("table"),
    ...candidateFields,
    // The full header of each column, if the paper's HTML page gave them.
    columns: z.array(z.string()).nullable(),
    rows: z.array(z.array(z.string())),
  }),
  z.object({ type: z.literal("figure"), ...candidateFields, image_id: figureIdSchema.nullable() }),
]);

// Why the backend could not search, such as a source that is not available.
export const searchFailureSchema = z.object({ detail: z.string().min(1) });

export const searchResponseSchema = z.object({ items: z.array(candidateSchema) });

export const answerEventSchema = z.discriminatedUnion("type", [
  // The answer cites the first source as [E1], the second as [E2], and so on.
  z.object({ type: z.literal("sources"), sources: z.array(candidateSchema) }),
  z.object({ type: z.literal("delta"), text: z.string() }),
  z.object({ type: z.literal("done") }),
  z.object({ type: z.literal("error"), message: z.string() }),
]);

export type AnswerEvent = z.infer<typeof answerEventSchema>;

export const pngContentTypeSchema = z.literal("image/png");

export const ndjsonContentTypeSchema = z.literal("application/x-ndjson");

const MAX_FIGURE_BYTES = 24 * 1024 * 1024;

export const figureLengthSchema = z.coerce.number().int().min(1).max(MAX_FIGURE_BYTES);

export const questionSchema = z.object({ q: z.string().trim().min(1).max(512) });
