import { questionSchema } from "@sciencemex/api-gateway/src/schemas";
import z from "zod";

export const searchParamsSchema = questionSchema;

const MAX_CHART_POINTS = 40;
const MAX_CHART_SERIES = 6;
const chartLabelSchema = z.string().trim().min(1).max(80);

export const answerChartSchema = z
  .object({
    type: z.enum(["bar", "line", "scatter"]),
    title: z.string().trim().min(1).max(200),
    xLabel: chartLabelSchema.nullish(),
    yLabel: chartLabelSchema.nullish(),
    x: z
      .array(z.union([chartLabelSchema, z.number()]))
      .min(1)
      .max(MAX_CHART_POINTS),
    series: z
      .array(
        z.object({
          name: chartLabelSchema,
          values: z.array(z.number().nullable()).min(1).max(MAX_CHART_POINTS),
        }),
      )
      .min(1)
      .max(MAX_CHART_SERIES),
  })
  .refine((chart) => chart.series.every((series) => series.values.length === chart.x.length), {
    error: "Every series needs one value for each x entry.",
  });

export type AnswerChart = z.infer<typeof answerChartSchema>;

const MAX_QUOTE_LENGTH = 600;

export const answerQuoteSchema = z.object({
  source: z.number().int().positive(),
  text: z.string().trim().min(1).max(MAX_QUOTE_LENGTH),
});

export type AnswerQuote = z.infer<typeof answerQuoteSchema>;

const MAX_FOLLOW_UP_QUESTIONS = 3;

export const followUpQuestionsSchema = z
  .array(searchParamsSchema.shape.q)
  .min(1)
  .max(MAX_FOLLOW_UP_QUESTIONS);

function parseModelJson<Schema extends z.ZodType>(
  source: string,
  schema: Schema,
): z.output<Schema> | undefined {
  let value: unknown;
  try {
    value = JSON.parse(source);
  } catch {
    return undefined;
  }
  const result = schema.safeParse(value);
  return result.success ? result.data : undefined;
}

export function parseAnswerChart(source: string): AnswerChart | undefined {
  return parseModelJson(source, answerChartSchema);
}

export function parseAnswerQuote(source: string): AnswerQuote | undefined {
  return parseModelJson(source, answerQuoteSchema);
}

export function parseFollowUpQuestions(source: string): string[] | undefined {
  return parseModelJson(source, followUpQuestionsSchema);
}
