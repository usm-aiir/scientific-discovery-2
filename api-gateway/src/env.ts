import z from "zod";

const environmentSchema = z.object({
  PORT: z.coerce.number().int().min(1).max(65_535).default(3000),
  BACKEND_URL: z.url(),
});

export const environment = environmentSchema.parse(process.env);
