import { Field, Form, Input } from "@base-ui/react";
import { createFileRoute, useNavigate } from "@tanstack/react-router";
import { Search } from "lucide-react";

import { searchParamsSchema } from "#/utils/schemas";

export const Route = createFileRoute("/")({ component: Home });

function Home() {
  const navigate = useNavigate();

  return (
    <main className="flex min-h-svh items-center justify-center px-4 py-16 sm:px-6">
      <div className="flex w-full max-w-2xl flex-col gap-8 sm:gap-10">
        <div className="flex flex-col items-center gap-3 text-center">
          <h1
            id="search-brand"
            className="flex items-center text-5xl font-bold tracking-tight sm:text-6xl"
          >
            <span className="text-green-400">Science</span>
            Mex
          </h1>
          <p className="text-sm leading-6 text-zinc-400 sm:text-base">
            LLM-Enabled Science Search Engine
          </p>
        </div>
        <div
          id="search-bar"
          className="relative rounded-full border border-zinc-600 bg-zinc-900/60 shadow-lg shadow-black/10 transition-colors focus-within:ring-2 not-has-data-invalid:focus-within:border-green-400 not-has-data-invalid:focus-within:ring-green-400/20 not-has-data-invalid:hover:border-zinc-500 has-data-invalid:border-red-400 has-data-invalid:focus-within:ring-red-400/20"
        >
          <Search
            aria-hidden="true"
            className="pointer-events-none absolute top-1/2 left-5 size-5 -translate-y-1/2 text-zinc-400 sm:left-6"
          />
          <Form
            className="w-full"
            onFormSubmit={(values) => {
              const result = searchParamsSchema.safeParse(values);

              if (!result.success) return;

              void navigate({
                to: "/search",
                search: result.data,
                viewTransition: !window.matchMedia("(prefers-reduced-motion: reduce)").matches,
              });
            }}
          >
            <Field.Root
              name="q"
              validate={(value) => {
                const result = searchParamsSchema.shape.q.safeParse(value);

                return result.success ? null : result.error.issues.map((issue) => issue.message);
              }}
            >
              <Input
                required
                minLength={searchParamsSchema.shape.q.minLength ?? undefined}
                maxLength={searchParamsSchema.shape.q.maxLength ?? undefined}
                aria-label="Search science"
                placeholder="Search..."
                className="block w-full rounded-full bg-transparent py-3 pr-5 pl-13 text-base leading-7 text-zinc-100 outline-none placeholder:text-zinc-500 sm:py-4 sm:pr-6 sm:pl-14"
              />
              <Field.Error className="sr-only" />
            </Field.Root>
          </Form>
        </div>
      </div>
    </main>
  );
}
