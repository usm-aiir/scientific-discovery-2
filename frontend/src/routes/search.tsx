import { Field, Form, Input, Progress } from "@base-ui/react";
import { useQuery } from "@tanstack/react-query";
import {
  createFileRoute,
  Link,
  redirect,
  SearchParamError,
  useNavigate,
  useSearch,
} from "@tanstack/react-router";
import { CircleAlert, Search } from "lucide-react";
import { useState } from "react";

import { AnswerPanel, useIsReadingSources } from "#/components/answer-panel";
import { LoadingBorder } from "#/components/loading-border";
import { SearchResult } from "#/components/search-result";
import { searchContent } from "#/utils/api";
import { searchParamsSchema } from "#/utils/schemas";

export const Route = createFileRoute("/search")({
  component: RouteComponent,
  validateSearch: searchParamsSchema,
  onError: (error) => {
    if (error instanceof SearchParamError) {
      throw redirect({ to: "/", replace: true });
    }
  },
  loaderDeps: ({ search }) => ({ q: search.q }),
  head: ({ match }) => ({
    meta: [{ title: `${match.loaderDeps.q} - ScienceMex` }],
  }),
});

function SearchForm({ query }: { query: string }) {
  const navigate = useNavigate();
  const [edit, setEdit] = useState({ query, text: query });

  return (
    <Form
      className="w-full"
      onFormSubmit={(values) => {
        const result = searchParamsSchema.safeParse(values);

        if (!result.success) return;

        void navigate({ to: "/search", search: result.data });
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
          value={edit.query === query ? edit.text : query}
          onValueChange={(text) => setEdit({ query, text })}
          className="block w-full rounded-full bg-transparent py-3 pr-5 pl-13 text-base leading-7 text-zinc-100 outline-none placeholder:text-zinc-500"
        />
        <Field.Error className="sr-only" />
      </Field.Root>
    </Form>
  );
}

function RouteComponent() {
  const search = useSearch({ from: "/search" });
  const query = useQuery({
    queryKey: ["search", search.q],
    queryFn: ({ signal }) => searchContent(search.q, signal),
    select: (response) => response.items,
    staleTime: 5 * 60_000,
  });
  const isReadingSources = useIsReadingSources(search.q);

  return (
    <div className="min-h-svh">
      <header className="flex flex-col gap-5 border-b border-zinc-700/70 px-4 py-6 sm:flex-row sm:items-center sm:gap-8 sm:px-8 lg:px-12">
        <Link
          to="/"
          viewTransition
          id="search-brand"
          className="flex w-fit shrink-0 items-center rounded-md text-2xl font-bold tracking-tight transition-opacity hover:opacity-80 focus-visible:outline-2 focus-visible:outline-offset-4 focus-visible:outline-green-400"
        >
          <span className="text-green-400">Science</span>
          Mex
        </Link>
        <div
          id="search-bar"
          className="relative w-full max-w-2xl rounded-full border border-zinc-600 bg-zinc-900/60 shadow-sm shadow-black/10 transition-colors focus-within:ring-2 not-has-data-invalid:focus-within:border-green-400 not-has-data-invalid:focus-within:ring-green-400/20 not-has-data-invalid:hover:border-zinc-500 has-data-invalid:border-red-400 has-data-invalid:focus-within:ring-red-400/20"
        >
          <Search
            aria-hidden="true"
            className="pointer-events-none absolute top-1/2 left-5 size-5 -translate-y-1/2 text-zinc-400"
          />
          <SearchForm query={search.q} />
          {(query.isFetching || isReadingSources) && (
            <>
              <Progress.Root
                value={null}
                aria-label={query.isFetching ? "Loading search results" : "Reading the sources"}
                className="sr-only"
              />
              <LoadingBorder />
            </>
          )}
        </div>
      </header>
      <main className="mx-auto flex w-full max-w-5xl flex-col gap-4 px-4 py-8 sm:px-8 sm:py-10 lg:px-12">
        <AnswerPanel key={search.q} query={search.q} />
        {query.isError && (
          <p role="alert" className="flex items-center gap-2 text-sm text-red-400">
            <CircleAlert aria-hidden="true" className="size-4 shrink-0" />
            {query.error.message}
          </p>
        )}
        {query.data?.length === 0 && (
          <p className="text-sm text-zinc-400">No results for “{search.q}”.</p>
        )}
        {query.data?.map((candidate) => (
          <SearchResult key={candidate.id} candidate={candidate} />
        ))}
      </main>
    </div>
  );
}
