import type { QueryClient } from "@tanstack/react-query";
import { HeadContent, Scripts, createRootRouteWithContext } from "@tanstack/react-router";
import type { ReactNode } from "react";

import appCss from "../styles.css?url";

interface RouterContext {
  queryClient: QueryClient;
}

export const Route = createRootRouteWithContext<RouterContext>()({
  head: () => ({
    meta: [
      {
        charSet: "utf-8",
      },
      {
        name: "viewport",
        content: "width=device-width, initial-scale=1",
      },
      {
        title: "ScienceMex",
      },
      {
        name: "description",
        content:
          "ScienceMex is an LLM-enabled science search engine from the Artificial Intelligence and Information Retrieval Laboratory at the University of Southern Maine.",
      },
    ],
    links: [
      {
        rel: "stylesheet",
        href: appCss,
      },
    ],
    scripts: [
      {
        type: "application/ld+json",
        children: JSON.stringify({
          "@context": "https://schema.org",
          "@type": "WebSite",
          name: "ScienceMex",
          url: "https://sciencemex.com",
          publisher: {
            "@type": "Organization",
            name: "The Artificial Intelligence and Information Retrieval Laboratory",
            url: "https://aiir.cs.usm.maine.edu",
            logo: "https://aiir.cs.usm.maine.edu/images/Logo_NoBack_Purple.png",
          },
        }),
      },
    ],
  }),
  shellComponent: RootDocument,
});

function RootDocument({ children }: { children: ReactNode }) {
  return (
    <html lang="en">
      <head>
        <HeadContent />
      </head>
      <body className="bg-zinc-800 text-zinc-50">
        <div className="isolate">{children}</div>
        <Scripts />
      </body>
    </html>
  );
}
