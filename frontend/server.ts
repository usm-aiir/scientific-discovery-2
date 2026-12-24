import { env, fetch, file, Glob, serve, type Server } from "bun";

import serverEntry from "./dist/server/server.js";

const CLIENT_DIRECTORY = "dist/client";
const API_PREFIX = "/api";
const HASHED_ASSET_PREFIX = "/assets/";
const HASHED_ASSET_CACHE_CONTROL = "public, max-age=31536000, immutable";
const STATIC_FILE_CACHE_CONTROL = "public, max-age=3600";

const apiGatewayUrl = env.UPSTREAM_API_GATEWAY_URL ?? "http://localhost:3001";
const upstreamUnavailable = { message: "An internal service is unavailable." };

async function proxyToApiGateway(request: Request, server: Server<undefined>): Promise<Response> {
  server.timeout(request, 0);
  const requestUrl = new URL(request.url);
  const upstreamUrl = new URL(apiGatewayUrl);
  upstreamUrl.pathname = requestUrl.pathname.slice(API_PREFIX.length);
  upstreamUrl.search = requestUrl.search;
  const headers = new Headers(request.headers);
  headers.delete("host");
  try {
    return await fetch(upstreamUrl, {
      method: request.method,
      headers,
      body: request.body,
      redirect: "manual",
      signal: request.signal,
      decompress: false,
    });
  } catch (error) {
    if (!request.signal.aborted) console.error(`Request to ${upstreamUrl.href} failed`, error);
    return Response.json(upstreamUnavailable, { status: 502 });
  }
}

const staticRoutes: Record<string, Response> = {};
for await (const relativePath of new Glob("**/*").scan({ cwd: CLIENT_DIRECTORY })) {
  const pathname = `/${relativePath.replaceAll("\\", "/")}`;
  staticRoutes[pathname] = new Response(file(`${CLIENT_DIRECTORY}/${relativePath}`), {
    headers: {
      "cache-control": pathname.startsWith(HASHED_ASSET_PREFIX)
        ? HASHED_ASSET_CACHE_CONTROL
        : STATIC_FILE_CACHE_CONTROL,
    },
  });
}

serve({
  routes: { ...staticRoutes, [`${API_PREFIX}/*`]: proxyToApiGateway },
  fetch: (request) => serverEntry.fetch(request),
});
