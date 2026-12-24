declare namespace NodeJS {
  interface ProcessEnv {
    UPSTREAM_API_GATEWAY_URL?: string;
  }
}

declare module "*/dist/server/server.js" {
  const serverEntry: { fetch(request: Request): Response | Promise<Response> };
  export default serverEntry;
}
