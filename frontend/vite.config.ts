import tailwindcss from "@tailwindcss/vite";
import { tanstackStart } from "@tanstack/react-start/plugin/vite";
import viteReact from "@vitejs/plugin-react";
import { defineConfig } from "vite";

const proxy = {
  "/api": {
    target: process.env.UPSTREAM_API_GATEWAY_URL ?? "http://localhost:3001",
    changeOrigin: true,
    rewrite: (path: string) => path.replace(/^\/api/, ""),
  },
};

const config = defineConfig({
  resolve: { tsconfigPaths: true },
  plugins: [
    tailwindcss(),
    tanstackStart({
      router: {
        quoteStyle: "double",
        codeSplittingOptions: { defaultBehavior: [] },
      },
      pages: [{ path: "/" }],
      sitemap: { enabled: true, host: "https://sciencemex.com" },
    }),
    viteReact({ compiler: true }),
  ],
  build: {
    target: "esnext",
  },
  server: { proxy },
  preview: { proxy },
});

export default config;
