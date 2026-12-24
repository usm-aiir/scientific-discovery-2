# syntax=docker/dockerfile:1

FROM oven/bun:latest AS build
WORKDIR /app

COPY package.json bun.lock bunfig.toml ./
COPY api-gateway/package.json api-gateway/
COPY frontend/package.json frontend/
RUN bun install --frozen-lockfile

COPY api-gateway/tsconfig.json api-gateway/
COPY api-gateway/src api-gateway/src

WORKDIR /app/api-gateway
ENV NODE_ENV=production
RUN bun build --compile --minify --sourcemap --outfile /app/api-gateway/server src/index.ts

FROM gcr.io/distroless/base-debian13:nonroot AS release
WORKDIR /app

COPY --from=build /app/api-gateway/server ./server

ENV NODE_ENV=production
EXPOSE 3000/tcp

HEALTHCHECK --interval=30s --timeout=3s --start-period=5s --retries=3 CMD ["./server", "--health"]

CMD ["./server"]
