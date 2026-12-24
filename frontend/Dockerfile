# syntax=docker/dockerfile:1

FROM oven/bun:latest AS build
WORKDIR /app

COPY package.json bun.lock bunfig.toml .gitignore ./
COPY api-gateway/package.json api-gateway/
COPY frontend/package.json frontend/
RUN bun install --frozen-lockfile

COPY api-gateway api-gateway
COPY frontend frontend

WORKDIR /app/frontend
ENV NODE_ENV=production
RUN bun run build \
    && bun build --compile --minify --sourcemap --outfile /app/frontend/server server.ts

FROM gcr.io/distroless/base-debian13:nonroot AS release
WORKDIR /app

COPY --from=build /app/frontend/server ./server
COPY --from=build /app/frontend/dist/client ./dist/client

ENV NODE_ENV=production
EXPOSE 3000/tcp

CMD ["./server"]
