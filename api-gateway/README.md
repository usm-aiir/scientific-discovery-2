# API Gateway

The public API of the web app. It checks every request and every reply of the
[backend](../backend/README.md), and streams the answer to the browser. `src/schemas.ts` describes
the data; the frontend uses the same file.

| Variable      |                                                           |
| ------------- | --------------------------------------------------------- |
| `BACKEND_URL` | where the backend is, for example `http://localhost:8000` |
| `PORT`        | 3000 by default                                           |

`bun run dev` starts it. Run `bun run fmt` and `bun run typecheck` after a change.
