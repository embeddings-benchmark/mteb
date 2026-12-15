# mteb.api

FastAPI surface that powers the leaderboard frontend.

## Install

```sh
pip install -e ".[api]"
```

## Run

```sh
uvicorn mteb.api.app:app --reload --port 8000
```

First call to `/v1/benchmarks/{name}/scores` downloads the results repo to
`~/.cache/mteb` (slow once, fast forever after). Set `PRELOAD=1` to
warm the cache on startup in a background thread.

## Endpoints

Data routes are mounted under `/v1/`; infra routes (`/health`, `/metrics`,
`/robots.txt`, `/favicon.ico`, `/og/*`) stay at the root.

| Method | Path                                 | Returns                                                                                   |
|--------|--------------------------------------|-------------------------------------------------------------------------------------------|
| GET    | `/health`                            | `{"ok": true}`                                                                            |
| GET    | `/v1/benchmarks/menu`                | Nested menu tree (matches frontend `MenuEntry[]`).                                        |
| GET    | `/v1/benchmarks`                     | Flat list of leaderboard benchmarks.                                                      |
| GET    | `/v1/benchmarks/{name}`              | Single benchmark metadata.                                                                |
| GET    | `/v1/benchmarks/{name}/scores`       | Full summary with rows, per-task scores, per-task-type means. (Legacy alias: `/summary`.) |
| GET    | `/v1/tasks/{name}/descriptive_statistics` | Per-split descriptive statistics for the task (raw JSON, structure varies by task type).  |

Each summary row also carries `btScore`, `btScoreLow`, `btScoreHigh`: a Bradley-Terry rating
(centered on 1000) from per-task head-to-head wins, with a 95% bootstrap interval
over tasks. On each task, a model with a score beats one without, and two models that
both lack a score tie (see `mteb/benchmarks/_bradley_terry.py`).

JSON keys are emitted in `camelCase` to match the frontend types in
`leaderboardv2/src/lib/types.ts`.

## Modality experiments

Summary and per-language responses retain explicit `corpus_modalities` and
`query_modalities` in each row's `experiments` object. These describe inputs supplied
to the evaluation, not a guarantee that the model consumes every supplied modality.
Historical runs without these fields remain unclassified; model capabilities do not
establish the inputs used by a run.

Both responses expose `experimentId`, an opaque identifier, and `modelRevision`
when a modality run's revision is available. Join rows by model name and
`experimentId`, not by experiment kwargs alone: two revisions can share the same
kwargs. These API fields do not modify the saved experiment configuration.

The summary retains separate candidate runs for the frontend to filter and select
one complete experiment per model. Modality task scores require all declared
split/subset pairs for the selected query languages. Missing tasks keep aggregate
scores null and remain in the response's task list, so the client can distinguish a
partial run from a complete benchmark result.

When the frontend narrows tasks, request the same task scope for per-language data:

```text
GET /v1/benchmarks/ViDoRe(v3.1)/per-language?tasks=Vidore3HrRetrieval.v2
```

`tasks` accepts comma-separated or repeated names belonging to the benchmark.
Omitting it preserves benchmark-wide aggregation. Cache entries are scoped to the
selected tasks. Existing benchmark definitions, historical task versions, and
ranking rules are unchanged; corpus controls and winner selection belong in the
frontend.

## CORS

Defaults allow all origins (`*`) — this is a public read-only service.
Restrict with `CORS_ORIGINS=https://a.com,https://b.com`.

## Observability

Per-route Prometheus metrics are exposed at `/metrics` (counter, latency
histogram, in-flight gauge, exceptions). The `handler` label is the matched
route template, so cardinality stays bounded.

OpenTelemetry tracing ships via OTLP HTTP — one span per request, with
W3C `traceparent` context extracted from inbound headers. Metrics and
logs are deliberately *not* wired through OTEL (Prometheus already
handles metrics; stdlib logging is left alone). The pipeline is a no-op
unless `OTEL_EXPORTER_OTLP_ENDPOINT` is set, so local dev and the test
suite don't try to push to a collector that isn't there.

| Env var                       | Purpose                                                                            |
|-------------------------------|------------------------------------------------------------------------------------|
| `OTEL_EXPORTER_OTLP_ENDPOINT` | Collector base URL, e.g. `http://localhost:4318`. Setting this turns telemetry on. |
| `OTEL_SERVICE_NAME`           | Service name tagged on every signal. Defaults to `mteb-api`.                       |
| `OTEL_RESOURCE_ATTRIBUTES`    | Extra `key=value,key=value` pairs merged into the resource.                        |
| `OTEL_EXPORTER_OTLP_HEADERS`  | Auth headers for hosted collectors (Honeycomb, Grafana Cloud, etc.).               |
