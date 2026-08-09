# Deploying TraceMind

## Local (no deployment at all)

```bash
python3 -m tracemind.cli serve
```

This is the intended way to use TraceMind for a single service or while debugging. There is nothing
to operate.

## Docker Compose

```bash
TRACEMIND_API_KEY=$(openssl rand -hex 24) docker compose -f deploy/docker-compose.yml up -d
```

## Kubernetes

```bash
kubectl apply -f deploy/kubernetes.yaml
```

A StatefulSet with **one replica**, on purpose. The default store is a single SQLite file with a
single writer (ADR-0003); more replicas would split traces across volumes and serialize writes. If
you need horizontal scale, replace the store implementation first - the interface is nine methods.

## Pointing an existing OpenTelemetry app at it

```bash
export OTEL_EXPORTER_OTLP_ENDPOINT=http://tracemind.tracemind.svc:4318
export OTEL_EXPORTER_OTLP_PROTOCOL=http/protobuf
```

TraceMind accepts OTLP/HTTP JSON at `/v1/traces` and infers LLM spans from the GenAI semantic
conventions, so no code change is needed (ADR-0006).

## Operational notes

- **Retention** is explicit: `tracemind prune --older-than-days 30`, wired up as a CronJob above.
- **Auth**: set `TRACEMIND_API_KEY` whenever the collector is not bound to localhost. `/healthz`
  stays open so probes keep working.
- **TLS** is not terminated by the stdlib server. Put it behind an ingress or a sidecar.
- **Backups**: stop writes briefly and copy the `.db`, `.db-wal` and `.db-shm` files, or use
  `sqlite3 tracemind.db ".backup out.db"`.
