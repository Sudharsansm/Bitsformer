# Deploying Bitsformer

## Before you deploy

**You need a trained model.** None is included, and an untrained model writes noise. Train one, test it on your
own data, and only then serve it.

| check | |
|---|---|
| quality measured on data like yours | `bitsformer evaluate` |
| device works | `bitsformer check --device cuda` |
| memory and speed measured on the target machine | `bitsformer bench --model folder` |
| licence and rights for your training data | your responsibility |

## 1. One machine, no container

```bash
pip install .
export BITSFORMER_API_KEY=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
bitsformer serve --model out/m/final --task text-generation        # 127.0.0.1:8000
```

## 2. Docker

```bash
docker build -t bitsformer:0.1.0 .
docker run -d -p 127.0.0.1:8000:8000 -e BITSFORMER_API_KEY -v "$PWD/out/m/final:/model:ro" bitsformer:0.1.0
```

The container runs as a non-root user. It listens on all interfaces **inside** the container, so it refuses to
start without a key. The model folder must be readable by user id 10001.

## 3. With TLS and rate limits

`deploy/docker-compose.yml` adds nginx in front (`deploy/nginx.conf`). Put your certificate in `certs/` and the
model in `models/current/`, then follow the comment at the top of the compose file.

## Settings

| option | default | meaning |
|---|---|---|
| `--task` | text-generation | also chat, text-classification, question-answering, translation, ... |
| `--device` | cpu | `cuda` is written but untested |
| `--max-input-bytes` | 8192 | longest prompt or input |
| `--max-queue` | 8 | requests held at once, including the running one; more get 503 |
| `--max-seconds` | 120 | stops OpenAI-style writing after this long (not `/predict`) |
| `BITSFORMER_API_KEY` | none | required unless listening on this machine only |

New text is capped at 2048 bytes per request.

## Watching it

* `GET /health`: the process answers. `GET /ready`: it accepts work.
* `GET /metrics` (with the key): responses by status, time spent, bytes written, requests in progress, in
  Prometheus text format.
* One log line per request: method, path, status, time. Prompts and replies are not logged.
* `SIGTERM` stops accepting connections and finishes the requests already running.

## How much traffic

**One model call runs at a time per server process.** There is no batching, so throughput is low. For more,
run several copies behind a load balancer; each loads its own model. This has not been load tested. For high
traffic you need a batching inference engine, and none supports Bitsformer today.

## Not included

TLS in the server itself, per-user keys or quotas, request batching, autoscaling, Kubernetes files, a model
registry, content filtering, monitoring dashboards and alerts.
