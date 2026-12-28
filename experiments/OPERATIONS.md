# Running the evidence reader

Use the service for a small, curated set of passages. The registry is server-owned. Clients submit a question and an optional retrieval mode. The service returns a source-linked quote or declines. The process keeps its own queue, counters and cache. It has no shared persistence or replication.

## Start locally

Use Python 3.12 from the repository root. The example uses a fresh credential in one shell and a local HTTP listener. Keep the shell open for the request below.

```bash
python -m pip install -r experiments/requirements.txt
export READER_TOKEN="$(python -c 'import secrets; print(secrets.token_urlsafe(32))')"
python experiments/service.py --config experiments/example-registry.json --download &
reader_pid=$!
```

Wait for startup to finish. Omit `--download` once the pinned model files are under `.experiments/data`. The service checks their hashes at startup. Use `--data PATH` for a different directory. The optional `--review` flag fits the review model on the pinned RAGTruth data before serving. This takes longer and supplies a diagnostic score for answered questions.

```bash
curl -fsS http://127.0.0.1:8090/ready
curl -fsS -H "Authorization: Bearer $READER_TOKEN" -H 'Content-Type: application/json' \
  -d '{"question":"Where did the team place the weather station?"}' \
  http://127.0.0.1:8090/v1/answer
curl -fsS -H "Authorization: Bearer $READER_TOKEN" http://127.0.0.1:8090/metrics
kill "$reader_pid"
```

The [example registry](example-registry.json) gave the following response fields on the first request. Repeating the request changed `cache` to `hit`. The source slice `text[81:104]` is the answer. With review enabled the response also includes `review_score`.

```json
{
  "answer": "the roof of the library",
  "citation": {"source": "handoff", "version": 1, "start": 81, "end": 104},
  "reason": "answered",
  "cache": "miss"
}
```

## Request contract

- POST `/v1/answer` accepts a JSON body of at most 4,096 bytes. A trimmed question must contain 1 to 512 characters and fit within 192 reader tokens. The optional `mode` is `search` or `linked`. Unknown fields are rejected.
- An abstention returns status 200, null answer and citation, and `insufficient_evidence`. A quote verifies provenance. It cannot establish truth.
- A client may read only allowed IDs whose documents are visible, unrevoked and either public or in the same tenant. Set the tenant explicitly on private documents. Omitted tenant defaults to public. Give each client a separate randomly generated credential of at least 32 ASCII characters without spaces.
- The registry allows up to 64 documents of 6,000 characters each and 128 clients. Keep passages short enough for the reader. Bump the version for edited documents. Configuration and environment credentials load at startup. Restart the service to apply edits, rotate credentials or withdraw access. Editing the file alone has no effect on a running process.
- GET `/live` checks the process. GET `/ready` reports 503 when all eight work slots are occupied. Authenticated GET `/metrics` exposes aggregate counters across clients, including HTTP statuses, elapsed seconds, in-flight work and cache entries. Restrict metrics access at the gateway in a multi-tenant deployment.
- The default limit is 120 questions per principal per fixed minute. One worker processes inference. Up to eight distinct requests can run or wait. Identical in-flight requests share a result. A caller timing out after 15 seconds does not cancel an active model call.
- The cache stores up to 256 responses for 120 seconds. The key includes the principal, authorization scope, registry generation, model settings, mode and trimmed question. Changes in the live registry invalidate old entries. Restarting discards all entries.

| Status | Interpretation | Operator response |
| --- | --- | --- |
| 401 or 403 | Bad credential or no authorized sources | Check the environment variable, tenant and document grants. |
| 413, 415 or 422 | Body, content type or question validation failed | Check byte size, JSON fields and token length. |
| 429 or 503 | Rate window or queue full | Honor Retry-After when present and reduce concurrency. |
| 504 | Body or inference deadline expired | Check saturation before retrying. |
| 500 | Internal processing failed | Inspect model inputs and source versions locally. Remove the instance from traffic if failures persist. |

## Container packaging

The [Dockerfile](Dockerfile) uses a non-root process. Build from the repository root with models separate from the image. The commands assume the local run already populated the model directory, the credential remains set and the service has stopped. The image recipe has not been built in the reference environment.

```bash
docker build -f experiments/Dockerfile -t evidence-reader:local .
docker run --rm --read-only --tmpfs /tmp -p 127.0.0.1:8090:8090 -e READER_TOKEN \
  -v "$PWD/.experiments/data:/models:ro" \
  -v "$PWD/experiments/example-registry.json:/config/registry.json:ro" evidence-reader:local
unset READER_TOKEN
```

Make the mounted files readable by UID 10001. Keep raw data, credentials and registry content out of the image. Use a trusted local network boundary or a gateway with TLS and access controls. Multiple workers would have independent caches and rate limits.

## Verify a change

Run the [public checks](validation.md), execute the [notebooks](README.md) and rerun `python experiments/benchmark.py http --download`. Inspect `.experiments/release/http.json` for changed answers, scope mixing, citation failures and latency. Compare timings on the same hardware with the same traffic mix. For rollback, stop the instance and restore the previously tested code, dependencies, model manifest and registry together. Preserve current revocations and credential rotations. Check readiness and a known answer before resuming traffic.
