# SmartPredict Production Readiness — Security Review (M6)

**Date:** 2026-12-04  
**Repository:** `C:\Users\BARTARCCC\Desktop\Customer Churn Prediction`  
**Scope:** FastAPI inference service, configuration defaults, artifact integrity checks, and deployment configuration  
**Status:** Source-reviewed and covered by focused regression tests; Docker runtime remains **NOT VERIFIED**

This review records what the current working tree actually enforces. It does not
claim that the service has been penetration-tested or that a container image has
been built and run in this environment.

---

## 1. Executive summary

| Area | Current control | Evidence level |
| --- | --- | --- |
| Authentication | Shared `X-API-Key` compared with `hmac.compare_digest` | Source + tests |
| Secure default | `allow_unauthenticated=False`; unauthenticated access requires an explicit opt-in | Source + tests |
| Production guard | Startup rejects a missing key and rejects `allow_unauthenticated=true` | Source + tests |
| Key input safety | Non-ASCII keys rejected; keys never emitted in repr | Source + tests |
| Request-size limits | Middleware counts actual ASGI body bytes, not only `Content-Length` | Source + tests |
| Batch limits | `max_batch_records` enforced after schema validation and before inference | Source + tests |
| Error hygiene | Structured error envelope; paths and tracebacks redacted | Source + tests |
| Artifact drift detection | SHA-256 checksums over four bundle files | Source + tests |
| Artifact authenticity | **Not provided** by checksums | Documented limitation |
| TLS termination | **Not provided** by the application | Deployment responsibility |
| Rate limiting / abuse protection | **Not implemented** in the application | Residual risk |
| Docker build/run verification | **NOT VERIFIED** in this environment | Blocked by unavailable daemon |

The most important distinction in this review is **integrity versus
authenticity**, described in section 6. The checksums detect accidental or
post-training drift. They do not prove who produced the bundle.

---

## 2. Authentication and authorization

### 2.1 Current behavior

- `Settings.allow_unauthenticated` defaults to `False`.
- If `api_key` is configured, every HTTP request must present the configured
  header value. The default header is `X-API-Key`.
- Comparison uses `hmac.compare_digest`, avoiding a simple early-exit string
  comparison.
- If no `api_key` is configured, requests are rejected unless the operator
  explicitly sets `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true`.
- In `production`, the settings validator rejects both:
  - a missing `SMARTPREDICT_API_KEY`, and
  - `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true` even when a key exists.
- Non-ASCII keys are rejected because `hmac.compare_digest` requires compatible
  string types and an ASCII key avoids ambiguous encoding at the HTTP boundary.
- The key field uses `repr=False`, so normal settings representations do not
  print the secret.

### 2.2 Regression coverage

- `tests/test_api/test_api_security.py::test_default_settings_require_authentication`
- `tests/test_api/test_api_security.py::test_production_rejects_unauthenticated_opt_in`
- `tests/test_api/test_api_security.py::test_api_key_is_required_when_configured`
- `tests/test_api/test_api_security.py::test_production_auth_accepts_only_the_configured_key`
- `tests/test_api/test_api_security.py::test_non_ascii_api_key_is_rejected`
- `tests/test_api/test_api_security.py::test_development_mode_requires_explicit_unauthenticated_opt_in`

### 2.3 Limitations

- Authentication is a single shared secret. There are no per-client identities,
  scopes, rotation, revocation, or audit trail.
- The application does not terminate TLS. Deployments must place it behind a TLS
  terminating proxy or ingress, or keep traffic on a trusted private network.
- There is no application-level rate limiting or brute-force backoff. A public
  deployment should add a gateway or reverse-proxy control.
- Authentication is not authorization: any holder of the key can call every
  endpoint exposed by the service.

---

## 3. Request handling and input limits

- The request-guard middleware operates on the ASGI scope before application
  routing.
- It rejects invalid `Content-Length` values with HTTP 400.
- It rejects a declared length above `SMARTPREDICT_MAX_REQUEST_BYTES` with HTTP
  413.
- It also counts bytes actually received while the body is streamed, so an
  understated `Content-Length` or a chunked body cannot bypass the ceiling.
- The batch endpoint enforces `SMARTPREDICT_MAX_BATCH_RECORDS` after request
  schema validation and before inference.
- Prediction inputs remain subject to the dataset contract: required columns,
  numeric ranges, categorical domains, and target-column handling.

Regression coverage includes `tests/test_api/test_request_guards.py` and the
batch-limit test in `tests/test_api/test_api_security.py`.

Residual risks:

- Limits are process-local and do not protect against distributed floods.
- Very large individual fields inside an otherwise small JSON body can still
  consume memory proportionally to the accepted body size.
- Model inference costs are not separately bounded per request.

---

## 4. Error handling and information disclosure

- Domain failures are converted into a consistent envelope:
  `{"detail": {"code": "...", "message": "..."}}`.
- Error codes distinguish artifact unavailability, validation failures,
  prediction failures, configuration failures, and internal errors.
- Public messages pass through `sanitize_public_text`, which redacts Windows and
  Unix paths and traceback file lines and truncates long messages.
- `/model/info` projects an explicit allow-list of metadata sections and
  sanitizes path-like values.
- Unexpected exceptions return a generic internal-error response rather than a
  traceback.

Residual risks:

- Redaction is pattern-based, not a formal information-flow proof.
- Logs may contain more operational detail than API responses. Log access must
  be restricted in production.
- Error messages can still reveal coarse failure classes; this is intentional
  for client-side handling.

---

## 5. Artifact loading boundary

Before deserialization, the loader validates:

- required bundle files exist;
- the metadata schema and required sections are present;
- the recorded runtime contract matches the active critical package versions and
  Python major/minor version;
- recorded SHA-256 checksums match the current files.

Checksum comparison is case-insensitive so a records-preserving hexadecimal case
change does not create a false mismatch. Unreadable files are normalized into a
domain `ArtifactError` instead of leaking a raw `OSError`.

Regression coverage includes `tests/test_models/test_contract.py` and the
deployment contract-loader tests.

---

## 6. Integrity versus authenticity

This distinction is deliberate and must remain explicit in documentation.

### 6.1 What the checksums provide (integrity)

`artifact_integrity.files` records SHA-256 digests for the model, preprocessor,
comparison report, and final test report. The metadata file itself is excluded
because it contains the integrity payload. On load, the recorded digests are
recomputed and compared. This detects:

- accidental edits;
- partial file copies;
- truncated or swapped bundle components;
- post-training drift between files and metadata.

### 6.2 What the checksums do not provide (authenticity)

The digests are self-reported. An attacker who can rewrite a bundle file and
also rewrite `model_metadata.json` can produce a mutually consistent but
malicious bundle. The checksums are therefore **not**:

- a digital signature;
- a keyed MAC;
- a provenance attestation;
- evidence of which person or pipeline produced the files.

Authenticity requires an external trust root, such as a signed artifact, a
keyed signature verified with a public key shipped out-of-band, or a build system
attestation. No such mechanism is implemented here. Deployment pipelines must
protect the artifact directory and metadata file as trusted inputs.

---

## 7. Configuration and secrets hygiene

- `.env.example` documents `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false` and leaves
  the API key commented out with a placeholder.
- The repository does not contain a populated `.env` file.
- Docker Compose requires `SMARTPREDICT_API_KEY` through
  `${SMARTPREDICT_API_KEY:?...}` and sets
  `SMARTPREDICT_ALLOW_UNAUTHENTICATED="false"`.
- The runtime dependency manifest is intentionally reduced to a CPU-only serving
  set and is installed with `--no-deps` in the image build.
- Secrets must still be supplied by the deployment environment and must not be
  baked into images or committed to Git.

Residual risks:

- A developer can still opt into unauthenticated access in a non-production
  environment and then expose that environment accidentally.
- There is no automated secret scanning in the repository-local checks.
- Container image build/run and Compose behavior are **NOT VERIFIED** here
  because the Docker daemon is unavailable.

---

## 8. Verification status

| Check | Status |
| --- | --- |
| Source review of auth, middleware, errors, loader, settings | Complete |
| Focused auth and request-guard tests | Passed in this pass |
| Focused integrity and artifact-boundary tests | Passed in this pass |
| Full test suite | Recorded in `progress_report.md` |
| Ruff and Mypy | Recorded in `progress_report.md` |
| Docker image build and container run | **NOT VERIFIED** (daemon unavailable) |
| GitHub Actions execution | **NOT VERIFIED** locally |
| External penetration test | Not performed |

---

## 9. Recommended next steps (outside this phase)

1. Terminate TLS at a trusted proxy and enforce HTTPS-only access.
2. Add gateway-level rate limiting and request authentication monitoring.
3. Introduce key rotation and, if multiple consumers exist, per-client
   credentials or scoped tokens.
4. Add signed artifacts or build provenance if bundles cross trust boundaries.
5. Add automated dependency and secret scanning to CI.
6. Build and run the pinned image in an environment with a Docker daemon and
   record the results before making any deployment-success claim.

---

## 10. Comprehensive audit addendum

### `.streamlit/secrets.toml` and archive handling

A local `.streamlit/secrets.toml` exists in this working directory/uploaded project archive. It is **not tracked by Git**, is explicitly ignored, is excluded from API Docker build context, is not included in the built core wheel, and is not printed. It contains `SMARTPREDICT_API_KEY`; it is non-empty and does not match `replace-with-a-unique-ascii-secret`. Other local key names present are `SMARTPREDICT_API_BASE_URL`, `SMARTPREDICT_API_KEY_HEADER`, `SMARTPREDICT_API_PREFIX`, `SMARTPREDICT_CONNECT_TIMEOUT`, `SMARTPREDICT_READ_TIMEOUT`. Only key names and a placeholder-comparison result were checked; **no secret value was printed or written to reports**. `.streamlit/secrets.toml.example` is harmless. `.env.example`, `.env` handling, `data`, `artifacts`, `.dockerignore`, and wheel contents were checked.

**Human action:** if the non-template key is a real credential and this project archive was shared, rotate it out-of-band and audit recipients. Do not reproduce it. The local file is preserved. No automated secret scanner, external penetration test, or Docker secret-layer check was performed.

### Dashboard security

`dashboard` is server-side Streamlit; HTTPX only; no browser-side key; no `joblib`; no artifacts; no internal model objects; no preprocessing or prediction reimplementation. `X-API-Key` stays in server-side config. `SmartPredictApiClient` excludes key from `repr`, error text, downloads, logs, and secret redaction. No predictions/customer uploads cached. `GET /schema`, `/limits`, `/model/info`, `/status`, `/health` behind same API key; safe public projection. `/docs` not an unauthenticated bypass. No CORS weakening. No public deployment or Docker for dashboard in scope.

**Batch hardening:** UTF-8/`utf-8-sig`, `dtype=str`, `keep_default_na=false`, `na_filter=false`, `on_bad_lines=error`, `.csv`, 25 MiB app check + `maxUploadSize`, no persistence; raw required columns, no silent blank removal; duplicate headers normalized only for detection and rejected; duplicate `customerID` checked globally before chunking; target/extra excluded; original identifiers/order; no fake output. Chunks sequential; actual compact UTF-8 `{"records":...}` size; max count/bytes from `/limits`; no fabricated rows; atomic failed chunks explicit; no raw error body; no server metadata in download; CSV formula injection escaped. No total concurrent memory cap; proxy/resource limits recommended.

**Uploaded data:** no API key in downloaded CSV; no path; no external analytics; no app persistence; no formula execution; no sensitive metadata. `Streamlit` receives uploads server-side; public deployments require TLS/access control/data retention policy. No external pen test.

### API/deployment security re-verification

- Secure `allow_unauthenticated=false`; `hmac.compare_digest`; ASCII key; production key + no opt-out; no key repr/log.
- Correct **`GET /api/v1/health`** healthcheck + key; no versioned `/health` bypass; `/status` lightweight and not readiness; actual `healthcheck_exit=0`.
- Request actual-byte `Content-Length` + chunked handling; invalid length; `max_request_bytes`; `max_batch_records`; atomic validation. `429` currently dashboard-generic, no backend rate limiting.
- `PredictionValidationError/DataValidationError/ConfigurationError/ExplainabilityError` current mapping as source; `PredictionError` `500`; artifact `503`; unexpected `500`; sanitized no traceback; `errors` only schema `422`. `ExplainabilityError` current `400` no SHAP route, future remap recommendation.
- No CORSMiddleware, no debug/public model files; public metadata allowlist + `_sanitize_metadata`; `/schema` no paths; `/limits` safe; no key exposure.
- `.dockerignore` now `.streamlit`, `dashboard`, `.env`, `data`, `artifacts`, `.git`, `.venv`, build; nonroot; read-only mounts; no artifact in image; no runtime claim. Docker remains **NOT VERIFIED**.
- `joblib` only `models.loader` production; checksums integrity not authenticity; no signature; trusted artifacts + isolated install required.
- No `pip-audit`, OSV, secret scanner, external pen test, CI, or Docker execution claimed. Global `pip check` has unrelated conflicts; fresh isolated core passed. `streamlit` separate not installed in core wheel.
