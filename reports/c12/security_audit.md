# C12 Security Audit Report

**Scope:** Express BFF server, environment configuration, upstream HTTP client, React dashboard bundle, CSV handling, and dependencies  
**Date:** 2026-12-14  

## Summary Classification

| Security Control | Status | Evidence |
|---|---|---|
| Server-side API key isolation & zero browser secrets | **PASS** | `SMARTPREDICT_API_KEY` read only in `src/server/config.ts`; `grep` over `dist/` confirmed zero key values or private secrets in browser JS |
| Fail-closed authentication defaults & production guard | **PASS** | `.env.example` changed from `true` to `SMARTPREDICT_ALLOW_UNAUTHENTICATED=false`; `getSettings()` enforces strict auth and HTTPS upstream in `production` |
| SSRF protection on upstream base URL | **PASS** | `validateUpstreamBaseUrl()` blocks loopback, RFC1918 private IPs, CGNAT, link-local metadata (`169.254.0.0/16`), `.local`/`.internal`, credentials, queries, and plain `http://` |
| Strict CORS policy (no wildcard `*`) | **PASS** | `corsMiddleware()` in `src/server/app.ts` allows only same-origin or `SMARTPREDICT_ALLOWED_ORIGINS` and rejects untrusted `OPTIONS` preflight with HTTP `403` |
| HTTP security headers & cache prohibition | **PASS** | Disables `X-Powered-By`, sets `nosniff`, `no-referrer`, `same-origin` COOP, `Permissions-Policy`, and `Cache-Control: no-store` |
| Per-IP rate limiting & response size caps | **PASS** | `src/server/rateLimit.ts` enforces `120/min` general and `30/min` predict limits; `upstreamClient.ts` caps upstream responses at `2 MB`; JSON body capped at `1 MB` |
| Error message scrubbing & path redaction | **PASS** | `sanitizeErrorMessage()` strips Bearer tokens, `api_key=...`, and URL credentials; `projectPublicMetadata()` omits `raw_path` and integrity digests |
| CSV upload bounds & formula injection mitigation | **PASS** | `src/client/batch.ts` enforces `.csv`, allowed MIME types, `<= 25 MiB`, `<= 50,000` rows, traversal-stripped filenames, and formula-prefix escaping on export |
| Dependency vulnerability audit | **PASS** | `bun audit` reported `0` vulnerabilities across `210` packages |
| Live authenticated upstream penetration / key rotation check | **BLOCKED** | `SMARTPREDICT_API_KEY` is not provisioned in this workspace |

## Hardening Changes Applied in C12

1. **Configuration & Default Posture (`.env.example`, `src/server/config.ts`)**:
   - Changed `.env.example` from `SMARTPREDICT_ALLOW_UNAUTHENTICATED=true` to `false`.
   - Forced `allowUnauthenticated = false` and `allowLocalUpstream = false` whenever `environment === 'production'`.
   - Added explicit SSRF validation (`validateUpstreamBaseUrl`) blocking private/metadata IP ranges, `.local`/`.internal` hostnames, embedded `user:pass@` URLs, query parameters, fragments, and non-HTTPS URLs unless `SMARTPREDICT_ALLOW_LOCAL_UPSTREAM=true` in non-production.
   - Validated `SMARTPREDICT_API_KEY_HEADER` with `/^[A-Za-z0-9-]+$/`.

2. **Express Perimeter & Transport Controls (`src/server/app.ts`, `src/server/rateLimit.ts`, `src/server/upstreamClient.ts`)**:
   - Enabled `app.disable('x-powered-by')` and `app.set('trust proxy', 1)`.
   - Added security headers across every response (`X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, `Cross-Origin-Opener-Policy: same-origin`, `Permissions-Policy: camera=(), microphone=(), geolocation=()`) and `Cache-Control: no-store` on API routes.
   - Replaced wildcard/missing CORS behavior with an explicit same-origin + `SMARTPREDICT_ALLOWED_ORIGINS` allowlist (`403` on untrusted `OPTIONS`, never `Access-Control-Allow-Origin: *`).
   - Added bounded sliding-window rate limiting (`MAX_TRACKED_KEYS = 10_000`) returning HTTP `429` with `Retry-After` and standard `X-RateLimit-*` headers.
   - Added `MAX_UPSTREAM_RESPONSE_BYTES = 2_000_000` stream check and `sanitizeErrorMessage()` to prevent credential leakage or memory exhaustion from malformed upstream responses.

3. **Bundle & CSV Safety (`src/server/artifacts.ts`, `src/client/batch.ts`)**:
   - `projectPublicMetadata()` excludes local filesystem paths (`dataset.raw_path`) and internal hashes.
   - `validateCsvFileMeta()` rejects non-`.csv` files, disallowed MIME types, empty uploads, and files `> 25 MiB`; `readCsvFile()` enforces `<= 50,000` rows.
   - `sanitizeUploadedFilename()` strips path traversal segments and control characters before displaying filenames in the UI.
   - `predictionsToCsv()` neutralizes spreadsheet formula-injection prefixes (`=`, `+`, `-`, `@`, `\t`, `\r`).

4. **Remaining Security Limitations**:
   - In-memory rate limiting is single-process only and resets on restart.
   - TLS termination, WAF rules, and key rotation must be enforced by the hosting platform (Render / reverse proxy).
   - Authenticated Render calls cannot be tested until a secret `SMARTPREDICT_API_KEY` is configured at runtime.
