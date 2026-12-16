import http from 'node:http';
import https from 'node:https';
import type { ServerSettings } from './config.js';
import {
  validateHealthResponse,
  validateLimitsResponse,
  validateLiveResponse,
  validateModelInfoResponse,
  validatePredictionResponse,
  validateSchemaResponse,
  validateStatusResponse,
} from './responseValidators.js';
import type {
  ErrorResponse,
  HealthResponse,
  LimitsResponse,
  ModelInfoResponse,
  PredictionResponse,
  SchemaResponse,
  StatusResponse,
} from './types.js';

export class UpstreamApiError extends Error {
  readonly statusCode: number | null;
  readonly code: string;
  readonly latencyMs: number;
  readonly retryAfterSeconds?: number;

  constructor(
    statusCode: number | null,
    code: string,
    message: string,
    latencyMs = 0,
    retryAfterSeconds?: number,
  ) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
    this.latencyMs = latencyMs;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export interface RawHttpResponse {
  statusCode: number;
  headers: Record<string, string | string[] | undefined>;
  bodyText: string;
  latencyMs: number;
}

export interface UpstreamRequestOptions {
  method: 'GET' | 'POST';
  path: string;
  body?: unknown;
  includeAuth: boolean;
  connectTimeoutMs: number;
  readTimeoutMs: number;
}

export type TransportFn = (
  url: URL,
  options: UpstreamRequestOptions & { headers: Record<string, string> },
) => Promise<RawHttpResponse>;

const MAX_UPSTREAM_RESPONSE_BYTES = 2_000_000;

function sanitizeErrorMessage(
  rawMessage: unknown,
  fallback: string,
  secretToScrub?: string | null,
): string {
  if (typeof rawMessage !== 'string') return fallback;
  const trimmed = rawMessage.trim();
  if (!trimmed) return fallback;
  let scrubbed = trimmed
    .replace(/(Bearer\s+)[A-Za-z0-9._~+/-]+/gi, '$1[redacted]')
    .replace(/(x-api-key\s*[:=]\s*)[^\s,;]+/gi, '$1[redacted]')
    .replace(/(api[_-]?key\s*[:=]\s*)[^\s,;]+/gi, '$1[redacted]')
    .replace(/("(?:api[_-]?key|x-api-key)"\s*:\s*)"[^"]+"/gi, '$1"[redacted]"')
    .replace(/(https?:\/\/)([^/\s:@]+):([^/\s@]+)@/gi, '$1[redacted]@');
  if (secretToScrub && secretToScrub.length >= 4) {
    scrubbed = scrubbed.split(secretToScrub).join('[redacted]');
  }
  return scrubbed.length > 300 ? `${scrubbed.slice(0, 297)}...` : scrubbed;
}

function defaultNodeTransport(
  url: URL,
  options: UpstreamRequestOptions & { headers: Record<string, string> },
): Promise<RawHttpResponse> {
  return new Promise((resolve, reject) => {
    const start = Date.now();
    const isHttps = url.protocol === 'https:';
    const client = isHttps ? https : http;
    const payload = options.body !== undefined ? JSON.stringify(options.body) : undefined;

    const headers: Record<string, string> = { ...options.headers };
    if (payload !== undefined) {
      headers['Content-Length'] = String(Buffer.byteLength(payload, 'utf8'));
    }

    let settled = false;
    let connected = false;
    let connectTimer: NodeJS.Timeout | null = null;
    let readTimer: NodeJS.Timeout | null = null;

    const cleanup = () => {
      if (connectTimer) clearTimeout(connectTimer);
      if (readTimer) clearTimeout(readTimer);
    };

    const fail = (err: UpstreamApiError) => {
      if (settled) return;
      settled = true;
      cleanup();
      req.destroy();
      reject(err);
    };

    const req = client.request(
      url,
      {
        method: options.method,
        headers,
      },
      (res) => {
        const chunks: Buffer[] = [];
        let receivedBytes = 0;
        res.on('data', (chunk: Buffer) => {
          receivedBytes += chunk.length;
          if (receivedBytes > MAX_UPSTREAM_RESPONSE_BYTES) {
            fail(
              new UpstreamApiError(
                502,
                'invalid_response_format',
                'Upstream API response exceeded the maximum allowed size.',
                Date.now() - start,
              ),
            );
            return;
          }
          chunks.push(chunk);
        });
        res.on('end', () => {
          if (settled) return;
          settled = true;
          cleanup();
          resolve({
            statusCode: res.statusCode ?? 500,
            headers: res.headers,
            bodyText: Buffer.concat(chunks).toString('utf8'),
            latencyMs: Date.now() - start,
          });
        });
        res.on('error', () => {
          fail(
            new UpstreamApiError(
              null,
              'connection_error',
              'Connection interrupted while reading response from upstream API.',
              Date.now() - start,
            ),
          );
        });
      },
    );

    connectTimer = setTimeout(() => {
      if (!connected) {
        fail(
          new UpstreamApiError(
            504,
            'connect_timeout',
            `Timed out establishing connection to upstream API after ${options.connectTimeoutMs}ms.`,
            Date.now() - start,
          ),
        );
      }
    }, options.connectTimeoutMs);

    req.on('socket', (socket) => {
      const startReadTimer = () => {
        if (connected) return;
        connected = true;
        if (connectTimer) {
          clearTimeout(connectTimer);
          connectTimer = null;
        }
        readTimer = setTimeout(() => {
          fail(
            new UpstreamApiError(
              504,
              'read_timeout',
              `Upstream API did not respond within ${options.readTimeoutMs}ms (service may be cold-starting).`,
              Date.now() - start,
            ),
          );
        }, options.readTimeoutMs);
      };

      if (!socket.connecting) {
        startReadTimer();
      } else {
        socket.once('connect', startReadTimer);
      }
    });

    req.on('error', () => {
      fail(
        new UpstreamApiError(
          503,
          'connection_error',
          'Could not connect to the upstream SmartPredict API service.',
          Date.now() - start,
        ),
      );
    });

    if (payload !== undefined) {
      req.write(payload);
    }
    req.end();
  });
}

function parseRetryAfter(headerValue: string | string[] | undefined): number | undefined {
  const raw = Array.isArray(headerValue) ? headerValue[0] : headerValue;
  if (!raw) return undefined;
  const seconds = Number(raw.trim());
  if (Number.isFinite(seconds) && seconds >= 0) {
    return Math.min(30, Math.ceil(seconds));
  }
  return undefined;
}

function isRetryableGetFailure(err: UpstreamApiError): boolean {
  if (
    err.code === 'connection_error' ||
    err.code === 'connect_timeout' ||
    err.code === 'read_timeout'
  ) {
    return true;
  }
  return err.statusCode === 429 || err.statusCode === 502 || err.statusCode === 503 || err.statusCode === 504;
}

function defaultSleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

export class UpstreamApiClient {
  private readonly settings: ServerSettings;
  private readonly transport: TransportFn;
  private readonly sleep: (ms: number) => Promise<void>;

  constructor(
    settings: ServerSettings,
    deps?: { transport?: TransportFn; sleep?: (ms: number) => Promise<void> },
  ) {
    this.settings = settings;
    this.transport = deps?.transport ?? defaultNodeTransport;
    this.sleep = deps?.sleep ?? defaultSleep;
  }

  private buildUrl(endpointPath: string): URL {
    if (this.settings.upstreamConfigError) {
      throw new UpstreamApiError(500, 'configuration_invalid', this.settings.upstreamConfigError);
    }
    const cleanEndpoint = endpointPath.startsWith('/') ? endpointPath : `/${endpointPath}`;
    return new URL(`${this.settings.upstreamBaseUrl}${cleanEndpoint}`);
  }

  private mapErrorResponse(raw: RawHttpResponse): UpstreamApiError {
    let parsed: unknown = null;
    try {
      parsed = raw.bodyText ? JSON.parse(raw.bodyText) : null;
    } catch {
      parsed = null;
    }

    const detail = (parsed as ErrorResponse | null)?.detail;
    const retryAfter = parseRetryAfter(raw.headers['retry-after']);

    const secret = this.settings.apiKey;

    if (raw.statusCode === 401) {
      return new UpstreamApiError(
        401,
        detail?.code || 'unauthorized',
        sanitizeErrorMessage(
          detail?.message,
          'Authentication failed (HTTP 401): missing or invalid API key.',
          secret,
        ),
        raw.latencyMs,
      );
    }
    if (raw.statusCode === 403) {
      return new UpstreamApiError(
        403,
        detail?.code || 'forbidden',
        sanitizeErrorMessage(
          detail?.message,
          'Access denied (HTTP 403): API key is not authorized.',
          secret,
        ),
        raw.latencyMs,
      );
    }
    if (raw.statusCode === 429) {
      return new UpstreamApiError(
        429,
        detail?.code || 'rate_limited',
        sanitizeErrorMessage(
          detail?.message,
          'Rate limit exceeded (HTTP 429). Please wait before retrying.',
          secret,
        ),
        raw.latencyMs,
        retryAfter,
      );
    }
    if (raw.statusCode >= 500) {
      const code =
        raw.statusCode === 503
          ? detail?.code || 'service_unavailable'
          : raw.statusCode === 502 || raw.statusCode === 504
            ? 'upstream_unavailable'
            : detail?.code || 'server_error';
      const fallbackMsg =
        raw.statusCode === 500
          ? 'Upstream ML API encountered an internal error (HTTP 500).'
          : `Upstream ML API is temporarily unavailable (HTTP ${raw.statusCode}).`;
      return new UpstreamApiError(
        raw.statusCode,
        code,
        sanitizeErrorMessage(detail?.message, fallbackMsg, secret),
        raw.latencyMs,
        retryAfter,
      );
    }

    return new UpstreamApiError(
      raw.statusCode,
      detail?.code || `http_${raw.statusCode}`,
      sanitizeErrorMessage(
        detail?.message,
        `Upstream API rejected request with HTTP ${raw.statusCode}.`,
        secret,
      ),
      raw.latencyMs,
    );
  }

  async request<T>(
    opts: {
      method: 'GET' | 'POST';
      path: string;
      body?: unknown;
      includeAuth: boolean;
    },
    validator?: (payload: unknown) => payload is T,
  ): Promise<{ data: T; statusCode: number; latencyMs: number }> {
    const url = this.buildUrl(opts.path);

    if (opts.includeAuth && !this.settings.apiKey) {
      throw new UpstreamApiError(
        503,
        'api_key_not_configured',
        'Production SMARTPREDICT_API_KEY is not configured on the server.',
      );
    }

    const headers: Record<string, string> = {
      Accept: 'application/json',
    };
    if (opts.body !== undefined) {
      headers['Content-Type'] = 'application/json';
    }
    if (opts.includeAuth && this.settings.apiKey) {
      headers[this.settings.apiKeyHeader] = this.settings.apiKey;
    }

    // Safe retry policy: ONLY idempotent GET requests may retry; POST requests NEVER retry.
    const maxAttempts = opts.method === 'GET' ? 1 + this.settings.getMaxRetries : 1;
    let lastError: UpstreamApiError | null = null;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      try {
        const raw = await this.transport(url, {
          ...opts,
          headers,
          connectTimeoutMs: this.settings.connectTimeoutMs,
          readTimeoutMs: this.settings.readTimeoutMs,
        });

        if (raw.statusCode < 200 || raw.statusCode >= 300) {
          throw this.mapErrorResponse(raw);
        }

        let parsed: unknown;
        try {
          parsed = JSON.parse(raw.bodyText);
        } catch {
          throw new UpstreamApiError(
            502,
            'invalid_json',
            'Upstream API returned invalid JSON.',
            raw.latencyMs,
          );
        }

        if (validator && !validator(parsed)) {
          throw new UpstreamApiError(
            502,
            'invalid_response_format',
            'Upstream API returned an unexpected response structure.',
            raw.latencyMs,
          );
        }

        return {
          data: parsed as T,
          statusCode: raw.statusCode,
          latencyMs: raw.latencyMs,
        };
      } catch (err) {
        const apiErr =
          err instanceof UpstreamApiError
            ? err
            : new UpstreamApiError(500, 'internal_error', 'Unexpected upstream client error.');
        lastError = apiErr;

        if (opts.method !== 'GET' || attempt >= maxAttempts - 1 || !isRetryableGetFailure(apiErr)) {
          throw apiErr;
        }

        const backoffMs =
          apiErr.retryAfterSeconds !== undefined
            ? apiErr.retryAfterSeconds * 1000
            : Math.min(4_000, 500 * 2 ** attempt);
        await this.sleep(backoffMs);
      }
    }

    throw lastError ?? new UpstreamApiError(503, 'upstream_unavailable', 'Upstream API unavailable.');
  }

  live() {
    return this.request<{ status: string }>(
      { method: 'GET', path: '/health/live', includeAuth: false },
      validateLiveResponse,
    );
  }

  health() {
    return this.request<HealthResponse>(
      { method: 'GET', path: `${this.settings.apiPrefix}/health`, includeAuth: true },
      validateHealthResponse,
    );
  }

  status() {
    return this.request<StatusResponse>(
      { method: 'GET', path: `${this.settings.apiPrefix}/status`, includeAuth: true },
      validateStatusResponse,
    );
  }

  schema() {
    return this.request<SchemaResponse>(
      { method: 'GET', path: `${this.settings.apiPrefix}/schema`, includeAuth: true },
      validateSchemaResponse,
    );
  }

  limits() {
    return this.request<LimitsResponse>(
      { method: 'GET', path: `${this.settings.apiPrefix}/limits`, includeAuth: true },
      validateLimitsResponse,
    );
  }

  modelInfo() {
    return this.request<ModelInfoResponse>(
      { method: 'GET', path: `${this.settings.apiPrefix}/model/info`, includeAuth: true },
      validateModelInfoResponse,
    );
  }

  predict(record: Record<string, unknown>) {
    return this.request<PredictionResponse>(
      {
        method: 'POST',
        path: `${this.settings.apiPrefix}/predict`,
        body: record,
        includeAuth: true,
      },
      validatePredictionResponse,
    );
  }

  predictBatch(records: Array<Record<string, unknown>>) {
    return this.request<PredictionResponse>(
      {
        method: 'POST',
        path: `${this.settings.apiPrefix}/predict/batch`,
        body: { records },
        includeAuth: true,
      },
      validatePredictionResponse,
    );
  }
}
