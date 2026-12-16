import type {
  ApiDiagnosticsResponse,
  ErrorResponse,
  HealthResponse,
  LimitsResponse,
  ModelInfoResponse,
  PredictionResponse,
  SchemaResponse,
  StatusResponse,
} from '../server/types';

export type {
  ApiDiagnosticsResponse,
  AuthVerificationStatus,
  HealthResponse,
  LimitsResponse,
  ModelInfoResponse,
  PredictionResponse,
  SchemaField,
  SchemaResponse,
  StatusResponse,
} from '../server/types';

export class SmartPredictApiError extends Error {
  readonly statusCode: number | null;
  readonly code: string;
  readonly retryAfterSeconds?: number;

  constructor(
    statusCode: number | null,
    code: string,
    message: string,
    retryAfterSeconds?: number,
  ) {
    super(message);
    this.statusCode = statusCode;
    this.code = code;
    this.retryAfterSeconds = retryAfterSeconds;
  }
}

export interface ApiClientConfig {
  timeoutMs?: number;
  getMaxRetries?: number;
  fetchImpl?: typeof fetch;
  sleep?: (ms: number) => Promise<void>;
}

const DEFAULT_TIMEOUT_MS = 55_000;
const DEFAULT_GET_RETRIES = 2;

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

function isRetryableStatus(status: number): boolean {
  return status === 429 || status === 502 || status === 503 || status === 504;
}

function isRetryableError(err: SmartPredictApiError): boolean {
  if (err.code === 'timeout' || err.code === 'connection_error') return true;
  if (err.code === 'api_key_not_configured') return false;
  return err.statusCode !== null && isRetryableStatus(err.statusCode);
}

function defaultErrorMessage(status: number, fallback: string): string {
  if (status === 401) {
    return 'Authentication failed (HTTP 401): missing or invalid API key.';
  }
  if (status === 403) {
    return 'Access denied (HTTP 403): API key is not authorized.';
  }
  if (status === 429) {
    return 'Rate limit exceeded (HTTP 429). Please wait before retrying.';
  }
  if (status === 500) {
    return 'The ML API encountered an internal server error (HTTP 500).';
  }
  if (status === 502 || status === 503 || status === 504) {
    return `Service temporarily unavailable (HTTP ${status}). The Render API may be cold-starting.`;
  }
  return fallback;
}

export function validatePredictionPayload(p: unknown): p is PredictionResponse {
  if (!isPlainObject(p)) return false;
  if (typeof p.n_records !== 'number' || !Number.isInteger(p.n_records) || p.n_records < 1) {
    return false;
  }
  if (typeof p.threshold !== 'number' || !Number.isFinite(p.threshold) || p.threshold <= 0 || p.threshold >= 1) {
    return false;
  }
  if (
    !Array.isArray(p.labels) ||
    p.labels.length !== p.n_records ||
    !p.labels.every((v) => v === 0 || v === 1)
  ) {
    return false;
  }
  if (
    p.probabilities !== null &&
    p.probabilities !== undefined &&
    (!Array.isArray(p.probabilities) ||
      p.probabilities.length !== p.n_records ||
      !p.probabilities.every((v) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1))
  ) {
    return false;
  }
  if (
    !Array.isArray(p.customer_ids) ||
    p.customer_ids.length !== p.n_records ||
    !p.customer_ids.every((id) => typeof id === 'string')
  ) {
    return false;
  }
  return Array.isArray(p.feature_names);
}

export function createApiClient(config?: ApiClientConfig) {
  const timeoutMs = config?.timeoutMs ?? DEFAULT_TIMEOUT_MS;
  const getMaxRetries = config?.getMaxRetries ?? DEFAULT_GET_RETRIES;
  const fetchFn = config?.fetchImpl ?? ((...args: Parameters<typeof fetch>) => fetch(...args));
  const sleepFn =
    config?.sleep ?? ((ms: number) => new Promise<void>((resolve) => setTimeout(resolve, ms)));

  const inFlightPosts = new Set<string>();

  async function executeRequest<T>(
    url: string,
    opts: {
      method: 'GET' | 'POST';
      body?: string;
      signal?: AbortSignal;
      validator?: (payload: unknown) => payload is T;
    },
  ): Promise<T> {
    const maxAttempts = opts.method === 'GET' ? 1 + getMaxRetries : 1;
    let lastError: SmartPredictApiError | null = null;

    for (let attempt = 0; attempt < maxAttempts; attempt++) {
      const controller = new AbortController();
      let timedOut = false;
      const timer = setTimeout(() => {
        timedOut = true;
        controller.abort();
      }, timeoutMs);

      const onExternalAbort = () => controller.abort();
      opts.signal?.addEventListener('abort', onExternalAbort, { once: true });

      try {
        let response: Response;
        try {
          response = await fetchFn(url, {
            method: opts.method,
            body: opts.body,
            signal: controller.signal,
            headers: {
              Accept: 'application/json',
              'Content-Type': 'application/json',
            },
          });
        } catch {
          if (opts.signal?.aborted) {
            throw new SmartPredictApiError(null, 'aborted', 'Request was cancelled.');
          }
          if (timedOut) {
            throw new SmartPredictApiError(
              504,
              'timeout',
              'Request timed out waiting for the API. Render free-tier services may take over 30 seconds to wake from cold start.',
            );
          }
          throw new SmartPredictApiError(
            null,
            'connection_error',
            'Could not reach the SmartPredict API service.',
          );
        }

        const rawText = await response.text();
        let payload: unknown = null;
        if (rawText.trim().length > 0) {
          try {
            payload = JSON.parse(rawText);
          } catch {
            if (!response.ok) {
              throw new SmartPredictApiError(
                response.status,
                `http_${response.status}`,
                defaultErrorMessage(
                  response.status,
                  `API request failed with HTTP ${response.status}.`,
                ),
              );
            }
            throw new SmartPredictApiError(
              502,
              'invalid_json',
              'The API returned an invalid JSON response.',
            );
          }
        } else if (response.ok) {
          throw new SmartPredictApiError(
            502,
            'invalid_json',
            'The API returned an empty response where JSON was expected.',
          );
        }

        if (!response.ok) {
          const errPayload = payload as ErrorResponse | null;
          const retryHeader = response.headers?.get?.('retry-after');
          const parsedRetry = retryHeader ? Number(retryHeader) : undefined;
          const retryAfterSeconds =
            errPayload?.detail?.retry_after_seconds ??
            (parsedRetry !== undefined && Number.isFinite(parsedRetry) ? parsedRetry : undefined);
          const code = errPayload?.detail?.code || `http_${response.status}`;
          const message =
            errPayload?.detail?.message ||
            defaultErrorMessage(response.status, `API request failed with HTTP ${response.status}.`);
          throw new SmartPredictApiError(response.status, code, message, retryAfterSeconds);
        }

        if (opts.validator && !opts.validator(payload)) {
          throw new SmartPredictApiError(
            502,
            'invalid_response_format',
            'The API returned an unexpected response format.',
          );
        }

        return payload as T;
      } catch (err) {
        const apiErr =
          err instanceof SmartPredictApiError
            ? err
            : new SmartPredictApiError(500, 'internal_error', 'Unexpected API client error.');
        lastError = apiErr;

        if (opts.method !== 'GET' || attempt >= maxAttempts - 1 || !isRetryableError(apiErr)) {
          throw apiErr;
        }

        const backoffMs =
          apiErr.retryAfterSeconds !== undefined
            ? Math.min(30_000, apiErr.retryAfterSeconds * 1000)
            : Math.min(4_000, 400 * 2 ** attempt);
        await sleepFn(backoffMs);
      } finally {
        clearTimeout(timer);
        opts.signal?.removeEventListener('abort', onExternalAbort);
      }
    }

    throw (
      lastError ??
      new SmartPredictApiError(503, 'unavailable', 'Could not reach the SmartPredict API service.')
    );
  }

  async function postOnce<T>(
    lockKey: string,
    url: string,
    body: unknown,
    validator?: (payload: unknown) => payload is T,
  ): Promise<T> {
    if (inFlightPosts.has(lockKey)) {
      throw new SmartPredictApiError(
        409,
        'duplicate_submission',
        'A submission is already in progress. Duplicate requests are prevented.',
      );
    }
    inFlightPosts.add(lockKey);
    try {
      return await executeRequest<T>(url, {
        method: 'POST',
        body: JSON.stringify(body),
        validator,
      });
    } finally {
      inFlightPosts.delete(lockKey);
    }
  }

  return {
    diagnostics: (signal?: AbortSignal) =>
      executeRequest<ApiDiagnosticsResponse>('/dashboard-api/diagnostics', {
        method: 'GET',
        signal,
        validator: (p): p is ApiDiagnosticsResponse =>
          isPlainObject(p) &&
          typeof p.api_available === 'boolean' &&
          typeof p.connection_status === 'string' &&
          typeof p.auth_status === 'string',
      }),
    health: (signal?: AbortSignal) =>
      executeRequest<HealthResponse>('/dashboard-api/health', {
        method: 'GET',
        signal,
        validator: (p): p is HealthResponse =>
          isPlainObject(p) && typeof p.status === 'string' && typeof p.artifacts_ready === 'boolean',
      }),
    status: (signal?: AbortSignal) =>
      executeRequest<StatusResponse>('/dashboard-api/status', {
        method: 'GET',
        signal,
        validator: (p): p is StatusResponse =>
          isPlainObject(p) && typeof p.service === 'string' && typeof p.checked_at === 'string',
      }),
    schema: (signal?: AbortSignal) =>
      executeRequest<SchemaResponse>('/dashboard-api/schema', {
        method: 'GET',
        signal,
        validator: (p): p is SchemaResponse =>
          isPlainObject(p) && Array.isArray(p.fields) && Array.isArray(p.required_fields),
      }),
    limits: (signal?: AbortSignal) =>
      executeRequest<LimitsResponse>('/dashboard-api/limits', {
        method: 'GET',
        signal,
        validator: (p): p is LimitsResponse =>
          isPlainObject(p) && typeof p.max_batch_records === 'number',
      }),
    modelInfo: (signal?: AbortSignal) =>
      executeRequest<ModelInfoResponse>('/dashboard-api/model/info', {
        method: 'GET',
        signal,
        validator: (p): p is ModelInfoResponse =>
          isPlainObject(p) &&
          typeof p.selected_model === 'string' &&
          typeof p.feature_count === 'number' &&
          typeof p.decision_threshold === 'number',
      }),
    predict: (record: Record<string, unknown>) =>
      postOnce<PredictionResponse>(
        'predict_single',
        '/dashboard-api/predict',
        record,
        validatePredictionPayload,
      ),
    predictBatch: (records: Array<Record<string, unknown>>) =>
      postOnce<PredictionResponse>(
        'predict_batch',
        '/dashboard-api/predict/batch',
        { records },
        validatePredictionPayload,
      ),
  };
}

export const apiClient = createApiClient();
