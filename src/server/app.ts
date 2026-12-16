import crypto from 'node:crypto';
import express, { type NextFunction, type Request, type Response } from 'express';
import {
  type LoadedArtifacts,
  buildSchemaResponse,
  loadArtifacts,
  projectPublicMetadata,
} from './artifacts.js';
import { type ServerSettings, getSettings } from './config.js';
import { ValidationException, validateInferenceRecords } from './inference.js';
import { createRateLimiter } from './rateLimit.js';
import type { ApiDiagnosticsResponse, AuthVerificationStatus } from './types.js';
import { UpstreamApiClient, UpstreamApiError } from './upstreamClient.js';

function timingSafeCompare(provided: string, expected: string): boolean {
  const a = Buffer.from(provided, 'utf8');
  const b = Buffer.from(expected, 'utf8');
  if (a.length !== b.length) return false;
  return crypto.timingSafeEqual(a, b);
}

function sendError(
  res: Response,
  statusCode: number,
  code: string,
  message: string,
  extra?: { retryAfterSeconds?: number; errors?: Array<Record<string, unknown>> },
): void {
  res.status(statusCode).json({
    detail: {
      code,
      message,
      ...(extra?.retryAfterSeconds !== undefined
        ? { retry_after_seconds: extra.retryAfterSeconds }
        : {}),
      ...(extra?.errors ? { errors: extra.errors } : {}),
    },
  });
}

function securityHeadersMiddleware(_req: Request, res: Response, next: NextFunction): void {
  res.setHeader('X-Content-Type-Options', 'nosniff');
  res.setHeader('Referrer-Policy', 'no-referrer');
  res.setHeader('Cross-Origin-Opener-Policy', 'same-origin');
  res.setHeader('Permissions-Policy', 'camera=(), microphone=(), geolocation=()');
  next();
}

function noStoreMiddleware(_req: Request, res: Response, next: NextFunction): void {
  res.setHeader('Cache-Control', 'no-store');
  next();
}

function isOriginAllowed(origin: string, req: Request, allowedOrigins: string[]): boolean {
  if (allowedOrigins.includes(origin)) return true;
  const host = req.header('x-forwarded-host') || req.header('host');
  if (!host) return false;
  try {
    const parsed = new URL(origin);
    return parsed.host.toLowerCase() === host.split(',')[0].trim().toLowerCase();
  } catch {
    return false;
  }
}

const MUTATING_METHODS = new Set(['POST', 'PUT', 'PATCH', 'DELETE']);

function corsMiddleware(settings: ServerSettings) {
  return (req: Request, res: Response, next: NextFunction): void => {
    const origin = req.header('origin');
    res.setHeader('Vary', 'Origin');

    if (origin) {
      if (!isOriginAllowed(origin, req, settings.allowedOrigins)) {
        if (req.method === 'OPTIONS' || MUTATING_METHODS.has(req.method)) {
          sendError(res, 403, 'cors_forbidden', 'Cross-origin request blocked by CORS policy.');
          return;
        }
        next();
        return;
      }
      res.setHeader('Access-Control-Allow-Origin', origin);
      res.setHeader('Access-Control-Allow-Methods', 'GET, POST, OPTIONS');
      res.setHeader(
        'Access-Control-Allow-Headers',
        `Content-Type, Accept, ${settings.apiKeyHeader}`,
      );
      if (req.method === 'OPTIONS') {
        res.status(204).end();
        return;
      }
    } else if (req.method === 'OPTIONS') {
      res.status(204).end();
      return;
    }

    next();
  };
}

function mapConnectionStatus(
  err: UpstreamApiError,
): ApiDiagnosticsResponse['connection_status'] {
  if (err.code === 'connect_timeout' || err.code === 'read_timeout') return 'timeout';
  if (err.code === 'connection_error') return 'connection_error';
  if (err.code === 'invalid_json' || err.code === 'invalid_response_format') {
    return 'invalid_response';
  }
  if (err.statusCode === 429) return 'rate_limited';
  if (err.statusCode !== null && err.statusCode >= 500) return 'server_error';
  return 'connected';
}

function buildLocalApiRouter(
  settings: ServerSettings,
  artifacts: LoadedArtifacts,
  upstream: UpstreamApiClient,
  predictLimiter: ReturnType<typeof createRateLimiter>,
): express.Router {
  const router = express.Router();

  const forwardUpstreamError = (res: Response, err: unknown) => {
    if (err instanceof UpstreamApiError) {
      sendError(res, err.statusCode ?? 503, err.code, err.message, {
        retryAfterSeconds: err.retryAfterSeconds,
      });
      return;
    }
    sendError(res, 500, 'internal_error', 'Internal application error.');
  };

  router.get('/health', (_req, res) => {
    res.json({
      status: 'ok',
      artifacts_ready: true,
      model_loaded: true,
      preprocessor_loaded: true,
      model_name: artifacts.selectedModel,
    });
  });

  router.get('/status', (_req, res) => {
    res.json({
      service: 'smartpredict',
      checked_at: new Date().toISOString(),
    });
  });

  router.get('/schema', (_req, res) => {
    res.json(buildSchemaResponse(artifacts.spec));
  });

  router.get('/limits', (_req, res) => {
    const batchEnabled = settings.maxBatchRecords > 0;
    res.json({
      max_batch_records: settings.maxBatchRecords,
      max_request_bytes: settings.maxRequestBytes,
      batch_enabled: batchEnabled,
      supported_prediction_modes: batchEnabled ? ['single', 'batch'] : ['single'],
    });
  });

  router.get('/model/info', (_req, res) => {
    res.json({
      selected_model: artifacts.selectedModel,
      feature_count: artifacts.featureNames.length,
      feature_names: [...artifacts.featureNames],
      decision_threshold: artifacts.threshold,
      metadata: projectPublicMetadata(artifacts.metadata),
    });
  });

  router.post('/predict', predictLimiter, async (req, res) => {
    const body = req.body;
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [{ loc: ['body'], msg: 'Input should be a valid dictionary', type: 'dict_type' }],
      });
      return;
    }
    try {
      validateInferenceRecords([body as Record<string, unknown>], artifacts.spec);
      const upstreamRes = await upstream.predict(body as Record<string, unknown>);
      res.json(upstreamRes.data);
    } catch (err) {
      if (err instanceof ValidationException) {
        sendError(res, 400, err.code, err.message);
        return;
      }
      forwardUpstreamError(res, err);
    }
  });

  router.post('/predict/batch', predictLimiter, async (req, res) => {
    const body = req.body as Record<string, unknown> | undefined;
    if (!body || typeof body !== 'object' || Array.isArray(body) || !Array.isArray(body.records)) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [
          {
            loc: ['body', 'records'],
            msg: 'Field required and must be a non-empty list',
            type: 'list_type',
          },
        ],
      });
      return;
    }
    if (body.records.length === 0) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [
          {
            loc: ['body', 'records'],
            msg: 'List should have at least 1 item after validation',
            type: 'too_short',
          },
        ],
      });
      return;
    }
    if (
      !body.records.every(
        (item) => item !== null && typeof item === 'object' && !Array.isArray(item),
      )
    ) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [
          {
            loc: ['body', 'records'],
            msg: 'Each record must be a valid JSON object',
            type: 'dict_type',
          },
        ],
      });
      return;
    }
    if (body.records.length > settings.maxBatchRecords) {
      sendError(
        res,
        400,
        'validation_failed',
        `Batch contains ${body.records.length} records; the configured maximum is ${settings.maxBatchRecords}.`,
      );
      return;
    }
    try {
      validateInferenceRecords(body.records as Array<Record<string, unknown>>, artifacts.spec);
      const upstreamRes = await upstream.predictBatch(
        body.records as Array<Record<string, unknown>>,
      );
      res.json(upstreamRes.data);
    } catch (err) {
      if (err instanceof ValidationException) {
        sendError(res, 400, err.code, err.message);
        return;
      }
      forwardUpstreamError(res, err);
    }
  });

  return router;
}

function buildDashboardProxyRouter(
  settings: ServerSettings,
  artifacts: LoadedArtifacts,
  upstream: UpstreamApiClient,
  predictLimiter: ReturnType<typeof createRateLimiter>,
): express.Router {
  const router = express.Router();
  let lastSuccessfulCheck: string | null = null;

  const forwardUpstreamError = (res: Response, err: unknown) => {
    if (err instanceof UpstreamApiError) {
      sendError(res, err.statusCode ?? 503, err.code, err.message, {
        retryAfterSeconds: err.retryAfterSeconds,
      });
      return;
    }
    sendError(res, 500, 'internal_error', 'Unexpected dashboard proxy error.');
  };

  router.get('/diagnostics', async (_req, res) => {
    const checkedAt = new Date().toISOString();
    let apiAvailable = false;
    let connectionStatus: ApiDiagnosticsResponse['connection_status'] = 'connection_error';
    let livenessStatusCode: number | null = null;
    let livenessLatencyMs: number | null = null;
    let livenessError: { code: string; message: string } | null = null;

    try {
      const liveRes = await upstream.live();
      apiAvailable = liveRes.data.status === 'ok';
      connectionStatus = 'connected';
      livenessStatusCode = liveRes.statusCode;
      livenessLatencyMs = liveRes.latencyMs;
      if (apiAvailable) {
        lastSuccessfulCheck = checkedAt;
      }
    } catch (err) {
      const apiErr =
        err instanceof UpstreamApiError
          ? err
          : new UpstreamApiError(503, 'connection_error', 'Could not reach production API.');
      apiAvailable = false;
      connectionStatus = mapConnectionStatus(apiErr);
      livenessStatusCode = apiErr.statusCode;
      livenessLatencyMs = apiErr.latencyMs || null;
      livenessError = { code: apiErr.code, message: apiErr.message };
    }

    const authConfigured = Boolean(settings.apiKey);
    let authStatus: AuthVerificationStatus = 'not_configured';
    let authStatusCode: number | null = null;
    let authLatencyMs: number | null = null;
    let authError: { code: string; message: string } | null = null;
    let readiness = null;
    let limits = null;

    if (authConfigured) {
      try {
        const healthRes = await upstream.health();
        authStatus = 'verified';
        authStatusCode = healthRes.statusCode;
        authLatencyMs = healthRes.latencyMs;
        readiness = healthRes.data;
        lastSuccessfulCheck = checkedAt;

        try {
          const limitsRes = await upstream.limits();
          limits = { ...limitsRes.data, data_source: 'production_api' as const };
        } catch {
          limits = null;
        }
      } catch (err) {
        const apiErr =
          err instanceof UpstreamApiError
            ? err
            : new UpstreamApiError(503, 'connection_error', 'Authenticated health check failed.');
        authStatusCode = apiErr.statusCode;
        authLatencyMs = apiErr.latencyMs || null;
        authError = { code: apiErr.code, message: apiErr.message };
        if (apiErr.statusCode === 401) authStatus = 'unauthorized';
        else if (apiErr.statusCode === 403) authStatus = 'forbidden';
        else authStatus = 'unverified_upstream_error';
      }
    }

    const payload: ApiDiagnosticsResponse = {
      upstream_base_url: settings.upstreamBaseUrl,
      api_prefix: settings.apiPrefix,
      checked_at: checkedAt,
      api_available: apiAvailable,
      connection_status: connectionStatus,
      liveness_status_code: livenessStatusCode,
      liveness_latency_ms: livenessLatencyMs,
      liveness_error: livenessError,
      auth_configured: authConfigured,
      auth_status: authStatus,
      auth_status_code: authStatusCode,
      auth_latency_ms: authLatencyMs,
      auth_error: authError,
      readiness,
      limits,
      last_successful_check: lastSuccessfulCheck,
      cold_start_suspected:
        (livenessLatencyMs !== null && livenessLatencyMs >= 5_000) ||
        (authLatencyMs !== null && authLatencyMs >= 5_000),
    };
    res.json(payload);
  });

  router.get('/health', async (_req, res) => {
    try {
      const upstreamRes = await upstream.health();
      res.json(upstreamRes.data);
    } catch (err) {
      forwardUpstreamError(res, err);
    }
  });

  router.get('/status', async (_req, res) => {
    try {
      const upstreamRes = await upstream.status();
      res.json(upstreamRes.data);
    } catch (err) {
      forwardUpstreamError(res, err);
    }
  });

  router.get('/schema', async (_req, res) => {
    try {
      const upstreamRes = await upstream.schema();
      res.json({ ...upstreamRes.data, data_source: 'production_api' });
    } catch {
      res.json({
        ...buildSchemaResponse(artifacts.spec),
        data_source: 'local_bundle_fallback',
      });
    }
  });

  router.get('/limits', async (_req, res) => {
    try {
      const upstreamRes = await upstream.limits();
      res.json({ ...upstreamRes.data, data_source: 'production_api' });
    } catch {
      const batchEnabled = settings.maxBatchRecords > 0;
      res.json({
        max_batch_records: settings.maxBatchRecords,
        max_request_bytes: settings.maxRequestBytes,
        batch_enabled: batchEnabled,
        supported_prediction_modes: batchEnabled ? ['single', 'batch'] : ['single'],
        data_source: 'local_bundle_fallback',
      });
    }
  });

  router.get('/model/info', async (_req, res) => {
    try {
      const upstreamRes = await upstream.modelInfo();
      res.json({ ...upstreamRes.data, data_source: 'production_api' });
    } catch (err) {
      const reason =
        err instanceof UpstreamApiError
          ? err.message
          : 'Production API is unavailable; showing bundled artifact metadata.';
      res.json({
        selected_model: artifacts.selectedModel,
        feature_count: artifacts.featureNames.length,
        feature_names: [...artifacts.featureNames],
        decision_threshold: artifacts.threshold,
        metadata: projectPublicMetadata(artifacts.metadata),
        data_source: 'local_bundle_fallback',
        fallback_reason: reason,
      });
    }
  });

  router.post('/predict', predictLimiter, async (req, res) => {
    const body = req.body;
    if (!body || typeof body !== 'object' || Array.isArray(body)) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [{ loc: ['body'], msg: 'Input should be a valid dictionary', type: 'dict_type' }],
      });
      return;
    }
    try {
      const upstreamRes = await upstream.predict(body as Record<string, unknown>);
      res.json(upstreamRes.data);
    } catch (err) {
      forwardUpstreamError(res, err);
    }
  });

  router.post('/predict/batch', predictLimiter, async (req, res) => {
    const body = req.body as Record<string, unknown> | undefined;
    if (!body || typeof body !== 'object' || Array.isArray(body) || !Array.isArray(body.records)) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [
          {
            loc: ['body', 'records'],
            msg: 'Field required and must be a non-empty list',
            type: 'list_type',
          },
        ],
      });
      return;
    }
    if (body.records.length === 0) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [
          {
            loc: ['body', 'records'],
            msg: 'List should have at least 1 item after validation',
            type: 'too_short',
          },
        ],
      });
      return;
    }
    if (
      !body.records.every(
        (item) => item !== null && typeof item === 'object' && !Array.isArray(item),
      )
    ) {
      sendError(res, 422, 'validation_error', 'Request validation failed.', {
        errors: [
          {
            loc: ['body', 'records'],
            msg: 'Each record must be a valid JSON object',
            type: 'dict_type',
          },
        ],
      });
      return;
    }
    if (body.records.length > settings.maxBatchRecords) {
      sendError(
        res,
        400,
        'validation_failed',
        `Batch contains ${body.records.length} records; the configured maximum is ${settings.maxBatchRecords}.`,
      );
      return;
    }
    try {
      const upstreamRes = await upstream.predictBatch(
        body.records as Array<Record<string, unknown>>,
      );
      res.json(upstreamRes.data);
    } catch (err) {
      forwardUpstreamError(res, err);
    }
  });

  return router;
}

function requestGuards(settings: ServerSettings, requireAuth: boolean) {
  return (req: Request, res: Response, next: NextFunction): void => {
    if (requireAuth && !settings.allowUnauthenticated) {
      if (!settings.apiKey) {
        sendError(
          res,
          503,
          'api_key_not_configured',
          'Server authentication is enabled, but SMARTPREDICT_API_KEY is not configured.',
        );
        return;
      }
      const provided = req.header(settings.apiKeyHeader) || '';
      if (!timingSafeCompare(provided, settings.apiKey)) {
        sendError(res, 401, 'unauthorized', 'Missing or invalid API key.');
        return;
      }
    }

    const contentLengthHeader = req.header('content-length');
    if (contentLengthHeader !== undefined) {
      const declared = Number(contentLengthHeader);
      if (!Number.isInteger(declared) || declared < 0) {
        sendError(res, 400, 'invalid_request', 'Invalid Content-Length.');
        return;
      }
      if (declared > settings.maxRequestBytes) {
        sendError(res, 413, 'request_too_large', 'Request body exceeds the configured limit.');
        return;
      }
    }

    next();
  };
}

export function createApp(deps?: {
  settings?: ServerSettings;
  artifacts?: LoadedArtifacts;
  upstream?: UpstreamApiClient;
}): express.Express {
  const settings = deps?.settings ?? getSettings();
  const artifacts = deps?.artifacts ?? loadArtifacts(settings);
  const upstream = deps?.upstream ?? new UpstreamApiClient(settings);

  const app = express();
  app.disable('x-powered-by');
  app.set('trust proxy', 1);
  app.use(securityHeadersMiddleware);

  app.get('/health/live', (_req, res) => {
    res.setHeader('Cache-Control', 'no-store');
    res.json({ status: 'ok' });
  });

  const jsonBodyMiddleware = express.json({
    limit: settings.maxRequestBytes,
    strict: true,
  });

  const bodyErrorHandler = (
    err: unknown,
    _req: Request,
    res: Response,
    next: NextFunction,
  ): void => {
    if (err && typeof err === 'object') {
      const typed = err as { type?: string; status?: number };
      if (typed.type === 'entity.too.large' || typed.status === 413) {
        sendError(res, 413, 'request_too_large', 'Request body exceeds the configured limit.');
        return;
      }
      if (typed.type === 'entity.parse.failed' || typed.status === 400) {
        sendError(res, 400, 'bad_request', 'Invalid JSON request body.');
        return;
      }
    }
    next(err);
  };

  const generalLimiter = createRateLimiter({
    windowMs: settings.rateLimitWindowMs,
    maxRequests: settings.rateLimitMaxRequests,
    bucketPrefix: 'general',
  });
  const predictLimiter = createRateLimiter({
    windowMs: settings.rateLimitWindowMs,
    maxRequests: settings.rateLimitPredictMaxRequests,
    bucketPrefix: 'predict',
  });
  const corsGuard = corsMiddleware(settings);

  const unexpectedErrorHandler = (
    _err: unknown,
    _req: Request,
    res: Response,
    _next: NextFunction,
  ): void => {
    if (!res.headersSent) {
      sendError(res, 500, 'internal_error', 'Internal application error.');
    }
  };

  const localApiRouter = buildLocalApiRouter(settings, artifacts, upstream, predictLimiter);
  const apiMountPath = settings.apiPrefix || '/';
  app.use(
    apiMountPath,
    noStoreMiddleware,
    corsGuard,
    generalLimiter,
    requestGuards(settings, true),
    jsonBodyMiddleware,
    bodyErrorHandler,
    localApiRouter,
    unexpectedErrorHandler,
  );

  const dashboardProxyRouter = buildDashboardProxyRouter(
    settings,
    artifacts,
    upstream,
    predictLimiter,
  );
  app.use(
    '/dashboard-api',
    noStoreMiddleware,
    corsGuard,
    generalLimiter,
    requestGuards(settings, false),
    jsonBodyMiddleware,
    bodyErrorHandler,
    dashboardProxyRouter,
    unexpectedErrorHandler,
  );

  return app;
}
