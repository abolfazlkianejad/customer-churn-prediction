import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';
import { createApp } from '../src/server/app.js';
import { getSettings } from '../src/server/config.js';
import type { ApiDiagnosticsResponse, ModelInfoResponse } from '../src/server/types.js';
import { UpstreamApiClient } from '../src/server/upstreamClient.js';

async function withServer(
  app: ReturnType<typeof createApp>,
  fn: (baseUrl: string) => Promise<void>,
) {
  const server = http.createServer(app);
  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const addr = server.address();
  assert.ok(addr && typeof addr === 'object');
  try {
    await fn(`http://127.0.0.1:${addr.port}`);
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
}

test('BFF diagnostics reports live availability and not_configured auth when SMARTPREDICT_API_KEY is missing', async () => {
  const settings = getSettings({
    SMARTPREDICT_API_BASE_URL: 'https://customer-churn-prediction-4lza.onrender.com',
    SMARTPREDICT_API_KEY: '',
  });
  const upstream = new UpstreamApiClient(settings, {
    transport: async (url) => {
      assert.equal(url.pathname, '/health/live');
      return {
        statusCode: 200,
        headers: {},
        bodyText: JSON.stringify({ status: 'ok' }),
        latencyMs: 42,
      };
    },
  });

  await withServer(createApp({ settings, upstream }), async (baseUrl) => {
    const diagRes = await fetch(`${baseUrl}/dashboard-api/diagnostics`);
    assert.equal(diagRes.status, 200);
    const diag = (await diagRes.json()) as ApiDiagnosticsResponse;
    assert.equal(diag.api_available, true);
    assert.equal(diag.connection_status, 'connected');
    assert.equal(diag.auth_configured, false);
    assert.equal(diag.auth_status, 'not_configured');
    assert.equal(diag.liveness_latency_ms, 42);
    assert.equal(diag.readiness, null);

    // Model info falls back transparently when unauthenticated
    const modelRes = await fetch(`${baseUrl}/dashboard-api/model/info`);
    assert.equal(modelRes.status, 200);
    const modelInfo = (await modelRes.json()) as ModelInfoResponse;
    assert.equal(modelInfo.data_source, 'local_bundle_fallback');
    assert.equal(modelInfo.feature_count, 45);
    assert.equal(modelInfo.decision_threshold, 0.46);

    // Predict MUST NOT fabricate results when key is missing
    const predRes = await fetch(`${baseUrl}/dashboard-api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ customerID: 'DEMO-1' }),
    });
    assert.equal(predRes.status, 503);
    const predErr = (await predRes.json()) as { detail: { code: string } };
    assert.equal(predErr.detail.code, 'api_key_not_configured');
  });
});

test('BFF diagnostics and endpoints proxy live authenticated production data when key is valid', async () => {
  const settings = getSettings({
    SMARTPREDICT_API_BASE_URL: 'https://customer-churn-prediction-4lza.onrender.com',
    SMARTPREDICT_API_KEY: 'synthetic-valid-key',
  });
  const upstream = new UpstreamApiClient(settings, {
    transport: async (url, opts) => {
      if (url.pathname === '/health/live') {
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({ status: 'ok' }),
          latencyMs: 18,
        };
      }
      assert.equal(opts.headers['X-API-Key'], 'synthetic-valid-key');
      if (url.pathname === '/api/v1/health') {
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({
            status: 'ok',
            artifacts_ready: true,
            model_loaded: true,
            preprocessor_loaded: true,
            model_name: 'xgboost',
          }),
          latencyMs: 25,
        };
      }
      if (url.pathname === '/api/v1/limits') {
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({
            max_batch_records: 1000,
            max_request_bytes: 1000000,
            batch_enabled: true,
            supported_prediction_modes: ['single', 'batch'],
          }),
          latencyMs: 15,
        };
      }
      if (url.pathname === '/api/v1/model/info') {
        const featureNames = Array.from({ length: 45 }, (_, i) =>
          i === 0 ? 'SeniorCitizen' : `feature_${i}`,
        );
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({
            selected_model: 'xgboost',
            feature_count: 45,
            feature_names: featureNames,
            decision_threshold: 0.46,
            metadata: { model: { selected: 'xgboost' } },
          }),
          latencyMs: 20,
        };
      }
      if (url.pathname === '/api/v1/predict') {
        const featureNames = Array.from({ length: 45 }, (_, i) =>
          i === 0 ? 'SeniorCitizen' : `feature_${i}`,
        );
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({
            labels: [1],
            probabilities: [0.67],
            feature_names: featureNames,
            customer_ids: ['DEMO-1'],
            n_records: 1,
            threshold: 0.46,
          }),
          latencyMs: 30,
        };
      }
      return { statusCode: 404, headers: {}, bodyText: '{}', latencyMs: 5 };
    },
  });

  await withServer(createApp({ settings, upstream }), async (baseUrl) => {
    const diagRes = await fetch(`${baseUrl}/dashboard-api/diagnostics`);
    const diag = (await diagRes.json()) as ApiDiagnosticsResponse;
    assert.equal(diag.auth_status, 'verified');
    assert.equal(diag.readiness?.model_name, 'xgboost');
    assert.equal(diag.limits?.max_batch_records, 1000);

    const modelRes = await fetch(`${baseUrl}/dashboard-api/model/info`);
    const modelInfo = (await modelRes.json()) as ModelInfoResponse;
    assert.equal(modelInfo.data_source, 'production_api');

    const predRes = await fetch(`${baseUrl}/dashboard-api/predict`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ customerID: 'DEMO-1' }),
    });
    assert.equal(predRes.status, 200);
    const pred = (await predRes.json()) as { labels: number[]; threshold: number };
    assert.deepEqual(pred.labels, [1]);
    assert.equal(pred.threshold, 0.46);
  });
});

test('BFF diagnostics distinguishes 401 unauthorized, 403 forbidden, and cold-start/timeout states', async () => {
  const settings = getSettings({
    SMARTPREDICT_API_BASE_URL: 'https://customer-churn-prediction-4lza.onrender.com',
    SMARTPREDICT_API_KEY: 'invalid-test-key',
    SMARTPREDICT_GET_MAX_RETRIES: '0',
  });

  // 401 unauthorized on /api/v1/health while /health/live succeeds slowly (cold start)
  const upstream401 = new UpstreamApiClient(settings, {
    transport: async (url) => {
      if (url.pathname === '/health/live') {
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({ status: 'ok' }),
          latencyMs: 6200,
        };
      }
      return {
        statusCode: 401,
        headers: {},
        bodyText: JSON.stringify({
          detail: { code: 'unauthorized', message: 'Missing or invalid API key.' },
        }),
        latencyMs: 120,
      };
    },
  });

  await withServer(createApp({ settings, upstream: upstream401 }), async (baseUrl) => {
    const res = await fetch(`${baseUrl}/dashboard-api/diagnostics`);
    assert.equal(res.status, 200);
    const diag = (await res.json()) as ApiDiagnosticsResponse;
    assert.equal(diag.api_available, true);
    assert.equal(diag.cold_start_suspected, true);
    assert.equal(diag.auth_status, 'unauthorized');
    assert.equal(diag.auth_status_code, 401);
  });

  // 403 forbidden on /api/v1/health
  const upstream403 = new UpstreamApiClient(settings, {
    transport: async (url) => {
      if (url.pathname === '/health/live') {
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({ status: 'ok' }),
          latencyMs: 80,
        };
      }
      return {
        statusCode: 403,
        headers: {},
        bodyText: JSON.stringify({
          detail: { code: 'forbidden', message: 'API key lacks permission.' },
        }),
        latencyMs: 60,
      };
    },
  });

  await withServer(createApp({ settings, upstream: upstream403 }), async (baseUrl) => {
    const res = await fetch(`${baseUrl}/dashboard-api/diagnostics`);
    const diag = (await res.json()) as ApiDiagnosticsResponse;
    assert.equal(diag.api_available, true);
    assert.equal(diag.auth_status, 'forbidden');
    assert.equal(diag.auth_status_code, 403);
  });
});

test('Server enforces security headers, CORS preflight blocking, rate limiting, and strict production /api/v1 auth', async () => {
  const prodSettings = getSettings({
    SMARTPREDICT_ENVIRONMENT: 'production',
    SMARTPREDICT_ALLOW_UNAUTHENTICATED: 'true',
    SMARTPREDICT_API_KEY: '',
    SMARTPREDICT_RATE_LIMIT_MAX_REQUESTS: '3',
    SMARTPREDICT_RATE_LIMIT_WINDOW_MS: '60000',
  });

  const upstream = new UpstreamApiClient(prodSettings, {
    transport: async () => ({
      statusCode: 200,
      headers: {},
      bodyText: JSON.stringify({ status: 'ok' }),
      latencyMs: 5,
    }),
  });

  await withServer(createApp({ settings: prodSettings, upstream }), async (baseUrl) => {
    // 1. /api/v1/health fails closed (503) in production when SMARTPREDICT_API_KEY is unset
    const unauthApi = await fetch(`${baseUrl}/api/v1/health`);
    assert.equal(unauthApi.status, 503);
    assert.equal(unauthApi.headers.get('x-content-type-options'), 'nosniff');
    assert.equal(unauthApi.headers.get('referrer-policy'), 'no-referrer');
    assert.equal(unauthApi.headers.get('cache-control'), 'no-store');
    assert.equal(unauthApi.headers.get('x-powered-by'), null);

    // 2. Untrusted cross-origin OPTIONS preflight and mutating POST are rejected with 403
    const corsBlocked = await fetch(`${baseUrl}/dashboard-api/diagnostics`, {
      method: 'OPTIONS',
      headers: { Origin: 'https://evil.example.net' },
    });
    assert.equal(corsBlocked.status, 403);
    assert.equal(corsBlocked.headers.get('access-control-allow-origin'), null);

    const corsPostBlocked = await fetch(`${baseUrl}/dashboard-api/predict`, {
      method: 'POST',
      headers: { Origin: 'https://evil.example.net', 'Content-Type': 'application/json' },
      body: JSON.stringify({ customerID: 'DEMO-1' }),
    });
    assert.equal(corsPostBlocked.status, 403);

    // 3. Invalid batch payload element returns 422 validation_error (counts as 2nd limited request)
    const invalidBatchRes = await fetch(`${baseUrl}/dashboard-api/predict/batch`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ records: [null] }),
    });
    assert.equal(invalidBatchRes.status, 422);

    // 4. Rate limiter allows 3rd counted request (200) and blocks 4th with 429 + Retry-After
    const r3 = await fetch(`${baseUrl}/dashboard-api/diagnostics`);
    assert.equal(r3.status, 200);
    const r4 = await fetch(`${baseUrl}/dashboard-api/diagnostics`);
    assert.equal(r4.status, 429);
    assert.ok(r4.headers.get('retry-after'));
  });
});

test('Production static hosting serves SPA without Express 5 wildcard crash and returns 404 JSON for unknown API routes', async () => {
  const { attachProductionStatic } = await import('../server.js');
  const fs = await import('node:fs');
  const os = await import('node:os');
  const path = await import('node:path');

  const tmpDist = fs.mkdtempSync(path.join(os.tmpdir(), 'smartpredict-dist-'));
  fs.writeFileSync(path.join(tmpDist, 'index.html'), '<!doctype html><html><body>OK</body></html>');

  try {
    const settings = getSettings({
      SMARTPREDICT_API_BASE_URL: 'https://customer-churn-prediction-4lza.onrender.com',
      SMARTPREDICT_API_KEY: '',
    });
    const app = createApp({ settings });
    attachProductionStatic(app, tmpDist, settings.apiPrefix);

    await withServer(app, async (baseUrl) => {
      const spaRes = await fetch(`${baseUrl}/some/client/route`);
      assert.equal(spaRes.status, 200);
      assert.ok((await spaRes.text()).includes('OK'));

      const unknownApiRes = await fetch(`${baseUrl}/dashboard-api/nonexistent`);
      assert.equal(unknownApiRes.status, 404);
      const errBody = (await unknownApiRes.json()) as { detail: { code: string } };
      assert.equal(errBody.detail.code, 'not_found');
    });
  } finally {
    fs.rmSync(tmpDist, { recursive: true, force: true });
  }
});


