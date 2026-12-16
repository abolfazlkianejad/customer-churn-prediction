import assert from 'node:assert/strict';
import http from 'node:http';
import test from 'node:test';
import { getSettings } from '../src/server/config.js';
import { UpstreamApiClient, UpstreamApiError } from '../src/server/upstreamClient.js';

function baseSettings(overrides: Partial<NodeJS.ProcessEnv> = {}) {
  return getSettings({
    SMARTPREDICT_API_BASE_URL: 'http://127.0.0.1:9999',
    SMARTPREDICT_ALLOW_LOCAL_UPSTREAM: 'true',
    SMARTPREDICT_API_KEY: 'synthetic-key-abc',
    SMARTPREDICT_CONNECT_TIMEOUT_MS: '500',
    SMARTPREDICT_READ_TIMEOUT_MS: '800',
    SMARTPREDICT_GET_MAX_RETRIES: '2',
    ...overrides,
  });
}

test('UpstreamApiClient attaches X-API-Key header on authenticated endpoints and rejects when missing', async () => {
  let seenHeader: string | undefined;
  const client = new UpstreamApiClient(baseSettings(), {
    transport: async (_url, opts) => {
      seenHeader = opts.headers['X-API-Key'];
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
        latencyMs: 12,
      };
    },
  });

  const res = await client.health();
  assert.equal(res.data.model_name, 'xgboost');
  assert.equal(seenHeader, 'synthetic-key-abc');

  const unconfigured = new UpstreamApiClient(
    baseSettings({ SMARTPREDICT_API_KEY: '' }),
  );
  await assert.rejects(
    () => unconfigured.health(),
    (err: unknown) =>
      err instanceof UpstreamApiError && err.code === 'api_key_not_configured',
  );
});

test('UpstreamApiClient retries safe GET requests on 503 and 429 with backoff, never retries 401/403/500 or POST', async () => {
  let getAttempts = 0;
  const sleeps: number[] = [];
  const client = new UpstreamApiClient(baseSettings(), {
    sleep: async (ms) => {
      sleeps.push(ms);
    },
    transport: async (_url, opts) => {
      if (opts.method === 'GET') {
        getAttempts++;
        if (getAttempts === 1) {
          return { statusCode: 503, headers: {}, bodyText: '{}', latencyMs: 10 };
        }
        if (getAttempts === 2) {
          return {
            statusCode: 429,
            headers: { 'retry-after': '1' },
            bodyText: '{}',
            latencyMs: 10,
          };
        }
        return {
          statusCode: 200,
          headers: {},
          bodyText: JSON.stringify({ status: 'ok' }),
          latencyMs: 10,
        };
      }
      throw new Error('Unexpected method');
    },
  });

  const liveRes = await client.live();
  assert.equal(liveRes.data.status, 'ok');
  assert.equal(getAttempts, 3);
  assert.deepEqual(sleeps, [500, 1000]);

  // Verify 401/403/500 do NOT retry on GET
  for (const status of [401, 403, 500]) {
    let calls = 0;
    const errClient = new UpstreamApiClient(baseSettings(), {
      sleep: async () => {},
      transport: async () => {
        calls++;
        return { statusCode: status, headers: {}, bodyText: '{}', latencyMs: 5 };
      },
    });
    await assert.rejects(() => errClient.health());
    assert.equal(calls, 1, `HTTP ${status} must not be retried`);
  }

  // Verify POST NEVER retries even on 503
  let postCalls = 0;
  const postClient = new UpstreamApiClient(baseSettings(), {
    sleep: async () => {},
    transport: async () => {
      postCalls++;
      return { statusCode: 503, headers: {}, bodyText: '{}', latencyMs: 5 };
    },
  });
  await assert.rejects(() => postClient.predict({ customerID: '1' }));
  assert.equal(postCalls, 1);
});

test('UpstreamApiClient rejects invalid JSON, unexpected shapes, and out-of-range probabilities, and sanitizes error text', async () => {
  const badJsonClient = new UpstreamApiClient(baseSettings(), {
    transport: async () => ({
      statusCode: 200,
      headers: {},
      bodyText: '<html>not json</html>',
      latencyMs: 5,
    }),
  });
  await assert.rejects(
    () => badJsonClient.live(),
    (err: unknown) => err instanceof UpstreamApiError && err.code === 'invalid_json',
  );

  const badShapeClient = new UpstreamApiClient(baseSettings(), {
    transport: async () => ({
      statusCode: 200,
      headers: {},
      bodyText: JSON.stringify({ unexpected: true }),
      latencyMs: 5,
    }),
  });
  await assert.rejects(
    () => badShapeClient.health(),
    (err: unknown) => err instanceof UpstreamApiError && err.code === 'invalid_response_format',
  );

  const badProbClient = new UpstreamApiClient(baseSettings(), {
    transport: async () => ({
      statusCode: 200,
      headers: {},
      bodyText: JSON.stringify({
        labels: [1],
        probabilities: [1.45],
        feature_names: ['SeniorCitizen'],
        customer_ids: ['C1'],
        n_records: 1,
        threshold: 0.46,
      }),
      latencyMs: 5,
    }),
  });
  await assert.rejects(
    () => badProbClient.predict({ customerID: 'C1' }),
    (err: unknown) => err instanceof UpstreamApiError && err.code === 'invalid_response_format',
  );

  const leakyErrClient = new UpstreamApiClient(baseSettings(), {
    transport: async () => ({
      statusCode: 500,
      headers: {},
      bodyText: JSON.stringify({
        detail: {
          code: 'server_error',
          message:
            'Upstream failed with Bearer secret-token-value, api_key=leak123, and key synthetic-key-abc',
        },
      }),
      latencyMs: 5,
    }),
  });
  await assert.rejects(
    () => leakyErrClient.health(),
    (err: unknown) =>
      err instanceof UpstreamApiError &&
      !err.message.includes('secret-token-value') &&
      !err.message.includes('leak123') &&
      !err.message.includes('synthetic-key-abc') &&
      err.message.includes('[redacted]'),
  );
});

test('UpstreamApiClient enforces real socket read_timeout against slow HTTP server', async () => {
  const server = http.createServer((_req, res) => {
    setTimeout(() => {
      res.writeHead(200, { 'Content-Type': 'application/json' });
      res.end(JSON.stringify({ status: 'ok' }));
    }, 350);
  });

  await new Promise<void>((resolve) => server.listen(0, '127.0.0.1', resolve));
  const address = server.address();
  assert.ok(address && typeof address === 'object');

  try {
    const client = new UpstreamApiClient(
      baseSettings({
        SMARTPREDICT_API_BASE_URL: `http://127.0.0.1:${address.port}`,
        SMARTPREDICT_READ_TIMEOUT_MS: '80',
        SMARTPREDICT_GET_MAX_RETRIES: '0',
      }),
    );

    await assert.rejects(
      () => client.live(),
      (err: unknown) => err instanceof UpstreamApiError && err.code === 'read_timeout',
    );
  } finally {
    await new Promise<void>((resolve) => server.close(() => resolve()));
  }
});
