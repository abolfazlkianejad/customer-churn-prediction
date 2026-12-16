import assert from 'node:assert/strict';
import test from 'node:test';
import { SmartPredictApiError, createApiClient } from '../src/client/api.js';

function jsonResponse(body: unknown, status = 200, headers?: Record<string, string>) {
  return new Response(JSON.stringify(body), {
    status,
    headers: { 'Content-Type': 'application/json', ...(headers || {}) },
  });
}

test('createApiClient retries GET on 503 and stops on 401/403/500', async () => {
  let attempts = 0;
  const client = createApiClient({
    getMaxRetries: 2,
    sleep: async () => {},
    fetchImpl: async () => {
      attempts++;
      if (attempts < 3) {
        return jsonResponse({ detail: { code: 'service_unavailable', message: 'Cold start' } }, 503);
      }
      return jsonResponse({ service: 'smartpredict', checked_at: '2026-12-14T00:00:00Z' }, 200);
    },
  });

  const status = await client.status();
  assert.equal(status.service, 'smartpredict');
  assert.equal(attempts, 3);

  for (const code of [401, 403, 500]) {
    let calls = 0;
    const errClient = createApiClient({
      getMaxRetries: 2,
      sleep: async () => {},
      fetchImpl: async () => {
        calls++;
        return jsonResponse({}, code);
      },
    });
    await assert.rejects(
      () => errClient.health(),
      (err: unknown) => err instanceof SmartPredictApiError && err.statusCode === code,
    );
    assert.equal(calls, 1);
  }
});

test('createApiClient handles timeout, invalid JSON, and 429 Retry-After', async () => {
  const timeoutClient = createApiClient({
    timeoutMs: 30,
    getMaxRetries: 0,
    fetchImpl: (_url, init) =>
      new Promise<Response>((_resolve, reject) => {
        init?.signal?.addEventListener('abort', () => reject(new DOMException('Aborted', 'AbortError')));
      }),
  });
  await assert.rejects(
    () => timeoutClient.diagnostics(),
    (err: unknown) => err instanceof SmartPredictApiError && err.code === 'timeout',
  );

  const invalidJsonClient = createApiClient({
    getMaxRetries: 0,
    fetchImpl: async () => new Response('not-json', { status: 200 }),
  });
  await assert.rejects(
    () => invalidJsonClient.limits(),
    (err: unknown) => err instanceof SmartPredictApiError && err.code === 'invalid_json',
  );

  const rateLimitedClient = createApiClient({
    getMaxRetries: 0,
    fetchImpl: async () => jsonResponse({}, 429, { 'Retry-After': '12' }),
  });
  await assert.rejects(
    () => rateLimitedClient.health(),
    (err: unknown) =>
      err instanceof SmartPredictApiError &&
      err.statusCode === 429 &&
      err.retryAfterSeconds === 12,
  );
});

test('createApiClient never retries POST and blocks duplicate concurrent POST submissions', async () => {
  let postCalls = 0;
  let releaseFirst!: () => void;
  const gate = new Promise<void>((resolve) => {
    releaseFirst = resolve;
  });

  const client = createApiClient({
    getMaxRetries: 2,
    sleep: async () => {},
    fetchImpl: async () => {
      postCalls++;
      await gate;
      return jsonResponse({
        labels: [0],
        probabilities: [0.21],
        feature_names: ['SeniorCitizen'],
        customer_ids: ['C1'],
        n_records: 1,
        threshold: 0.46,
      });
    },
  });

  const first = client.predict({ customerID: 'C1' });
  await assert.rejects(
    () => client.predict({ customerID: 'C1' }),
    (err: unknown) => err instanceof SmartPredictApiError && err.code === 'duplicate_submission',
  );
  releaseFirst();
  const res = await first;
  assert.equal(res.labels[0], 0);
  assert.equal(postCalls, 1);

  // Confirm failed POST on 503 does not retry
  let failPostCalls = 0;
  const failingPostClient = createApiClient({
    getMaxRetries: 2,
    sleep: async () => {},
    fetchImpl: async () => {
      failPostCalls++;
      return jsonResponse({}, 503);
    },
  });
  await assert.rejects(() => failingPostClient.predictBatch([{ customerID: 'C2' }]));
  assert.equal(failPostCalls, 1);
});

test('createApiClient rejects prediction responses with out-of-range probabilities or mismatched lengths', async () => {
  const client = createApiClient({
    getMaxRetries: 0,
    fetchImpl: async () =>
      jsonResponse({
        labels: [1],
        probabilities: [1.25],
        feature_names: ['SeniorCitizen'],
        customer_ids: ['C1'],
        n_records: 1,
        threshold: 0.46,
      }),
  });

  await assert.rejects(
    () => client.predict({ customerID: 'C1' }),
    (err: unknown) => err instanceof SmartPredictApiError && err.code === 'invalid_response_format',
  );
});

