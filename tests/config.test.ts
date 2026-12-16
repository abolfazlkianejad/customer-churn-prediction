import assert from 'node:assert/strict';
import test from 'node:test';
import {
  DEFAULT_PRODUCTION_API_URL,
  getSettings,
  validateUpstreamBaseUrl,
} from '../src/server/config.js';

test('validateUpstreamBaseUrl accepts valid HTTPS URL and strips trailing slash', () => {
  const res = validateUpstreamBaseUrl('https://customer-churn-prediction-4lza.onrender.com/');
  assert.equal(res.error, null);
  assert.equal(res.normalizedUrl, DEFAULT_PRODUCTION_API_URL);
});

test('validateUpstreamBaseUrl rejects embedded credentials and unsupported schemes', () => {
  const creds = validateUpstreamBaseUrl('https://user:secret@example.com');
  assert.ok(creds.error?.includes('credentials'));

  const ftp = validateUpstreamBaseUrl('ftp://example.com');
  assert.ok(ftp.error?.includes('http:// or https://'));

  const empty = validateUpstreamBaseUrl('   ');
  assert.ok(empty.error?.includes('empty'));
});

test('getSettings parses seconds-based timeouts and preserves missing API key as null', () => {
  const settings = getSettings({
    SMARTPREDICT_API_BASE_URL: 'https://customer-churn-prediction-4lza.onrender.com',
    SMARTPREDICT_CONNECT_TIMEOUT: '7.5',
    SMARTPREDICT_READ_TIMEOUT: '42',
    SMARTPREDICT_GET_MAX_RETRIES: '3',
  });
  assert.equal(settings.apiKey, null);
  assert.equal(settings.connectTimeoutMs, 7500);
  assert.equal(settings.readTimeoutMs, 42000);
  assert.equal(settings.getMaxRetries, 3);
  assert.equal(settings.apiKeyHeader, 'X-API-Key');
});

test('getSettings trims non-empty SMARTPREDICT_API_KEY without exposing it in error strings', () => {
  const settings = getSettings({
    SMARTPREDICT_API_KEY: '  synthetic-test-key-123  ',
    SMARTPREDICT_API_KEY_HEADER: 'X-Custom-Key',
  });
  assert.equal(settings.apiKey, 'synthetic-test-key-123');
  assert.equal(settings.apiKeyHeader, 'X-Custom-Key');
});

test('validateUpstreamBaseUrl blocks SSRF targets (loopback, private IPs, metadata) and non-HTTPS by default', () => {
  for (const blocked of [
    'http://169.254.169.254/latest/meta-data/',
    'https://127.0.0.1:8000',
    'https://localhost:8000',
    'https://10.0.0.5',
    'https://192.168.1.10',
    'https://172.16.0.1',
    'https://[::ffff:127.0.0.1]:8000',
    'https://[::ffff:169.254.169.254]',
    'https://[::ffff:10.0.0.1]',
    'http://customer-churn-prediction-4lza.onrender.com',
    'https://example.com?token=abc',
  ]) {
    const res = validateUpstreamBaseUrl(blocked);
    assert.ok(res.error, `Expected ${blocked} to be rejected`);
  }

  const localAllowed = validateUpstreamBaseUrl('http://127.0.0.1:8000', {
    allowLocalUpstream: true,
  });
  assert.equal(localAllowed.error, null);
  assert.equal(localAllowed.normalizedUrl, 'http://127.0.0.1:8000');
});

test('getSettings ignores SMARTPREDICT_ALLOW_UNAUTHENTICATED and SMARTPREDICT_ALLOW_LOCAL_UPSTREAM in production', () => {
  const prodSettings = getSettings({
    SMARTPREDICT_ENVIRONMENT: 'production',
    SMARTPREDICT_ALLOW_UNAUTHENTICATED: 'true',
    SMARTPREDICT_ALLOW_LOCAL_UPSTREAM: 'true',
    SMARTPREDICT_API_BASE_URL: 'http://127.0.0.1:8000',
    SMARTPREDICT_ALLOWED_ORIGINS: 'https://app.example.com, *, https://admin.example.com',
  });
  assert.equal(prodSettings.allowUnauthenticated, false);
  assert.ok(prodSettings.upstreamConfigError !== null);
  assert.deepEqual(prodSettings.allowedOrigins, [
    'https://app.example.com',
    'https://admin.example.com',
  ]);
});

