import net from 'node:net';

export const DEFAULT_PRODUCTION_API_URL = 'https://customer-churn-prediction-4lza.onrender.com';

export interface ServerSettings {
  environment: string;
  apiHost: string;
  apiPort: number;
  apiPrefix: string;
  upstreamBaseUrl: string;
  upstreamConfigError: string | null;
  apiKey: string | null;
  apiKeyHeader: string;
  allowUnauthenticated: boolean;
  allowedOrigins: string[];
  rateLimitWindowMs: number;
  rateLimitMaxRequests: number;
  rateLimitPredictMaxRequests: number;
  connectTimeoutMs: number;
  readTimeoutMs: number;
  getMaxRetries: number;
  maxRequestBytes: number;
  maxBatchRecords: number;
  configsDir: string;
  modelsDir: string;
  reportsDir: string;
}

function parsePositiveInt(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed > 0 ? parsed : fallback;
}

function parseNonNegativeInt(raw: string | undefined, fallback: number): number {
  if (!raw) return fallback;
  const parsed = Number.parseInt(raw, 10);
  return Number.isFinite(parsed) && parsed >= 0 ? parsed : fallback;
}

function parseTimeoutMs(
  msRaw: string | undefined,
  secondsRaw: string | undefined,
  fallbackMs: number,
): number {
  if (msRaw) {
    return parsePositiveInt(msRaw, fallbackMs);
  }
  if (secondsRaw) {
    const secs = Number(secondsRaw);
    if (Number.isFinite(secs) && secs > 0) {
      return Math.round(secs * 1000);
    }
  }
  return fallbackMs;
}

function isBlockedIpv4Octets(octets: number[]): boolean {
  if (octets.length !== 4 || octets.some((o) => !Number.isInteger(o) || o < 0 || o > 255)) {
    return true;
  }
  const [a, b] = octets;
  if (a === 0 || a === 10 || a === 127) return true;
  if (a === 169 && b === 254) return true; // Cloud metadata / link-local
  if (a === 172 && b >= 16 && b <= 31) return true;
  if (a === 192 && b === 168) return true;
  if (a === 100 && b >= 64 && b <= 127) return true; // CGNAT
  if (a >= 224) return true; // Multicast / reserved
  return false;
}

function parseMappedIpv4FromIpv6(lower: string): number[] | null {
  const dottedMatch = lower.match(/^(?:::ffff:|0:0:0:0:0:ffff:)(\d+\.\d+\.\d+\.\d+)$/);
  if (dottedMatch && net.isIPv4(dottedMatch[1])) {
    return dottedMatch[1].split('.').map(Number);
  }
  const hexMatch = lower.match(/^(?:::ffff:|0:0:0:0:0:ffff:)([0-9a-f]{1,4}):([0-9a-f]{1,4})$/);
  if (hexMatch) {
    const hi = Number.parseInt(hexMatch[1], 16);
    const lo = Number.parseInt(hexMatch[2], 16);
    return [(hi >> 8) & 0xff, hi & 0xff, (lo >> 8) & 0xff, lo & 0xff];
  }
  return null;
}

function isPrivateOrBlockedHostname(hostname: string): boolean {
  const lower = hostname.toLowerCase().replace(/^\[|\]$/g, '');
  if (
    lower === 'localhost' ||
    lower === '0.0.0.0' ||
    lower === '::1' ||
    lower === '::' ||
    lower.endsWith('.local') ||
    lower.endsWith('.internal') ||
    lower.endsWith('.localhost')
  ) {
    return true;
  }

  const ipVersion = net.isIP(lower);
  if (ipVersion === 4) {
    return isBlockedIpv4Octets(lower.split('.').map(Number));
  }
  if (ipVersion === 6) {
    const mappedIpv4 = parseMappedIpv4FromIpv6(lower);
    if (mappedIpv4) {
      return isBlockedIpv4Octets(mappedIpv4);
    }
    if (
      lower === '::1' ||
      lower === '::' ||
      lower.startsWith('fe80:') ||
      lower.startsWith('fc') ||
      lower.startsWith('fd') ||
      lower.startsWith('ff')
    ) {
      return true;
    }
  }
  return false;
}

export function validateUpstreamBaseUrl(
  rawUrl: string,
  opts?: { allowLocalUpstream?: boolean },
): {
  normalizedUrl: string;
  error: string | null;
} {
  const allowLocal = Boolean(opts?.allowLocalUpstream);
  const trimmed = rawUrl.trim();
  if (!trimmed) {
    return {
      normalizedUrl: DEFAULT_PRODUCTION_API_URL,
      error: 'SMARTPREDICT_API_BASE_URL cannot be empty.',
    };
  }
  let parsed: URL;
  try {
    parsed = new URL(trimmed);
  } catch {
    return {
      normalizedUrl: DEFAULT_PRODUCTION_API_URL,
      error: 'SMARTPREDICT_API_BASE_URL must be a valid HTTP or HTTPS URL.',
    };
  }
  if (parsed.protocol !== 'http:' && parsed.protocol !== 'https:') {
    return {
      normalizedUrl: DEFAULT_PRODUCTION_API_URL,
      error: 'SMARTPREDICT_API_BASE_URL must use http:// or https://.',
    };
  }
  if (!allowLocal && parsed.protocol !== 'https:') {
    return {
      normalizedUrl: DEFAULT_PRODUCTION_API_URL,
      error: 'SMARTPREDICT_API_BASE_URL must use https:// outside local development.',
    };
  }
  if (parsed.username || parsed.password) {
    return {
      normalizedUrl: DEFAULT_PRODUCTION_API_URL,
      error: 'SMARTPREDICT_API_BASE_URL must not embed credentials in the URL.',
    };
  }
  if (parsed.search || parsed.hash) {
    return {
      normalizedUrl: DEFAULT_PRODUCTION_API_URL,
      error: 'SMARTPREDICT_API_BASE_URL must not contain query strings or fragments.',
    };
  }
  if (!allowLocal && isPrivateOrBlockedHostname(parsed.hostname)) {
    return {
      normalizedUrl: DEFAULT_PRODUCTION_API_URL,
      error:
        'SMARTPREDICT_API_BASE_URL cannot target loopback, private network, or metadata addresses.',
    };
  }
  const cleanPath = parsed.pathname.replace(/\/+$/, '');
  return {
    normalizedUrl: `${parsed.origin}${cleanPath === '/' ? '' : cleanPath}`,
    error: null,
  };
}

function parseAllowedOrigins(raw: string | undefined): string[] {
  if (!raw) return [];
  return raw
    .split(',')
    .map((item) => item.trim())
    .filter((item) => item.length > 0 && item !== '*');
}

export function getSettings(env: NodeJS.ProcessEnv = process.env): ServerSettings {
  const environment = (env.SMARTPREDICT_ENVIRONMENT || env.NODE_ENV || 'development')
    .trim()
    .toLowerCase();
  const isProd = environment === 'production';

  const apiKey = env.SMARTPREDICT_API_KEY?.trim() || null;
  const rawAllowUnauth = env.SMARTPREDICT_ALLOW_UNAUTHENTICATED?.trim().toLowerCase();
  // Production never weakens authentication regardless of SMARTPREDICT_ALLOW_UNAUTHENTICATED.
  const allowUnauthenticated = isProd ? false : rawAllowUnauth === 'true';

  const allowLocalUpstream =
    !isProd && env.SMARTPREDICT_ALLOW_LOCAL_UPSTREAM?.trim().toLowerCase() === 'true';

  const rawPrefix = env.SMARTPREDICT_API_PREFIX?.trim() || '/api/v1';
  const apiPrefix = rawPrefix.startsWith('/')
    ? rawPrefix.replace(/\/+$/, '') || ''
    : `/${rawPrefix}`;

  const rawBaseUrl = env.SMARTPREDICT_API_BASE_URL ?? DEFAULT_PRODUCTION_API_URL;
  const { normalizedUrl, error: upstreamConfigError } = validateUpstreamBaseUrl(rawBaseUrl, {
    allowLocalUpstream,
  });

  const rawHeader = (env.SMARTPREDICT_API_KEY_HEADER || 'X-API-Key').trim();
  const apiKeyHeader = /^[A-Za-z0-9-]+$/.test(rawHeader) ? rawHeader : 'X-API-Key';

  return {
    environment,
    apiHost: env.SMARTPREDICT_API_HOST || '0.0.0.0',
    apiPort: parsePositiveInt(env.PORT || env.SMARTPREDICT_API_PORT, 3000),
    apiPrefix,
    upstreamBaseUrl: normalizedUrl,
    upstreamConfigError,
    apiKey,
    apiKeyHeader,
    allowUnauthenticated,
    allowedOrigins: parseAllowedOrigins(env.SMARTPREDICT_ALLOWED_ORIGINS),
    rateLimitWindowMs: parsePositiveInt(env.SMARTPREDICT_RATE_LIMIT_WINDOW_MS, 60_000),
    rateLimitMaxRequests: parsePositiveInt(env.SMARTPREDICT_RATE_LIMIT_MAX_REQUESTS, 120),
    rateLimitPredictMaxRequests: parsePositiveInt(env.SMARTPREDICT_RATE_LIMIT_PREDICT_MAX, 30),
    connectTimeoutMs: parseTimeoutMs(
      env.SMARTPREDICT_CONNECT_TIMEOUT_MS,
      env.SMARTPREDICT_CONNECT_TIMEOUT,
      10_000,
    ),
    readTimeoutMs: parseTimeoutMs(
      env.SMARTPREDICT_READ_TIMEOUT_MS,
      env.SMARTPREDICT_READ_TIMEOUT,
      45_000,
    ),
    getMaxRetries: Math.min(4, parseNonNegativeInt(env.SMARTPREDICT_GET_MAX_RETRIES, 2)),
    maxRequestBytes: parsePositiveInt(env.SMARTPREDICT_MAX_REQUEST_BYTES, 1_000_000),
    maxBatchRecords: parsePositiveInt(env.SMARTPREDICT_MAX_BATCH_RECORDS, 1_000),
    configsDir: env.SMARTPREDICT_CONFIGS_DIR || 'configs',
    modelsDir: env.SMARTPREDICT_MODELS_DIR || 'deployment/bundle/models',
    reportsDir: env.SMARTPREDICT_REPORTS_DIR || 'deployment/bundle/reports',
  };
}
