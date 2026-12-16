import { RefreshCw } from 'lucide-react';
import { useCallback, useEffect, useState } from 'react';
import {
  apiClient,
  type ApiDiagnosticsResponse,
  type AuthVerificationStatus,
  SmartPredictApiError,
} from '../api';
import {
  ApiErrorBanner,
  ColdStartNotice,
  InfoBanner,
  MetricCard,
} from '../components/Metrics';
import { formatNumber, unavailable } from '../logic';

function formatAuthStatus(status: AuthVerificationStatus | undefined): string {
  switch (status) {
    case 'verified':
      return 'Verified (HTTP 200)';
    case 'not_configured':
      return 'Not Configured';
    case 'unauthorized':
      return 'Unauthorized (HTTP 401)';
    case 'forbidden':
      return 'Forbidden (HTTP 403)';
    case 'unverified_upstream_error':
      return 'Unverified (Upstream Error)';
    default:
      return 'Unavailable';
  }
}

function formatConnectionStatus(
  status: ApiDiagnosticsResponse['connection_status'] | undefined,
): string {
  switch (status) {
    case 'connected':
      return 'Connected';
    case 'timeout':
      return 'Timed Out';
    case 'connection_error':
      return 'Connection Error';
    case 'rate_limited':
      return 'Rate Limited (429)';
    case 'server_error':
      return 'Upstream Server Error';
    case 'invalid_response':
      return 'Invalid Response';
    default:
      return 'Unknown';
  }
}

export function ApiStatusPage() {
  const [diagnostics, setDiagnostics] = useState<ApiDiagnosticsResponse | null>(null);
  const [error, setError] = useState<SmartPredictApiError | null>(null);
  const [loading, setLoading] = useState(true);
  const [slowWait, setSlowWait] = useState(false);

  const runCheck = useCallback(async (signal?: AbortSignal) => {
    setLoading(true);
    setError(null);
    setSlowWait(false);

    const coldStartTimer = setTimeout(() => {
      setSlowWait(true);
    }, 3_500);

    try {
      const res = await apiClient.diagnostics(signal);
      setDiagnostics(res);
    } catch (err) {
      if (err instanceof SmartPredictApiError && err.code === 'aborted') {
        return;
      }
      setError(
        err instanceof SmartPredictApiError
          ? err
          : new SmartPredictApiError(null, 'connection_error', 'Failed to check API status.'),
      );
    } finally {
      clearTimeout(coldStartTimer);
      setLoading(false);
      setSlowWait(false);
    }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    void runCheck(controller.signal);
    return () => {
      controller.abort();
    };
  }, [runCheck]);

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">API Status</h1>
          <p className="mt-1 text-sm text-[#A3A8B8]">
            Live production FastAPI liveness, connection diagnostics, and authenticated readiness.
          </p>
        </div>
        <button
          type="button"
          onClick={() => void runCheck()}
          disabled={loading}
          className="inline-flex items-center gap-2 whitespace-nowrap rounded-md border border-[#3B3D4A] bg-[#262730] px-4 py-2 text-sm font-medium text-[#FAFAFA] hover:bg-[#31333F] disabled:opacity-50"
        >
          <RefreshCw
            className={`h-4 w-4 text-[#4C78A8] ${loading ? 'animate-spin' : ''}`}
            aria-hidden="true"
          />
          {loading ? 'Checking…' : 'Check API Status'}
        </button>
      </div>

      <ColdStartNotice visible={loading && slowWait} />

      {error && <ApiErrorBanner error={error} />}

      {diagnostics && (
        <>
          <section className="space-y-3">
            <h2 className="text-xl font-semibold">Service availability & latency</h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                label="API availability"
                value={diagnostics.api_available ? 'Available' : 'Unavailable'}
              />
              <MetricCard
                label="Connection status"
                value={formatConnectionStatus(diagnostics.connection_status)}
              />
              <MetricCard
                label="Liveness response time"
                value={
                  diagnostics.liveness_latency_ms !== null
                    ? `${diagnostics.liveness_latency_ms} ms`
                    : 'Unavailable'
                }
              />
              <MetricCard
                label="Authentication status"
                value={formatAuthStatus(diagnostics.auth_status)}
              />
            </div>

            {diagnostics.cold_start_suspected && (
              <InfoBanner>
                High response latency (&ge; 5s) was observed during this check, consistent with a
                Render free-tier cold start.
              </InfoBanner>
            )}

            {diagnostics.liveness_error && (
              <ApiErrorBanner
                error={
                  new SmartPredictApiError(
                    diagnostics.liveness_status_code,
                    diagnostics.liveness_error.code,
                    diagnostics.liveness_error.message,
                  )
                }
              />
            )}
          </section>

          <section className="space-y-3">
            <h2 className="text-xl font-semibold">Authenticated readiness & limits</h2>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                label="Artifacts ready"
                value={
                  diagnostics.readiness
                    ? unavailable(diagnostics.readiness.artifacts_ready)
                    : 'Unverified'
                }
              />
              <MetricCard
                label="Model loaded"
                value={
                  diagnostics.readiness
                    ? unavailable(diagnostics.readiness.model_loaded)
                    : 'Unverified'
                }
              />
              <MetricCard
                label="Preprocessor loaded"
                value={
                  diagnostics.readiness
                    ? unavailable(diagnostics.readiness.preprocessor_loaded)
                    : 'Unverified'
                }
              />
              <MetricCard
                label="Protected endpoint latency"
                value={
                  diagnostics.auth_latency_ms !== null
                    ? `${diagnostics.auth_latency_ms} ms`
                    : 'Unavailable'
                }
              />
            </div>

            {diagnostics.auth_status === 'not_configured' && (
              <InfoBanner>
                <code>SMARTPREDICT_API_KEY</code> is not configured on the Express server. Public
                liveness (<code>GET /health/live</code>) is verified directly against Render, while
                authenticated endpoints (<code>/api/v1/health</code>, <code>/predict</code>,{' '}
                <code>/model/info</code>) remain unverified until a server-side key is supplied.
              </InfoBanner>
            )}

            {diagnostics.auth_error && (
              <ApiErrorBanner
                error={
                  new SmartPredictApiError(
                    diagnostics.auth_status_code,
                    diagnostics.auth_error.code,
                    diagnostics.auth_error.message,
                  )
                }
              />
            )}

            {diagnostics.limits && (
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-3 pt-2">
                <MetricCard
                  label="Max batch records"
                  value={diagnostics.limits.max_batch_records}
                />
                <MetricCard
                  label="Max request bytes"
                  value={formatNumber(diagnostics.limits.max_request_bytes, 0)}
                />
                <MetricCard
                  label="Batch enabled"
                  value={unavailable(diagnostics.limits.batch_enabled)}
                />
              </div>
            )}
          </section>

          <section className="rounded-lg border border-[#2E303D] bg-[#262730] p-4 text-xs text-[#A3A8B8] space-y-1">
            <div>
              <strong className="text-[#D0D4E0]">Upstream base URL:</strong>{' '}
              <code>{diagnostics.upstream_base_url}</code> (prefix{' '}
              <code>{diagnostics.api_prefix}</code>)
            </div>
            <div>
              <strong className="text-[#D0D4E0]">Checked at:</strong> {diagnostics.checked_at}
            </div>
            <div>
              <strong className="text-[#D0D4E0]">Last successful health check:</strong>{' '}
              {diagnostics.last_successful_check ?? 'None in current server session'}
            </div>
          </section>
        </>
      )}
    </div>
  );
}
