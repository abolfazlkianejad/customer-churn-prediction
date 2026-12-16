import { useEffect, useState } from 'react';
import {
  apiClient,
  type ApiDiagnosticsResponse,
  type HealthResponse,
  type LimitsResponse,
  type ModelInfoResponse,
  type SchemaResponse,
  SmartPredictApiError,
  type StatusResponse,
} from '../api';
import {
  ApiErrorBanner,
  ColdStartNotice,
  InfoBanner,
  MetricCard,
} from '../components/Metrics';
import { formatNumber, formatThreshold, unavailable } from '../logic';

type SectionResult<T> = { data: T; error: null } | { data: null; error: SmartPredictApiError };

async function safeRead<T>(fn: () => Promise<T>): Promise<SectionResult<T>> {
  try {
    return { data: await fn(), error: null };
  } catch (err) {
    if (err instanceof SmartPredictApiError) {
      return { data: null, error: err };
    }
    return {
      data: null,
      error: new SmartPredictApiError(null, 'unavailable', 'This API section is unavailable.'),
    };
  }
}

const METRIC_ORDER: Array<[string, string]> = [
  ['roc_auc', 'ROC-AUC'],
  ['average_precision', 'Average precision'],
  ['f1', 'F1'],
  ['accuracy', 'Accuracy'],
  ['precision', 'Precision'],
  ['recall', 'Recall'],
  ['brier_score', 'Brier score'],
  ['log_loss', 'Log loss'],
];

export function OverviewPage() {
  const [loading, setLoading] = useState(true);
  const [slowWait, setSlowWait] = useState(false);
  const [diagnostics, setDiagnostics] = useState<SectionResult<ApiDiagnosticsResponse> | null>(
    null,
  );
  const [health, setHealth] = useState<SectionResult<HealthResponse> | null>(null);
  const [status, setStatus] = useState<SectionResult<StatusResponse> | null>(null);
  const [modelInfo, setModelInfo] = useState<SectionResult<ModelInfoResponse> | null>(null);
  const [schema, setSchema] = useState<SectionResult<SchemaResponse> | null>(null);
  const [limits, setLimits] = useState<SectionResult<LimitsResponse> | null>(null);

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => setSlowWait(true), 3_500);
    let active = true;

    (async () => {
      const [dg, h, st, mi, sc, lm] = await Promise.all([
        safeRead(() => apiClient.diagnostics(controller.signal)),
        safeRead(() => apiClient.health(controller.signal)),
        safeRead(() => apiClient.status(controller.signal)),
        safeRead(() => apiClient.modelInfo(controller.signal)),
        safeRead(() => apiClient.schema(controller.signal)),
        safeRead(() => apiClient.limits(controller.signal)),
      ]);
      if (!active) return;
      setDiagnostics(dg);
      setHealth(h);
      setStatus(st);
      setModelInfo(mi);
      setSchema(sc);
      setLimits(lm);
      setLoading(false);
      setSlowWait(false);
      clearTimeout(timer);
    })();

    return () => {
      active = false;
      clearTimeout(timer);
      controller.abort();
    };
  }, []);

  const diagData = diagnostics?.data;
  const healthData = health?.data;
  const statusData = status?.data;
  const modelData = modelInfo?.data;
  const schemaData = schema?.data;
  const limitsData = limits?.data;

  const metadata = (modelData?.metadata || {}) as Record<string, unknown>;
  const modelMeta = (metadata.model || {}) as Record<string, unknown>;
  const finalTest = (metadata.final_test || {}) as Record<string, unknown>;
  const testMetrics = (finalTest.metrics || {}) as Record<string, unknown>;

  const availableEvalMetrics = METRIC_ORDER.filter(
    ([key]) => typeof testMetrics[key] === 'number' && Number.isFinite(testMetrics[key] as number),
  ).map(([key, label]) => ({ key, label, value: testMetrics[key] as number }));

  const isFallbackModel = modelData?.data_source === 'local_bundle_fallback';

  return (
    <div className="space-y-8">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">SmartPredict Customer Churn</h1>
        <p className="mt-1 text-sm text-[#A3A8B8]">
          React Dashboard · Express Server Proxy → Production FastAPI → SmartPredict Core
        </p>
        <p className="mt-3 text-sm leading-relaxed text-[#D0D4E0]">
          A server-backed presentation layer for the separately hosted FastAPI churn inference
          service. All predictions pass through the Express proxy to FastAPI; no model artifacts or
          API keys are exposed in the browser.
        </p>
      </div>

      <hr className="border-[#2E303D]" />

      <ColdStartNotice visible={loading && slowWait} />
      {loading && <div className="text-sm text-[#A3A8B8]">Checking SmartPredict API…</div>}

      <section className="space-y-3">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xl font-semibold">Service health &amp; connection</h2>
          {diagData && (
            <span
              className={`rounded-md border px-2.5 py-0.5 text-xs font-medium ${
                diagData.api_available
                  ? 'border-emerald-500/40 bg-emerald-950/35 text-emerald-200'
                  : 'border-red-500/40 bg-red-950/40 text-red-200'
              }`}
            >
              {diagData.api_available
                ? `Public Liveness: Connected (${diagData.liveness_latency_ms ?? '-'} ms)`
                : `Public Liveness: ${diagData.connection_status}`}
            </span>
          )}
        </div>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard label="API health" value={unavailable(healthData?.status)} />
          <MetricCard label="Artifacts ready" value={unavailable(healthData?.artifacts_ready)} />
          <MetricCard label="Model loaded" value={unavailable(healthData?.model_loaded)} />
          <MetricCard
            label="Preprocessor loaded"
            value={unavailable(healthData?.preprocessor_loaded)}
          />
        </div>
        {health?.error && <ApiErrorBanner error={health.error} />}
        {status?.error ? (
          <ApiErrorBanner error={status.error} />
        ) : (
          <p className="text-xs text-[#A3A8B8]">
            GET /api/v1/status: {unavailable(statusData?.service)} · checked at{' '}
            {unavailable(statusData?.checked_at)}
          </p>
        )}
      </section>

      <section className="space-y-4">
        <div className="flex flex-wrap items-center justify-between gap-2">
          <h2 className="text-xl font-semibold">Active model</h2>
          {modelData?.data_source && (
            <span
              className={`rounded-md border px-2.5 py-0.5 text-xs font-medium ${
                isFallbackModel
                  ? 'border-amber-500/40 bg-amber-950/40 text-amber-200'
                  : 'border-emerald-500/40 bg-emerald-950/35 text-emerald-200'
              }`}
            >
              {isFallbackModel ? 'Local Bundle Fallback' : 'Live Production API'}
            </span>
          )}
        </div>
        {modelInfo?.error ? (
          <ApiErrorBanner error={modelInfo.error} />
        ) : (
          <>
            {isFallbackModel && (
              <InfoBanner>
                Model details below are from the local bundle fallback (not a live authenticated
                production API response): {modelData?.fallback_reason || 'Production API unavailable.'}
              </InfoBanner>
            )}
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-5">
              <MetricCard label="Model" value={unavailable(modelData?.selected_model)} />
              <MetricCard label="Model version" value={unavailable(modelMeta.version)} />
              <MetricCard label="Model type" value={unavailable(modelMeta.model_type)} />
              <MetricCard
                label="Decision threshold"
                value={formatThreshold(modelData?.decision_threshold)}
              />
              <MetricCard label="Feature count" value={unavailable(modelData?.feature_count)} />
            </div>
            <p className="text-xs text-[#A3A8B8]">
              Training timestamp: {unavailable(metadata.trained_at)}
            </p>

            <div className="space-y-3 pt-1">
              <div className="text-sm font-semibold">
                Historical final-test metrics (not fresh validation)
              </div>
              {availableEvalMetrics.length === 0 ? (
                <InfoBanner>No evaluation metrics are available from the API.</InfoBanner>
              ) : (
                <>
                  <div className="grid grid-cols-2 gap-3 sm:grid-cols-4 lg:grid-cols-8">
                    {availableEvalMetrics.map((m) => (
                      <MetricCard key={m.key} label={m.label} value={m.value.toFixed(4)} />
                    ))}
                  </div>
                  <div className="rounded-lg border border-[#2E303D] bg-[#262730] p-4 space-y-2.5">
                    {availableEvalMetrics.map((m) => (
                      <div
                        key={m.key}
                        className="grid grid-cols-[140px_1fr_60px] items-center gap-3 text-xs"
                      >
                        <span className="truncate text-[#D0D4E0]">{m.label}</span>
                        <div className="h-4 overflow-hidden rounded bg-[#1A1C24]">
                          <div
                            className="h-full rounded bg-[#4C78A8] transition-all"
                            style={{ width: `${Math.min(100, Math.max(0, m.value * 100))}%` }}
                          />
                        </div>
                        <span className="text-right font-mono text-[#FAFAFA]">
                          {m.value.toFixed(4)}
                        </span>
                      </div>
                    ))}
                  </div>
                </>
              )}
            </div>
          </>
        )}
      </section>

      <section className="space-y-3">
        <h2 className="text-xl font-semibold">Prediction contract</h2>
        <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
          <MetricCard
            label="Raw input fields"
            value={schemaData ? String(schemaData.feature_names.length) : 'Unavailable'}
          />
          <MetricCard
            label="Required fields"
            value={schemaData ? String(schemaData.required_fields.length) : 'Unavailable'}
          />
          <MetricCard label="Target required" value={unavailable(schemaData?.target_required)} />
          <MetricCard label="Identifier" value={unavailable(schemaData?.id_column)} />
        </div>
        {schema?.error ? (
          <ApiErrorBanner error={schema.error} />
        ) : (
          <p className="text-xs text-[#A3A8B8]">
            Raw schema source:{' '}
            {schemaData?.data_source === 'local_bundle_fallback'
              ? 'Local bundle fallback (GET /api/v1/schema unavailable)'
              : 'GET /api/v1/schema'}
            . Optional target is not requested for prediction.
          </p>
        )}
      </section>

      <section className="space-y-3">
        <h2 className="text-xl font-semibold">Operational limits</h2>
        {limits?.error ? (
          <ApiErrorBanner error={limits.error} />
        ) : (
          <>
            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
              <MetricCard
                label="Max batch records"
                value={unavailable(limitsData?.max_batch_records)}
              />
              <MetricCard
                label="Max request bytes"
                value={formatNumber(limitsData?.max_request_bytes, 0)}
              />
              <MetricCard label="Batch enabled" value={unavailable(limitsData?.batch_enabled)} />
              <MetricCard
                label="Supported modes"
                value={limitsData?.supported_prediction_modes?.join(', ') || 'Unavailable'}
              />
            </div>
            <p className="text-xs text-[#A3A8B8]">
              Limits source:{' '}
              {limitsData?.data_source === 'local_bundle_fallback'
                ? 'Local configuration fallback'
                : 'GET /api/v1/limits'}
              . CSV is parsed in the browser and sent as JSON chunks.
            </p>
          </>
        )}
      </section>

      <InfoBanner>
        See the <strong>API Status</strong> page for live Render liveness latency, cold-start
        detection, and authentication verification status.
      </InfoBanner>
    </div>
  );
}
