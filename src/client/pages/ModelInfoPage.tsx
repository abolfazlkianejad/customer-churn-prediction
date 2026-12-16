import { Search } from 'lucide-react';
import { useEffect, useMemo, useState } from 'react';
import { apiClient, type ModelInfoResponse, SmartPredictApiError } from '../api';
import {
  ApiErrorBanner,
  ColdStartNotice,
  InfoBanner,
  MetricCard,
} from '../components/Metrics';
import { formatThreshold, safeMetadata, unavailable } from '../logic';

export function ModelInfoPage() {
  const [info, setInfo] = useState<ModelInfoResponse | null>(null);
  const [error, setError] = useState<SmartPredictApiError | null>(null);
  const [slowWait, setSlowWait] = useState(false);
  const [featureFilter, setFeatureFilter] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    const timer = setTimeout(() => setSlowWait(true), 3_500);

    apiClient
      .modelInfo(controller.signal)
      .then((res) => {
        setInfo(res);
      })
      .catch((err) => {
        if (err instanceof SmartPredictApiError && err.code === 'aborted') return;
        setError(
          err instanceof SmartPredictApiError
            ? err
            : new SmartPredictApiError(null, 'unavailable', 'Failed to load model info.'),
        );
      })
      .finally(() => {
        clearTimeout(timer);
        setSlowWait(false);
      });

    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, []);

  const filteredFeatures = useMemo(() => {
    if (!info) return [];
    const q = featureFilter.trim().toLowerCase();
    if (!q) return info.feature_names;
    return info.feature_names.filter((f) => f.toLowerCase().includes(q));
  }, [info, featureFilter]);

  if (error) {
    return (
      <div className="space-y-6">
        <h1 className="text-3xl font-bold tracking-tight">Model Information</h1>
        <ApiErrorBanner error={error} />
      </div>
    );
  }

  if (!info) {
    return (
      <div className="space-y-6">
        <h1 className="text-3xl font-bold tracking-tight">Model Information</h1>
        <ColdStartNotice visible={slowWait} />
        <div className="text-sm text-[#A3A8B8]">Loading model information…</div>
      </div>
    );
  }

  const metadata = info.metadata || {};
  const modelMeta = (metadata.model || {}) as Record<string, unknown>;
  const modelName = modelMeta.name ?? info.selected_model;
  const cleanedMetadata = safeMetadata(metadata);
  const isFallback = info.data_source === 'local_bundle_fallback';

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Model Information</h1>
          <p className="mt-1 text-sm text-[#A3A8B8]">
            Read-only model card from GET /api/v1/model/info. No browser artifact access.
          </p>
        </div>
        <span
          className={`rounded-md border px-2.5 py-1 text-xs font-medium ${
            isFallback
              ? 'border-amber-500/40 bg-amber-950/40 text-amber-200'
              : 'border-emerald-500/40 bg-emerald-950/35 text-emerald-200'
          }`}
        >
          {isFallback ? 'Source: Local Bundle Fallback' : 'Source: Production FastAPI'}
        </span>
      </div>

      {isFallback && (
        <InfoBanner>
          Showing bundled fallback metadata rather than a live authenticated response from the
          production API. Reason: {info.fallback_reason || 'Production API unavailable.'}
        </InfoBanner>
      )}

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2 lg:grid-cols-4">
        <MetricCard label="Model name" value={unavailable(modelName || info.selected_model)} />
        <MetricCard label="Model version" value={unavailable(modelMeta.version)} />
        <MetricCard label="Model type" value={unavailable(modelMeta.model_type)} />
        <MetricCard label="Decision threshold" value={formatThreshold(info.decision_threshold)} />
      </div>

      <hr className="border-[#2E303D]" />

      <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
        <MetricCard label="Feature count" value={unavailable(info.feature_count)} />
        <MetricCard label="Model name from health contract" value={unavailable(info.selected_model)} />
      </div>

      <div className="flex flex-wrap items-center justify-between gap-3">
        <p className="text-xs text-[#A3A8B8]">
          Feature names are transformed model features returned by the API contract, not raw CSV
          columns. Raw inference schema is available separately from GET /api/v1/schema.
        </p>
        <div className="relative w-full sm:w-64">
          <Search
            className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#A3A8B8]"
            aria-hidden="true"
          />
          <input
            type="search"
            aria-label="Filter transformed features"
            placeholder="Filter features…"
            value={featureFilter}
            onChange={(e) => setFeatureFilter(e.target.value)}
            className="w-full rounded-md border border-[#3B3D4A] bg-[#0E1117] py-1.5 pl-8 pr-3 text-xs text-[#FAFAFA] focus:border-[#4C78A8] focus:outline-none"
          />
        </div>
      </div>

      <div className="max-h-72 overflow-y-auto rounded-lg border border-[#2E303D] bg-[#262730]">
        <table className="min-w-full divide-y divide-[#3B3D4A] text-left text-xs">
          <thead className="sticky top-0 bg-[#1A1C24] text-[#A3A8B8]">
            <tr>
              <th className="w-16 px-4 py-2 font-medium">#</th>
              <th className="px-4 py-2 font-medium">
                feature ({filteredFeatures.length} of {info.feature_names.length})
              </th>
            </tr>
          </thead>
          <tbody className="divide-y divide-[#2E303D]">
            {filteredFeatures.length === 0 ? (
              <tr>
                <td colSpan={2} className="px-4 py-6 text-center text-[#A3A8B8]">
                  No transformed features match &ldquo;{featureFilter}&rdquo;.
                </td>
              </tr>
            ) : (
              filteredFeatures.map((feature, idx) => (
                <tr key={feature} className="hover:bg-[#31333F]/50">
                  <td className="px-4 py-2 font-mono tabular-nums text-[#A3A8B8]">{idx + 1}</td>
                  <td className="px-4 py-2 font-mono text-[#D0D4E0]">{feature}</td>
                </tr>
              ))
            )}
          </tbody>
        </table>
      </div>

      <div className="space-y-3">
        <h2 className="text-xl font-semibold">Safe public metadata</h2>
        <pre className="max-h-[480px] overflow-auto rounded-lg border border-[#2E303D] bg-[#1A1C24] p-4 font-mono text-xs text-[#D0D4E0]">
          {JSON.stringify(cleanedMetadata, null, 2)}
        </pre>
        <p className="text-xs text-[#A3A8B8]">
          Only public metadata is shown. Paths, secrets, artifact integrity, internal artifacts, API
          keys, and server configuration are not displayed.
        </p>
      </div>
    </div>
  );
}
