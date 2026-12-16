import { AlertTriangle, Clock, Info } from 'lucide-react';
import type { SmartPredictApiError } from '../api';

export function MetricCard({
  label,
  value,
  help,
}: {
  label: string;
  value: string | number;
  help?: string;
}) {
  return (
    <div className="rounded-lg border border-[#2E303D] bg-[#262730] p-4" title={help}>
      <div className="text-xs font-medium text-[#A3A8B8]">{label}</div>
      <div className="mt-1.5 truncate text-2xl font-semibold tracking-tight tabular-nums text-[#FAFAFA]">
        {value}
      </div>
    </div>
  );
}

export function ApiErrorBanner({ error }: { error: SmartPredictApiError }) {
  const details: string[] = [];
  if (error.statusCode !== null) details.push(`HTTP ${error.statusCode}`);
  if (error.code) details.push(`code ${error.code}`);
  if (error.retryAfterSeconds !== undefined) {
    details.push(`retry after ${error.retryAfterSeconds}s`);
  }

  let hint: string | null = null;
  if (error.code === 'api_key_not_configured') {
    hint =
      'Configure SMARTPREDICT_API_KEY in the server environment (not in browser code) to enable authenticated requests to Render.';
  } else if (error.code === 'unauthorized' || error.code === 'forbidden') {
    hint =
      'Verify the server-side SMARTPREDICT_API_KEY and SMARTPREDICT_API_KEY_HEADER environment variables. Never enter API keys in the browser.';
  } else if (error.statusCode === 429 || error.code === 'rate_limited') {
    hint = 'Upstream rate limit reached. Wait briefly before submitting another request.';
  } else if (error.code === 'timeout' || error.code === 'read_timeout') {
    hint =
      'Render free-tier services sleep when idle and can take over 30 seconds to wake up. Retry once the service finishes starting.';
  } else if (error.statusCode === 413) {
    hint = 'Reduce chunk size; the backend rejected an oversized request.';
  } else if (error.statusCode === 422) {
    hint = 'The request did not match the backend schema; no prediction was made.';
  }

  return (
    <div className="space-y-2" role="alert" aria-live="polite">
      <div className="flex items-start gap-3 rounded-lg border border-red-500/40 bg-red-950/40 p-4 text-sm text-red-200">
        <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-red-400" aria-hidden="true" />
        <div>
          <div className="font-medium">{error.message}</div>
          {details.length > 0 && (
            <div className="mt-1 text-xs tabular-nums text-red-300/80">{details.join(' · ')}</div>
          )}
        </div>
      </div>
      {hint && (
        <div className="flex items-start gap-2.5 rounded-lg border border-[#4C78A8]/40 bg-[#4C78A8]/10 p-3 text-xs text-[#D0E2F5]">
          <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#4C78A8]" aria-hidden="true" />
          <span>{hint}</span>
        </div>
      )}
    </div>
  );
}

export function ColdStartNotice({ visible }: { visible: boolean }) {
  if (!visible) return null;
  return (
    <div
      role="status"
      aria-live="polite"
      className="flex items-start gap-2.5 rounded-lg border border-amber-500/40 bg-amber-950/35 p-3.5 text-sm text-amber-200"
    >
      <Clock className="mt-0.5 h-4 w-4 shrink-0 text-amber-400" aria-hidden="true" />
      <div>
        <div className="font-medium">Waiting for API response…</div>
        <div className="mt-0.5 text-xs text-amber-200/85">
          The Render free-tier service may be waking from a cold start (this can take 30–50
          seconds). Navigation remains responsive while the check completes.
        </div>
      </div>
    </div>
  );
}

export function InfoBanner({ children }: { children: React.ReactNode }) {
  return (
    <div className="flex items-start gap-2.5 rounded-lg border border-[#4C78A8]/40 bg-[#4C78A8]/15 p-3.5 text-sm text-[#D6E6F7]">
      <Info className="mt-0.5 h-4 w-4 shrink-0 text-[#6EA1D4]" aria-hidden="true" />
      <div>{children}</div>
    </div>
  );
}
