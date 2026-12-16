import { AlertTriangle, CheckCircle2, RotateCcw } from 'lucide-react';
import { useEffect, useState, type FormEvent } from 'react';
import {
  apiClient,
  type PredictionResponse,
  type SchemaField,
  type SchemaResponse,
  SmartPredictApiError,
} from '../api';
import {
  ApiErrorBanner,
  ColdStartNotice,
  InfoBanner,
  MetricCard,
} from '../components/Metrics';
import {
  fieldHelp,
  fieldLabel,
  formFields,
  modelLabel,
  unavailable,
  validateRecord,
} from '../logic';

const SAMPLE_CUSTOMER_VALUES: Record<string, string> = {
  customerID: 'DEMO-001',
  gender: 'Female',
  SeniorCitizen: '0',
  Partner: 'Yes',
  Dependents: 'No',
  tenure: '12',
  PhoneService: 'Yes',
  MultipleLines: 'No',
  InternetService: 'Fiber optic',
  OnlineSecurity: 'No',
  OnlineBackup: 'No',
  DeviceProtection: 'No',
  TechSupport: 'No',
  StreamingTV: 'No',
  StreamingMovies: 'No',
  Contract: 'Month-to-month',
  PaperlessBilling: 'Yes',
  PaymentMethod: 'Electronic check',
  MonthlyCharges: '70',
  TotalCharges: '840',
};

function numericStep(field: SchemaField): string {
  if (field.name === 'SeniorCitizen') return '1';
  const min = field.numeric_range?.minimum;
  const max = field.numeric_range?.maximum;
  if (
    min === undefined ||
    !Number.isInteger(min) ||
    (max !== undefined && !Number.isInteger(max))
  ) {
    return '0.01';
  }
  return field.name === 'MonthlyCharges' || field.name === 'TotalCharges' ? '0.01' : '1';
}

export function CustomerPredictionPage() {
  const [schema, setSchema] = useState<SchemaResponse | null>(null);
  const [loadError, setLoadError] = useState<SmartPredictApiError | null>(null);
  const [values, setValues] = useState<Record<string, string>>({});
  const [issues, setIssues] = useState<string[]>([]);
  const [predictError, setPredictError] = useState<SmartPredictApiError | null>(null);
  const [prediction, setPrediction] = useState<PredictionResponse | null>(null);
  const [submitting, setSubmitting] = useState(false);
  const [slowWait, setSlowWait] = useState(false);

  useEffect(() => {
    const controller = new AbortController();
    apiClient
      .schema(controller.signal)
      .then((res) => {
        setSchema(res);
      })
      .catch((err) => {
        if (err instanceof SmartPredictApiError && err.code === 'aborted') return;
        setLoadError(
          err instanceof SmartPredictApiError
            ? err
            : new SmartPredictApiError(null, 'unavailable', 'Failed to load schema.'),
        );
      });
    return () => {
      controller.abort();
    };
  }, []);

  if (loadError) {
    return (
      <div className="space-y-6">
        <h1 className="text-3xl font-bold tracking-tight">Customer Prediction</h1>
        <ApiErrorBanner error={loadError} />
      </div>
    );
  }

  if (!schema) {
    return (
      <div className="space-y-6">
        <h1 className="text-3xl font-bold tracking-tight">Customer Prediction</h1>
        <div className="text-sm text-[#A3A8B8]">Loading input schema…</div>
      </div>
    );
  }

  const fields = formFields(schema);
  const isFallbackSchema = schema.data_source === 'local_bundle_fallback';

  const buildPayload = (): Record<string, unknown> => {
    const payload: Record<string, unknown> = {};
    for (const field of fields) {
      const raw = values[field.name] ?? '';
      if (field.data_type === 'numeric') {
        if (raw.trim() === '') {
          payload[field.name] = null;
        } else {
          const num = Number(raw);
          payload[field.name] = Number.isFinite(num) ? num : raw;
        }
      } else if (field.name === schema.id_column) {
        payload[field.name] = raw;
      } else {
        payload[field.name] = raw.trim();
      }
    }
    return payload;
  };

  const handleLoadSample = () => {
    const next: Record<string, string> = {};
    for (const field of fields) {
      if (field.name in SAMPLE_CUSTOMER_VALUES) {
        next[field.name] = SAMPLE_CUSTOMER_VALUES[field.name];
      }
    }
    setValues(next);
    setIssues([]);
    setPredictError(null);
    setPrediction(null);
  };

  const handleReset = () => {
    setValues({});
    setIssues([]);
    setPredictError(null);
    setPrediction(null);
  };

  const handleSubmit = async (e: FormEvent) => {
    e.preventDefault();
    if (submitting) return;
    setPredictError(null);
    setPrediction(null);

    const record = buildPayload();
    const clientIssues = validateRecord(record, schema);
    if (clientIssues.length > 0) {
      setIssues(clientIssues);
      return;
    }

    setIssues([]);
    setSubmitting(true);
    setSlowWait(false);
    const timer = setTimeout(() => setSlowWait(true), 3_500);
    try {
      const res = await apiClient.predict(record);
      setPrediction(res);
    } catch (err) {
      setPredictError(
        err instanceof SmartPredictApiError
          ? err
          : new SmartPredictApiError(null, 'prediction_failed', 'Prediction request failed.'),
      );
    } finally {
      clearTimeout(timer);
      setSubmitting(false);
      setSlowWait(false);
    }
  };

  const label = prediction?.labels?.[0];
  const probability = prediction?.probabilities?.[0] ?? null;
  const customerId = prediction?.customer_ids?.[0] ?? null;

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-start justify-between gap-3">
        <div>
          <h1 className="text-3xl font-bold tracking-tight">Customer Prediction</h1>
          <p className="mt-1 text-sm text-[#A3A8B8]">
            Schema-driven input form ·{' '}
            {isFallbackSchema ? 'Schema source: Local Bundle Fallback' : 'Schema source: Production FastAPI'}
          </p>
        </div>
        <div className="flex flex-wrap items-center gap-2">
          <button
            type="button"
            onClick={handleLoadSample}
            disabled={submitting}
            className="whitespace-nowrap rounded-md border border-[#3B3D4A] bg-[#262730] px-3 py-1.5 text-xs font-medium text-[#FAFAFA] hover:bg-[#31333F] disabled:opacity-50"
          >
            Load sample customer
          </button>
          <button
            type="button"
            onClick={handleReset}
            disabled={submitting}
            className="inline-flex items-center gap-1.5 whitespace-nowrap rounded-md border border-[#3B3D4A] bg-[#262730] px-3 py-1.5 text-xs font-medium text-[#D0D4E0] hover:bg-[#31333F] disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset
          </button>
        </div>
      </div>

      <p className="text-sm leading-relaxed text-[#D0D4E0]">
        Enter one raw customer record. Required fields are marked{' '}
        <code className="text-[#6EA1D4]">*</code>. The optional{' '}
        <code className="text-[#6EA1D4]">Churn</code> target is not requested. Predictions are
        scored solely by the authenticated backend XGBoost model (threshold 0.46).
      </p>

      {isFallbackSchema && (
        <InfoBanner>
          Input fields below were loaded from the bundled local schema fallback while the
          authenticated production schema endpoint is unavailable. Prediction submission still
          requires a configured server-side <code>SMARTPREDICT_API_KEY</code>.
        </InfoBanner>
      )}

      <form
        noValidate
        onSubmit={handleSubmit}
        className="space-y-6 rounded-lg border border-[#2E303D] bg-[#262730] p-6"
      >
        <div className="grid grid-cols-1 gap-5 sm:grid-cols-2 lg:grid-cols-3">
          {fields.map((field) => {
            const val = values[field.name] ?? '';
            const hasSelect =
              field.data_type === 'categorical' ||
              (field.data_type === 'numeric' && field.allowed_values !== null);

            return (
              <div key={field.name} className="space-y-1.5">
                <label
                  htmlFor={`field_${field.name}`}
                  className="block text-sm font-medium text-[#FAFAFA]"
                >
                  {fieldLabel(field)}
                </label>

                {hasSelect ? (
                  <select
                    id={`field_${field.name}`}
                    value={val}
                    onChange={(e) =>
                      setValues((prev) => ({ ...prev, [field.name]: e.target.value }))
                    }
                    className="w-full rounded-md border border-[#3B3D4A] bg-[#0E1117] px-3 py-2 text-sm text-[#FAFAFA] focus:border-[#4C78A8] focus:outline-none"
                  >
                    <option value="">Choose an option</option>
                    {(field.allowed_values || []).map((opt) => (
                      <option key={opt} value={opt}>
                        {opt}
                      </option>
                    ))}
                  </select>
                ) : field.data_type === 'numeric' ? (
                  <input
                    id={`field_${field.name}`}
                    type="number"
                    min={field.numeric_range?.minimum}
                    max={field.numeric_range?.maximum}
                    step={numericStep(field)}
                    value={val}
                    onChange={(e) =>
                      setValues((prev) => ({ ...prev, [field.name]: e.target.value }))
                    }
                    className="w-full rounded-md border border-[#3B3D4A] bg-[#0E1117] px-3 py-2 text-sm tabular-nums text-[#FAFAFA] focus:border-[#4C78A8] focus:outline-none"
                  />
                ) : (
                  <input
                    id={`field_${field.name}`}
                    type="text"
                    placeholder={field.required ? 'required' : ''}
                    value={val}
                    onChange={(e) =>
                      setValues((prev) => ({ ...prev, [field.name]: e.target.value }))
                    }
                    className="w-full rounded-md border border-[#3B3D4A] bg-[#0E1117] px-3 py-2 text-sm text-[#FAFAFA] focus:border-[#4C78A8] focus:outline-none"
                  />
                )}

                <p className="text-[11px] leading-snug text-[#A3A8B8]">{fieldHelp(field)}</p>
              </div>
            );
          })}
        </div>

        <div className="pt-2">
          <button
            type="submit"
            disabled={submitting}
            className="whitespace-nowrap rounded-md bg-[#4C78A8] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#3F6792] disabled:opacity-50"
          >
            {submitting ? 'Scoring one customer…' : 'Get prediction'}
          </button>
        </div>
      </form>

      <ColdStartNotice visible={submitting && slowWait} />

      {issues.length > 0 && (
        <div
          role="alert"
          className="rounded-lg border border-red-500/40 bg-red-950/40 p-4 text-sm text-red-200"
        >
          <div className="font-semibold">
            Please correct the following fields. No prediction request was sent.
          </div>
          <ul className="mt-2 list-disc space-y-1 pl-5 text-xs">
            {issues.map((issue) => (
              <li key={issue}>{issue}</li>
            ))}
          </ul>
        </div>
      )}

      {predictError && (
        <div className="space-y-2">
          <ApiErrorBanner error={predictError} />
          <p className="text-xs text-[#A3A8B8]">No prediction was produced for this submission.</p>
        </div>
      )}

      {!prediction && issues.length === 0 && !predictError && (
        <InfoBanner>Complete the required fields and submit. No prediction has been made.</InfoBanner>
      )}

      {prediction && label !== undefined && (
        <div className="space-y-4">
          <div
            className={`flex items-center gap-3 rounded-lg border p-4 ${
              label === 1
                ? 'border-amber-500/40 bg-amber-950/40 text-amber-200'
                : 'border-emerald-500/40 bg-emerald-950/35 text-emerald-200'
            }`}
          >
            {label === 1 ? (
              <AlertTriangle className="h-6 w-6 shrink-0 text-amber-400" aria-hidden="true" />
            ) : (
              <CheckCircle2 className="h-6 w-6 shrink-0 text-emerald-400" aria-hidden="true" />
            )}
            <div>
              <div className="text-2xl font-bold">{modelLabel(label)}</div>
              <div className="text-xs opacity-85">
                {label === 1
                  ? `Predicted positive churn class (probability >= ${prediction.threshold})`
                  : `Predicted negative class (probability < ${prediction.threshold})`}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-3">
            <MetricCard label="Decision" value={`${modelLabel(label)} (labels[0]=${label})`} />
            <MetricCard
              label="Positive-class churn probability"
              value={probability !== null ? probability.toFixed(6) : 'Unavailable'}
              help="Positive-class probability returned by the backend; probability is not re-thresholded here."
            />
            <MetricCard label="Decision threshold" value={unavailable(prediction.threshold)} />
          </div>

          <p className="text-xs tabular-nums text-[#A3A8B8]">
            labels[0]={label}; probabilities[0]={probability ?? 'null'}; threshold=
            {prediction.threshold}. Backend values are not recalculated or re-thresholded.
          </p>

          <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
            <MetricCard label="Records scored" value={prediction.n_records} />
            <MetricCard label="Customer ID" value={unavailable(customerId)} />
          </div>

          <p className="text-xs text-[#A3A8B8]">
            Source endpoint: POST /api/v1/predict · schema version: {schema.schema_version} ·
            classification uses backend <code className="text-[#D0D4E0]">labels</code>, probability
            uses <code className="text-[#D0D4E0]">probabilities</code>, threshold uses{' '}
            <code className="text-[#D0D4E0]">threshold</code>.
          </p>
        </div>
      )}
    </div>
  );
}
