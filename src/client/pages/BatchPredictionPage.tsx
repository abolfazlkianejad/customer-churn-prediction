import { ChevronDown, ChevronRight, Download, Search, Upload, X } from 'lucide-react';
import { useEffect, useMemo, useRef, useState, type ChangeEvent } from 'react';
import {
  apiClient,
  type LimitsResponse,
  type SchemaResponse,
  SmartPredictApiError,
} from '../api';
import {
  type BatchProgressInfo,
  type BatchResult,
  type CsvValidationResult,
  type ParsedCsv,
  csvValidation,
  predictionsToCsv,
  processBatch,
  readCsvFile,
  sanitizeUploadedFilename,
} from '../batch';
import {
  ApiErrorBanner,
  ColdStartNotice,
  InfoBanner,
  MetricCard,
} from '../components/Metrics';

const PROB_BINS = [
  '[0.0, 0.1]',
  '(0.1, 0.2]',
  '(0.2, 0.3]',
  '(0.3, 0.4]',
  '(0.4, 0.5]',
  '(0.5, 0.6]',
  '(0.6, 0.7]',
  '(0.7, 0.8]',
  '(0.8, 0.9]',
  '(0.9, 1.0]',
];

export function BatchPredictionPage() {
  const [schema, setSchema] = useState<SchemaResponse | null>(null);
  const [limits, setLimits] = useState<LimitsResponse | null>(null);
  const [loadError, setLoadError] = useState<SmartPredictApiError | null>(null);
  const [reqOpen, setReqOpen] = useState(true);

  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [uploadedFileMeta, setUploadedFileMeta] = useState<{ name: string; size: number } | null>(
    null,
  );
  const [parsedCsv, setParsedCsv] = useState<ParsedCsv | null>(null);
  const [parseError, setParseError] = useState<string | null>(null);
  const [validation, setValidation] = useState<CsvValidationResult | null>(null);
  const [scoring, setScoring] = useState(false);
  const [progress, setProgress] = useState<BatchProgressInfo | null>(null);
  const [slowWait, setSlowWait] = useState(false);
  const [batchResult, setBatchResult] = useState<BatchResult | null>(null);
  const [resultFilter, setResultFilter] = useState<'all' | 'churn' | 'no_churn'>('all');
  const [idSearch, setIdSearch] = useState('');

  useEffect(() => {
    const controller = new AbortController();
    Promise.all([apiClient.schema(controller.signal), apiClient.limits(controller.signal)])
      .then(([sc, lm]) => {
        setSchema(sc);
        setLimits(lm);
      })
      .catch((err) => {
        if (err instanceof SmartPredictApiError && err.code === 'aborted') return;
        setLoadError(
          err instanceof SmartPredictApiError
            ? err
            : new SmartPredictApiError(null, 'unavailable', 'Failed to load schema or limits.'),
        );
      });
    return () => {
      controller.abort();
    };
  }, []);

  const clearUpload = () => {
    setUploadedFileMeta(null);
    setParseError(null);
    setParsedCsv(null);
    setValidation(null);
    setBatchResult(null);
    setProgress(null);
    setResultFilter('all');
    setIdSearch('');
    if (fileInputRef.current) {
      fileInputRef.current.value = '';
    }
  };

  const handleFileChange = async (e: ChangeEvent<HTMLInputElement>) => {
    const file = e.target.files?.[0];
    setParseError(null);
    setParsedCsv(null);
    setValidation(null);
    setBatchResult(null);
    setProgress(null);
    setResultFilter('all');
    setIdSearch('');
    if (!file || !schema) {
      setUploadedFileMeta(null);
      return;
    }

    setUploadedFileMeta({
      name: sanitizeUploadedFilename(file.name),
      size: file.size,
    });

    try {
      const parsed = await readCsvFile(file);
      setParsedCsv(parsed);
      setValidation(csvValidation(parsed, schema));
    } catch (err) {
      setParseError(
        err instanceof Error
          ? err.message
          : 'Could not parse the uploaded CSV. Use UTF-8 CSV with a header row.',
      );
    }
  };

  const filteredResults = useMemo(() => {
    if (!batchResult) return [];
    const q = idSearch.trim().toLowerCase();
    return batchResult.results.filter((row) => {
      if (resultFilter === 'churn' && row.label !== 1) return false;
      if (resultFilter === 'no_churn' && row.label !== 0) return false;
      if (q && !row.customer_id.toLowerCase().includes(q)) return false;
      return true;
    });
  }, [batchResult, resultFilter, idSearch]);

  if (loadError) {
    return (
      <div className="space-y-6">
        <h1 className="text-3xl font-bold tracking-tight">Batch Prediction</h1>
        <ApiErrorBanner error={loadError} />
      </div>
    );
  }

  if (!schema || !limits) {
    return (
      <div className="space-y-6">
        <h1 className="text-3xl font-bold tracking-tight">Batch Prediction</h1>
        <div className="text-sm text-[#A3A8B8]">Loading batch contract and limits…</div>
      </div>
    );
  }

  const handleScore = async () => {
    if (!parsedCsv || !limits.batch_enabled || scoring) return;
    setScoring(true);
    setProgress(null);
    setSlowWait(false);
    const timer = setTimeout(() => setSlowWait(true), 3_500);
    try {
      const res = await processBatch(parsedCsv.rows, {
        schema,
        maxBatchRecords: limits.max_batch_records,
        maxRequestBytes: limits.max_request_bytes,
        predictBatch: (recs) => apiClient.predictBatch(recs),
        onProgress: (info) => setProgress(info),
      });
      setBatchResult(res);
    } finally {
      clearTimeout(timer);
      setScoring(false);
      setSlowWait(false);
    }
  };

  const handleDownload = () => {
    if (!batchResult || batchResult.results.length === 0) return;
    const csvText = predictionsToCsv(batchResult.results);
    const blob = new Blob([csvText], { type: 'text/csv;charset=utf-8;' });
    const url = URL.createObjectURL(blob);
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.download = 'smartpredict_predictions.csv';
    document.body.appendChild(anchor);
    anchor.click();
    document.body.removeChild(anchor);
    URL.revokeObjectURL(url);
  };

  const churnCount = batchResult
    ? batchResult.results.filter((r) => r.label === 1).length
    : 0;
  const noChurnCount = batchResult
    ? batchResult.results.filter((r) => r.label === 0).length
    : 0;

  const probCounts = new Array<number>(10).fill(0);
  if (batchResult) {
    for (const row of batchResult.results) {
      if (typeof row.churn_probability === 'number') {
        const idx = Math.min(9, Math.max(0, Math.floor(row.churn_probability * 10)));
        probCounts[idx]++;
      }
    }
  }
  const maxBinCount = Math.max(1, ...probCounts);
  const maxLabelCount = Math.max(1, churnCount, noChurnCount);
  const isFallbackContract =
    schema.data_source === 'local_bundle_fallback' ||
    limits.data_source === 'local_bundle_fallback';

  return (
    <div className="space-y-6">
      <div>
        <h1 className="text-3xl font-bold tracking-tight">Batch Prediction</h1>
        <p className="mt-1 text-sm text-[#A3A8B8]">
          CSV → browser schema checks → sequential JSON chunks → Express proxy ·{' '}
          {isFallbackContract ? 'Contract: Local Bundle Fallback' : 'Contract: Production FastAPI'}
        </p>
        <p className="mt-3 text-sm leading-relaxed text-[#D0D4E0]">
          The backend accepts JSON only. The dashboard parses CSV, validates required columns, and
          splits records into sequential atomic chunks without automatic retries on prediction POSTs.
          Failed chunks are reported explicitly; no fabricated predictions are added.
        </p>
      </div>

      {/* CSV Requirements expander */}
      <div className="rounded-lg border border-[#2E303D] bg-[#262730]">
        <button
          type="button"
          aria-expanded={reqOpen}
          onClick={() => setReqOpen((v) => !v)}
          className="flex w-full items-center justify-between px-4 py-3 text-left text-sm font-semibold"
        >
          <span>CSV requirements</span>
          {reqOpen ? (
            <ChevronDown className="h-4 w-4" aria-hidden="true" />
          ) : (
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          )}
        </button>
        {reqOpen && (
          <div className="space-y-2 border-t border-[#3B3D4A] px-4 py-3 text-sm text-[#D0D4E0]">
            <p>
              <strong>Required columns:</strong>{' '}
              <code className="text-xs text-[#6EA1D4]">{schema.required_fields.join(', ')}</code>
            </p>
            <p>
              <strong>Identifier:</strong>{' '}
              <code className="text-xs text-[#6EA1D4]">{schema.id_column}</code> is preserved and
              sent when required.
            </p>
            <p>
              <strong>Optional target:</strong>{' '}
              <code className="text-xs text-[#6EA1D4]">{schema.target_column}</code> is not
              required; it is excluded from inference records.
            </p>
            <p>Unknown extra columns are ignored by the backend. Blank values are not silently removed.</p>
            <p className="text-xs tabular-nums text-[#A3A8B8]">
              Atomic backend limits: max {limits.max_batch_records} records/request; max{' '}
              {limits.max_request_bytes.toLocaleString('en-US')} body bytes; max 25 MiB / 50,000
              CSV rows in browser.
            </p>
          </div>
        )}
      </div>

      {/* File uploader */}
      <div className="rounded-lg border border-dashed border-[#4C78A8]/50 bg-[#262730]/70 p-6">
        <label className="flex cursor-pointer flex-col items-center justify-center gap-2 text-center">
          <Upload className="h-6 w-6 text-[#4C78A8]" aria-hidden="true" />
          <span className="text-sm font-medium text-[#FAFAFA]">Upload customer CSV</span>
          <span className="text-xs text-[#A3A8B8]">UTF-8 .csv with header row · max 25 MiB</span>
          <input
            ref={fileInputRef}
            type="file"
            accept=".csv,text/csv"
            onChange={handleFileChange}
            disabled={scoring}
            className="mt-2 block text-xs text-[#A3A8B8] file:mr-3 file:rounded file:border-0 file:bg-[#4C78A8] file:px-3 file:py-1.5 file:text-xs file:font-semibold file:text-white hover:file:bg-[#3F6792]"
          />
        </label>
        {uploadedFileMeta && (
          <div className="mt-4 flex flex-wrap items-center justify-between gap-2 border-t border-[#3B3D4A] pt-3 text-xs text-[#D0D4E0]">
            <span className="tabular-nums">
              Selected file: <strong className="font-mono">{uploadedFileMeta.name}</strong> (
              {(uploadedFileMeta.size / 1024).toFixed(1)} KiB)
            </span>
            <button
              type="button"
              onClick={clearUpload}
              disabled={scoring}
              className="inline-flex items-center gap-1 rounded border border-[#3B3D4A] bg-[#1A1C24] px-2.5 py-1 text-xs text-[#D0D4E0] hover:bg-[#31333F] disabled:opacity-50"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
              Clear file
            </button>
          </div>
        )}
      </div>

      {!parsedCsv && !parseError && (
        <InfoBanner>Upload a CSV to validate and score. No records are persisted by this page.</InfoBanner>
      )}

      {parseError && (
        <div
          role="alert"
          className="rounded-lg border border-red-500/40 bg-red-950/40 p-4 text-sm text-red-200"
        >
          {parseError}
        </div>
      )}

      {parsedCsv && parsedCsv.rows.length === 0 && (
        <div className="rounded-lg border border-amber-500/40 bg-amber-950/40 p-4 text-sm text-amber-200">
          The uploaded CSV has no data rows.
        </div>
      )}

      {parsedCsv && parsedCsv.rows.length > 0 && (
        <div className="space-y-4">
          <div className="max-w-xs">
            <MetricCard label="Total uploaded records" value={parsedCsv.rows.length} />
          </div>

          <div className="overflow-x-auto rounded-lg border border-[#2E303D] bg-[#262730]">
            <table className="min-w-full divide-y divide-[#3B3D4A] text-left text-xs">
              <thead className="bg-[#1A1C24] text-[#A3A8B8]">
                <tr>
                  {parsedCsv.columns.map((col) => (
                    <th key={col} className="whitespace-nowrap px-3 py-2 font-medium">
                      {col}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody className="divide-y divide-[#2E303D]">
                {parsedCsv.rows.slice(0, 10).map((row, idx) => (
                  <tr key={idx} className="hover:bg-[#31333F]/50">
                    {parsedCsv.columns.map((col) => (
                      <td key={col} className="whitespace-nowrap px-3 py-2 tabular-nums text-[#D0D4E0]">
                        {row[col]}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          {validation && validation.missingColumns.length > 0 && (
            <div
              role="alert"
              className="rounded-lg border border-red-500/40 bg-red-950/40 p-4 text-sm text-red-200"
            >
              Missing required columns: {validation.missingColumns.join(', ')}
            </div>
          )}

          {validation &&
            validation.missingColumns.length === 0 &&
            validation.issues.length > 0 && (
              <div
                role="alert"
                className="rounded-lg border border-amber-500/40 bg-amber-950/40 p-4 text-sm text-amber-200"
              >
                <div className="font-semibold">
                  {validation.issues.length} client-side issue(s) found; backend would reject invalid
                  chunks.
                </div>
                <ul className="mt-2 max-h-60 list-disc space-y-1 overflow-y-auto pl-5 text-xs">
                  {validation.issues.slice(0, 100).map((issue, idx) => (
                    <li key={idx}>{issue}</li>
                  ))}
                </ul>
                {validation.issues.length > 100 && (
                  <p className="mt-2 text-xs">... and {validation.issues.length - 100} more</p>
                )}
              </div>
            )}

          {validation && validation.issues.length === 0 && (
            <div className="flex flex-wrap items-center gap-4">
              {!limits.batch_enabled ? (
                <div
                  role="alert"
                  className="rounded-lg border border-red-500/40 bg-red-950/40 p-4 text-sm text-red-200"
                >
                  Batch processing is not enabled by GET /api/v1/limits.
                </div>
              ) : (
                <button
                  type="button"
                  onClick={handleScore}
                  disabled={scoring}
                  className="whitespace-nowrap rounded-md bg-[#4C78A8] px-5 py-2.5 text-sm font-semibold text-white transition-colors hover:bg-[#3F6792] disabled:opacity-50"
                >
                  {scoring ? 'Scoring sequential atomic chunks…' : 'Score CSV'}
                </button>
              )}
              {scoring && progress && (
                <span className="text-xs tabular-nums text-[#A3A8B8]">
                  Completed chunk {progress.completedChunks} of {progress.totalChunks} (
                  {progress.scoredRecords} / {progress.totalRecords} records scored)
                </span>
              )}
            </div>
          )}
        </div>
      )}

      <ColdStartNotice visible={scoring && slowWait} />

      {batchResult && (
        <div className="space-y-6 pt-2">
          <div className="grid grid-cols-2 gap-4 sm:grid-cols-3 lg:grid-cols-5">
            <MetricCard label="Total uploaded records" value={batchResult.totalRecords} />
            <MetricCard label="Successfully processed" value={batchResult.successfulRecords} />
            <MetricCard label="Failed records" value={batchResult.failedRecords} />
            <MetricCard label="Failed chunks" value={batchResult.failedChunks.length} />
            <MetricCard label="Churn / No Churn" value={`${churnCount} / ${noChurnCount}`} />
          </div>

          {batchResult.failedChunks.length > 0 ? (
            <div className="space-y-3">
              <div
                role="alert"
                className="rounded-lg border border-red-500/40 bg-red-950/40 p-4 text-sm text-red-200"
              >
                Some atomic chunks failed. Failed records have no fabricated predictions.
              </div>
              <div className="overflow-x-auto rounded-lg border border-[#2E303D] bg-[#262730]">
                <table className="min-w-full divide-y divide-[#3B3D4A] text-left text-xs">
                  <thead className="bg-[#1A1C24] text-[#A3A8B8]">
                    <tr>
                      <th className="px-3 py-2">chunk_index</th>
                      <th className="px-3 py-2">start_index</th>
                      <th className="px-3 py-2">n_records</th>
                      <th className="px-3 py-2">error_code</th>
                      <th className="px-3 py-2">message</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#2E303D]">
                    {batchResult.failedChunks.map((f) => (
                      <tr key={f.chunkIndex}>
                        <td className="px-3 py-2 tabular-nums">{f.chunkIndex}</td>
                        <td className="px-3 py-2 tabular-nums">{f.startIndex}</td>
                        <td className="px-3 py-2 tabular-nums">{f.nRecords}</td>
                        <td className="px-3 py-2 font-mono">{f.errorCode}</td>
                        <td className="px-3 py-2">{f.message}</td>
                      </tr>
                    ))}
                  </tbody>
                </table>
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-emerald-500/40 bg-emerald-950/35 p-4 text-sm text-emerald-200">
              All {batchResult.successfulRecords} records processed successfully in atomic chunks.
            </div>
          )}

          {batchResult.results.length > 0 ? (
            <div className="space-y-6">
              <div className="flex flex-wrap items-center justify-between gap-3">
                <div className="flex items-center gap-1 rounded-lg bg-[#1A1C24] p-1">
                  {[
                    { id: 'all', label: `All (${batchResult.results.length})` },
                    { id: 'churn', label: `Churn (${churnCount})` },
                    { id: 'no_churn', label: `No Churn (${noChurnCount})` },
                  ].map((tab) => (
                    <button
                      key={tab.id}
                      type="button"
                      onClick={() => setResultFilter(tab.id as 'all' | 'churn' | 'no_churn')}
                      className={`whitespace-nowrap rounded-md px-3 py-1.5 text-xs font-medium tabular-nums transition-colors ${
                        resultFilter === tab.id
                          ? 'bg-[#4C78A8] text-white'
                          : 'text-[#A3A8B8] hover:text-white'
                      }`}
                    >
                      {tab.label}
                    </button>
                  ))}
                </div>
                <div className="relative w-full sm:w-64">
                  <Search
                    className="pointer-events-none absolute left-2.5 top-2.5 h-3.5 w-3.5 text-[#A3A8B8]"
                    aria-hidden="true"
                  />
                  <input
                    type="search"
                    aria-label="Filter results by customer_id"
                    placeholder="Filter by customer_id…"
                    value={idSearch}
                    onChange={(e) => setIdSearch(e.target.value)}
                    className="w-full rounded-md border border-[#3B3D4A] bg-[#0E1117] py-1.5 pl-8 pr-3 text-xs text-[#FAFAFA] focus:border-[#4C78A8] focus:outline-none"
                  />
                </div>
              </div>

              <div className="max-h-96 overflow-auto rounded-lg border border-[#2E303D] bg-[#262730]">
                <table className="min-w-full divide-y divide-[#3B3D4A] text-left text-xs">
                  <thead className="sticky top-0 bg-[#1A1C24] text-[#A3A8B8]">
                    <tr>
                      <th className="px-3 py-2">customer_id</th>
                      <th className="px-3 py-2">input_index</th>
                      <th className="px-3 py-2">label</th>
                      <th className="px-3 py-2">prediction</th>
                      <th className="px-3 py-2">churn_probability</th>
                      <th className="px-3 py-2">decision_threshold</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#2E303D]">
                    {filteredResults.length === 0 ? (
                      <tr>
                        <td colSpan={6} className="px-3 py-6 text-center text-[#A3A8B8]">
                          No scored records match the current filter.
                        </td>
                      </tr>
                    ) : (
                      filteredResults.map((row) => (
                        <tr key={`${row.input_index}_${row.customer_id}`} className="hover:bg-[#31333F]/50">
                          <td className="px-3 py-2 font-mono">{row.customer_id}</td>
                          <td className="px-3 py-2 tabular-nums">{row.input_index}</td>
                          <td className="px-3 py-2 tabular-nums">{row.label}</td>
                          <td className="px-3 py-2">{row.prediction}</td>
                          <td className="px-3 py-2 font-mono tabular-nums">
                            {row.churn_probability !== null ? row.churn_probability.toFixed(6) : ''}
                          </td>
                          <td className="px-3 py-2 font-mono tabular-nums">
                            {row.decision_threshold}
                          </td>
                        </tr>
                      ))
                    )}
                  </tbody>
                </table>
              </div>

              {/* Distribution charts */}
              <div className="grid grid-cols-1 gap-6 lg:grid-cols-2">
                <div className="space-y-3 rounded-lg border border-[#2E303D] bg-[#262730] p-4">
                  <div className="text-sm font-semibold">Prediction counts</div>
                  <div className="space-y-2.5 text-xs">
                    {[
                      { label: 'No Churn', count: noChurnCount },
                      { label: 'Churn', count: churnCount },
                    ].map((item) => (
                      <div key={item.label} className="grid grid-cols-[80px_1fr_50px] items-center gap-3">
                        <span className="text-[#D0D4E0]">{item.label}</span>
                        <div className="h-5 overflow-hidden rounded bg-[#1A1C24]">
                          <div
                            className="h-full rounded bg-[#4C78A8]"
                            style={{ width: `${(item.count / maxLabelCount) * 100}%` }}
                          />
                        </div>
                        <span className="text-right font-mono tabular-nums">{item.count}</span>
                      </div>
                    ))}
                  </div>
                </div>

                <div className="space-y-3 rounded-lg border border-[#2E303D] bg-[#262730] p-4">
                  <div className="text-sm font-semibold">
                    Churn probability distribution for successful records only
                  </div>
                  <div className="space-y-1.5 text-xs">
                    {PROB_BINS.map((bin, idx) => (
                      <div key={bin} className="grid grid-cols-[85px_1fr_40px] items-center gap-2">
                        <span className="font-mono text-[#A3A8B8]">{bin}</span>
                        <div className="h-3.5 overflow-hidden rounded bg-[#1A1C24]">
                          <div
                            className="h-full rounded bg-[#4C78A8]"
                            style={{ width: `${(probCounts[idx] / maxBinCount) * 100}%` }}
                          />
                        </div>
                        <span className="text-right font-mono tabular-nums">{probCounts[idx]}</span>
                      </div>
                    ))}
                  </div>
                </div>
              </div>

              <div>
                <button
                  type="button"
                  onClick={handleDownload}
                  className="inline-flex items-center gap-2 whitespace-nowrap rounded-md border border-[#3B3D4A] bg-[#262730] px-4 py-2 text-sm font-medium text-[#FAFAFA] hover:bg-[#31333F]"
                >
                  <Download className="h-4 w-4 text-[#4C78A8]" aria-hidden="true" />
                  Download predictions CSV
                </button>
                <p className="mt-2 text-xs text-[#A3A8B8]">
                  Download contains identifiers and predictions only; no API keys, server paths, or
                  sensitive metadata.
                </p>
              </div>
            </div>
          ) : (
            <div className="rounded-lg border border-amber-500/40 bg-amber-950/40 p-4 text-sm text-amber-200">
              No successful predictions; nothing to download.
            </div>
          )}
        </div>
      )}
    </div>
  );
}
