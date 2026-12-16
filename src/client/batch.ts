import type { PredictionResponse, SchemaResponse } from './api';
import { isTargetField, missingRequiredColumns, validateRecord } from './logic';

export interface Chunk {
  chunkIndex: number;
  startIndex: number;
  records: Array<Record<string, unknown>>;
  serializedRequestSize: number;
}

export interface ChunkFailure {
  chunkIndex: number;
  startIndex: number;
  nRecords: number;
  errorCode: string;
  message: string;
}

export interface PredictionRow {
  customer_id: string;
  input_index: number;
  label: number;
  prediction: 'Churn' | 'No Churn';
  churn_probability: number | null;
  decision_threshold: number;
}

export interface BatchResult {
  totalRecords: number;
  successfulRecords: number;
  failedRecords: number;
  failedChunks: ChunkFailure[];
  results: PredictionRow[];
}

export interface ParsedCsv {
  columns: string[];
  rows: Array<Record<string, string>>;
}

export interface CsvValidationResult {
  issues: string[];
  missingColumns: string[];
  nRows: number;
}

const MAX_CSV_BYTES = 25 * 1024 * 1024;
const MAX_CSV_ROWS = 50_000;
const ALLOWED_CSV_MIME_TYPES = new Set([
  '',
  'text/csv',
  'application/csv',
  'application/vnd.ms-excel',
  'text/plain',
]);
const textEncoder = new TextEncoder();

export function sanitizeUploadedFilename(filename: string): string {
  const base = filename.split(/[\\/]/).pop() || 'upload.csv';
  const cleaned = base.replace(/[^\w.\- ()]/g, '_').trim();
  return cleaned.slice(0, 120) || 'upload.csv';
}

export function validateCsvFileMeta(file: Pick<File, 'name' | 'size' | 'type'>): string | null {
  const safeName = sanitizeUploadedFilename(file.name).toLowerCase();
  if (!safeName.endsWith('.csv')) {
    return 'Only .csv files are accepted.';
  }
  const normalizedType = (file.type || '').toLowerCase().split(';')[0].trim();
  if (!ALLOWED_CSV_MIME_TYPES.has(normalizedType)) {
    return 'Unsupported file MIME type. Upload a standard UTF-8 CSV file.';
  }
  if (file.size === 0) {
    return 'The uploaded CSV file is empty.';
  }
  if (file.size > MAX_CSV_BYTES) {
    return 'CSV upload exceeds the 25 MiB size limit.';
  }
  return null;
}

function jsonSafe(value: unknown): unknown {
  if (value === null || value === undefined) return '';
  if (typeof value === 'boolean' || typeof value === 'string') return value;
  if (typeof value === 'number') return Number.isFinite(value) ? value : '';
  return String(value);
}

export function recordToJson(record: Record<string, unknown>): Record<string, unknown> {
  const out: Record<string, unknown> = {};
  for (const [k, v] of Object.entries(record)) {
    out[k] = jsonSafe(v);
  }
  return out;
}

function utf8Bytes(str: string): number {
  return textEncoder.encode(str).length;
}

function recordJsonBytes(record: Record<string, unknown>): number {
  return utf8Bytes(JSON.stringify(recordToJson(record)));
}

const REQUEST_PREFIX_BYTES = utf8Bytes('{"records":[');
const REQUEST_SUFFIX_BYTES = utf8Bytes(']}');
const EMPTY_REQUEST_BYTES = utf8Bytes('{"records":[]}');

function requestSize(recordBytesSum: number, nRecords: number): number {
  if (nRecords === 0) return EMPTY_REQUEST_BYTES;
  return REQUEST_PREFIX_BYTES + recordBytesSum + (nRecords - 1) + REQUEST_SUFFIX_BYTES;
}

export function makeChunks(
  records: Array<Record<string, unknown>>,
  maxBatchRecords: number,
  maxRequestBytes: number,
): Chunk[] {
  if (maxBatchRecords < 1) throw new Error('max_batch_records must be at least 1.');
  if (maxRequestBytes < 1) throw new Error('max_request_bytes must be at least 1.');

  const chunks: Chunk[] = [];
  let current: Array<Record<string, unknown>> = [];
  let currentStart = 0;
  let currentBytesSum = 0;

  const flush = (start: number, rows: Array<Record<string, unknown>>, bytesSum: number) => {
    if (rows.length > 0) {
      chunks.push({
        chunkIndex: chunks.length,
        startIndex: start,
        records: [...rows],
        serializedRequestSize: requestSize(bytesSum, rows.length),
      });
    }
  };

  for (let index = 0; index < records.length; index++) {
    const record = records[index];
    const recBytes = recordJsonBytes(record);
    if (requestSize(recBytes, 1) > maxRequestBytes) {
      throw new Error(
        `Record at input index ${index} exceeds max_request_bytes (${maxRequestBytes}); reduce its size.`,
      );
    }

    if (current.length > 0) {
      const candidateCount = current.length + 1;
      const candidateSum = currentBytesSum + recBytes;
      const candidateSize = requestSize(candidateSum, candidateCount);
      if (candidateCount > maxBatchRecords || candidateSize > maxRequestBytes) {
        flush(currentStart, current, currentBytesSum);
        current = [record];
        currentStart = index;
        currentBytesSum = recBytes;
        continue;
      }
      current.push(record);
      currentBytesSum = candidateSum;
    } else {
      current = [record];
      currentStart = index;
      currentBytesSum = recBytes;
    }
  }

  flush(currentStart, current, currentBytesSum);
  return chunks;
}

export function inferenceRecord(
  row: Record<string, unknown>,
  schema: SchemaResponse,
): Record<string, unknown> {
  const allowed = new Set(schema.fields.filter((f) => f.model_input).map((f) => f.name));
  if (schema.id_column) allowed.add(schema.id_column);

  const record: Record<string, unknown> = {};
  for (const field of schema.fields) {
    if (field.name === schema.target_column || isTargetField(field, schema)) continue;
    if (!allowed.has(field.name)) continue;
    record[field.name] = jsonSafe(row[field.name] ?? '');
  }
  return recordToJson(record);
}

export function prepareRecords(
  rows: Array<Record<string, unknown>>,
  schema: SchemaResponse,
): Array<Record<string, unknown>> {
  return rows.map((row) => inferenceRecord(row, schema));
}

function parseCsvLine(text: string): string[][] {
  const rows: string[][] = [];
  let row: string[] = [];
  let field = '';
  let inQuotes = false;

  for (let i = 0; i < text.length; i++) {
    const ch = text[i];
    if (inQuotes) {
      if (ch === '"') {
        if (text[i + 1] === '"') {
          field += '"';
          i++;
        } else {
          inQuotes = false;
        }
      } else {
        field += ch;
      }
    } else if (ch === '"') {
      inQuotes = true;
    } else if (ch === ',') {
      row.push(field);
      field = '';
    } else if (ch === '\r') {
      if (text[i + 1] === '\n') i++;
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else if (ch === '\n') {
      row.push(field);
      rows.push(row);
      row = [];
      field = '';
    } else {
      field += ch;
    }
  }

  if (inQuotes) {
    throw new Error('Unterminated quoted field in CSV.');
  }

  if (field.length > 0 || row.length > 0) {
    row.push(field);
    rows.push(row);
  }

  return rows;
}

function normalizeHeaderName(name: string): string {
  return name.trim().split(/\s+/).join(' ');
}

export async function readCsvFile(file: File): Promise<ParsedCsv> {
  const fileMetaError = validateCsvFileMeta(file);
  if (fileMetaError) {
    throw new Error(fileMetaError);
  }
  const buffer = await file.arrayBuffer();
  const decoder = new TextDecoder('utf-8', { fatal: true });
  let text = decoder.decode(buffer);
  if (text.charCodeAt(0) === 0xfeff) {
    text = text.slice(1);
  }
  const matrix = parseCsvLine(text);
  if (matrix.length === 0) {
    return { columns: [], rows: [] };
  }

  const header = matrix[0];
  const normalized = header.map((col) => normalizeHeaderName(col));
  if (new Set(normalized).size !== normalized.length) {
    throw new Error('CSV header contains duplicate columns after normalization.');
  }

  const rows: Array<Record<string, string>> = [];
  for (let r = 1; r < matrix.length; r++) {
    const cells = matrix[r];
    if (cells.length === 1 && cells[0] === '') continue;
    if (rows.length >= MAX_CSV_ROWS) {
      throw new Error(`CSV exceeds the browser maximum of ${MAX_CSV_ROWS.toLocaleString('en-US')} rows.`);
    }
    if (cells.length !== header.length) {
      throw new Error(`CSV row ${r + 1} has ${cells.length} column(s); expected ${header.length}.`);
    }
    const obj: Record<string, string> = {};
    for (let c = 0; c < header.length; c++) {
      obj[header[c]] = cells[c];
    }
    rows.push(obj);
  }

  return { columns: header, rows };
}

export function csvValidation(
  parsed: ParsedCsv,
  schema: SchemaResponse,
): CsvValidationResult {
  const missing = missingRequiredColumns(parsed.columns, schema);
  const issues: string[] = [];

  if (missing.length > 0) {
    issues.push(`Missing required columns: ${missing.join(', ')}`);
  } else {
    parsed.rows.forEach((row, idx) => {
      const rec = inferenceRecord(row, schema);
      for (const issue of validateRecord(rec, schema)) {
        issues.push(`row ${idx + 1}: ${issue}`);
      }
    });

    if (schema.id_column && parsed.columns.includes(schema.id_column)) {
      const counts = new Map<string, number>();
      for (const row of parsed.rows) {
        const id = String(row[schema.id_column] ?? '').trim();
        counts.set(id, (counts.get(id) ?? 0) + 1);
      }
      if ([...counts.values()].some((count) => count > 1)) {
        issues.push(`Duplicate customer identifiers in \`${schema.id_column}\` are rejected.`);
      }
    }
  }

  return {
    issues,
    missingColumns: missing,
    nRows: parsed.rows.length,
  };
}

export interface BatchProgressInfo {
  completedChunks: number;
  totalChunks: number;
  scoredRecords: number;
  totalRecords: number;
}

export async function processBatch(
  rawRows: Array<Record<string, unknown>>,
  opts: {
    schema: SchemaResponse;
    maxBatchRecords: number;
    maxRequestBytes: number;
    predictBatch: (records: Array<Record<string, unknown>>) => Promise<PredictionResponse>;
    onProgress?: (info: BatchProgressInfo) => void;
  },
): Promise<BatchResult> {
  const { schema, maxBatchRecords, maxRequestBytes, predictBatch, onProgress } = opts;
  const records = prepareRecords(rawRows, schema);
  const identifier = schema.id_column || 'customerID';
  const total = records.length;

  const ids = records.map((r) => String(r[identifier] ?? '').trim());
  if (new Set(ids).size !== ids.length) {
    return {
      totalRecords: total,
      successfulRecords: 0,
      failedRecords: total,
      failedChunks: [
        {
          chunkIndex: 0,
          startIndex: 0,
          nRecords: total,
          errorCode: 'duplicate_identifier',
          message: 'Duplicate customer identifiers are rejected before chunking.',
        },
      ],
      results: [],
    };
  }

  let chunks: Chunk[];
  try {
    chunks = makeChunks(records, maxBatchRecords, maxRequestBytes);
  } catch (err) {
    return {
      totalRecords: total,
      successfulRecords: 0,
      failedRecords: total,
      failedChunks: [
        {
          chunkIndex: 0,
          startIndex: 0,
          nRecords: total,
          errorCode: 'request_too_large',
          message: err instanceof Error ? err.message : 'Request exceeds max_request_bytes.',
        },
      ],
      results: [],
    };
  }

  const results: PredictionRow[] = [];
  const failedChunks: ChunkFailure[] = [];

  for (let i = 0; i < chunks.length; i++) {
    const chunk = chunks[i];
    const startLen = results.length;
    try {
      const response = await predictBatch(chunk.records);
      if (
        !Array.isArray(response.labels) ||
        response.labels.length !== chunk.records.length ||
        response.n_records !== chunk.records.length
      ) {
        throw new Error('Backend response does not match chunk length.');
      }
      if (response.probabilities && response.probabilities.length !== chunk.records.length) {
        throw new Error('Backend probability list does not match chunk length.');
      }

      for (let offset = 0; offset < chunk.records.length; offset++) {
        const label = Number(response.labels[offset]);
        const prob = response.probabilities ? Number(response.probabilities[offset]) : null;
        const customerId = String(chunk.records[offset][identifier] ?? '');
        results.push({
          customer_id: customerId,
          input_index: chunk.startIndex + offset,
          label,
          prediction: label === 1 ? 'Churn' : 'No Churn',
          churn_probability: prob,
          decision_threshold: response.threshold,
        });
      }
    } catch (err) {
      results.splice(startLen);
      const statusCode = (err as { statusCode?: number | null })?.statusCode;
      const code = (err as { code?: string })?.code || 'chunk_failed';
      const message = (err instanceof Error ? err.message : 'Chunk failed.').slice(0, 500);
      failedChunks.push({
        chunkIndex: chunk.chunkIndex,
        startIndex: chunk.startIndex,
        nRecords: chunk.records.length,
        errorCode: code,
        message,
      });

      const fatalAuthFailure =
        code === 'api_key_not_configured' || statusCode === 401 || statusCode === 403;
      if (fatalAuthFailure) {
        for (let rest = i + 1; rest < chunks.length; rest++) {
          const remainingChunk = chunks[rest];
          failedChunks.push({
            chunkIndex: remainingChunk.chunkIndex,
            startIndex: remainingChunk.startIndex,
            nRecords: remainingChunk.records.length,
            errorCode: code,
            message: 'Skipped after upstream authentication failure.',
          });
        }
        onProgress?.({
          completedChunks: chunks.length,
          totalChunks: chunks.length,
          scoredRecords: results.length,
          totalRecords: total,
        });
        break;
      }
    } finally {
      onProgress?.({
        completedChunks: i + 1,
        totalChunks: chunks.length,
        scoredRecords: results.length,
        totalRecords: total,
      });
    }
  }

  return {
    totalRecords: total,
    successfulRecords: results.length,
    failedRecords: total - results.length,
    failedChunks,
    results,
  };
}

function csvCell(value: unknown): string {
  if (value === null || value === undefined) return '';
  let text: string;
  if (typeof value === 'boolean') text = value ? '1' : '0';
  else if (typeof value === 'number') text = Number.isFinite(value) ? String(value) : '';
  else text = String(value);

  const trimmedLeft = text.replace(/^\s+/, '');
  if (['=', '+', '-', '@', '\t', '\r'].some((prefix) => trimmedLeft.startsWith(prefix))) {
    text = `'${text}`;
  }
  if (text.includes(',') || text.includes('"') || text.includes('\n')) {
    return `"${text.replace(/"/g, '""')}"`;
  }
  return text;
}

export function predictionsToCsv(results: PredictionRow[]): string {
  const header = [
    'customer_id',
    'input_index',
    'prediction',
    'churn_label',
    'churn_probability',
    'decision_threshold',
  ].join(',');

  const lines = results.map((row) =>
    [
      csvCell(row.customer_id),
      csvCell(row.input_index),
      csvCell(row.prediction),
      csvCell(row.label),
      csvCell(row.churn_probability),
      csvCell(row.decision_threshold),
    ].join(','),
  );

  return [header, ...lines].join('\n') + '\n';
}
