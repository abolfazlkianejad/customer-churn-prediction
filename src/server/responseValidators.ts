import type {
  HealthResponse,
  LimitsResponse,
  ModelInfoResponse,
  PredictionResponse,
  SchemaResponse,
  StatusResponse,
} from './types.js';

function isPlainObject(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === 'object' && !Array.isArray(value);
}

export function validateLiveResponse(payload: unknown): payload is { status: string } {
  return isPlainObject(payload) && typeof payload.status === 'string';
}

export function validateHealthResponse(payload: unknown): payload is HealthResponse {
  if (!isPlainObject(payload)) return false;
  return (
    (payload.status === 'ok' || payload.status === 'degraded') &&
    typeof payload.artifacts_ready === 'boolean' &&
    typeof payload.model_loaded === 'boolean' &&
    typeof payload.preprocessor_loaded === 'boolean' &&
    typeof payload.model_name === 'string'
  );
}

export function validateStatusResponse(payload: unknown): payload is StatusResponse {
  if (!isPlainObject(payload)) return false;
  return typeof payload.service === 'string' && typeof payload.checked_at === 'string';
}

export function validateSchemaResponse(payload: unknown): payload is SchemaResponse {
  if (!isPlainObject(payload)) return false;
  return (
    typeof payload.id_column === 'string' &&
    typeof payload.target_column === 'string' &&
    Array.isArray(payload.feature_names) &&
    Array.isArray(payload.required_fields) &&
    Array.isArray(payload.fields)
  );
}

export function validateLimitsResponse(payload: unknown): payload is LimitsResponse {
  if (!isPlainObject(payload)) return false;
  return (
    typeof payload.max_batch_records === 'number' &&
    Number.isFinite(payload.max_batch_records) &&
    payload.max_batch_records >= 0 &&
    typeof payload.max_request_bytes === 'number' &&
    Number.isFinite(payload.max_request_bytes) &&
    payload.max_request_bytes > 0 &&
    typeof payload.batch_enabled === 'boolean' &&
    Array.isArray(payload.supported_prediction_modes)
  );
}

export function validateModelInfoResponse(payload: unknown): payload is ModelInfoResponse {
  if (!isPlainObject(payload)) return false;
  return (
    typeof payload.selected_model === 'string' &&
    typeof payload.feature_count === 'number' &&
    Number.isInteger(payload.feature_count) &&
    payload.feature_count > 0 &&
    Array.isArray(payload.feature_names) &&
    payload.feature_names.every((n) => typeof n === 'string') &&
    payload.feature_names.length === payload.feature_count &&
    typeof payload.decision_threshold === 'number' &&
    Number.isFinite(payload.decision_threshold) &&
    payload.decision_threshold > 0 &&
    payload.decision_threshold < 1 &&
    isPlainObject(payload.metadata)
  );
}

export function validatePredictionResponse(payload: unknown): payload is PredictionResponse {
  if (!isPlainObject(payload)) return false;
  if (
    typeof payload.n_records !== 'number' ||
    !Number.isInteger(payload.n_records) ||
    payload.n_records < 1
  ) {
    return false;
  }
  if (
    typeof payload.threshold !== 'number' ||
    !Number.isFinite(payload.threshold) ||
    payload.threshold <= 0 ||
    payload.threshold >= 1
  ) {
    return false;
  }
  if (
    !Array.isArray(payload.labels) ||
    payload.labels.length !== payload.n_records ||
    !payload.labels.every((v) => v === 0 || v === 1)
  ) {
    return false;
  }
  if (
    payload.probabilities !== null &&
    payload.probabilities !== undefined &&
    (!Array.isArray(payload.probabilities) ||
      payload.probabilities.length !== payload.n_records ||
      !payload.probabilities.every((v) => typeof v === 'number' && Number.isFinite(v) && v >= 0 && v <= 1))
  ) {
    return false;
  }
  if (
    !Array.isArray(payload.customer_ids) ||
    payload.customer_ids.length !== payload.n_records ||
    !payload.customer_ids.every((id) => typeof id === 'string')
  ) {
    return false;
  }
  return Array.isArray(payload.feature_names) && payload.feature_names.every((f) => typeof f === 'string');
}
