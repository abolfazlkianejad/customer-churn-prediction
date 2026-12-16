export type FieldDataType = 'numeric' | 'categorical' | 'identifier' | 'target';

export interface NumericRange {
  minimum: number;
  maximum: number;
}

export interface SchemaField {
  name: string;
  data_type: FieldDataType;
  required: boolean;
  model_input: boolean;
  allowed_values: string[] | null;
  numeric_range: NumericRange | null;
  safe_default: string | number | boolean | null;
}

export interface SchemaResponse {
  schema_version: '1.0';
  id_column: string;
  target_column: string;
  target_required: boolean;
  positive_label: string;
  negative_label: string;
  feature_names: string[];
  required_fields: string[];
  optional_fields: string[];
  fields: SchemaField[];
  extra_fields_ignored: boolean;
  data_source?: 'production_api' | 'local_bundle_fallback';
}

export interface LimitsResponse {
  max_batch_records: number;
  max_request_bytes: number;
  batch_enabled: boolean;
  supported_prediction_modes: Array<'single' | 'batch'>;
  data_source?: 'production_api' | 'local_bundle_fallback';
}

export interface HealthResponse {
  status: 'ok' | 'degraded';
  artifacts_ready: boolean;
  model_loaded: boolean;
  preprocessor_loaded: boolean;
  model_name: string;
}

export interface StatusResponse {
  service: 'smartpredict';
  checked_at: string;
}

export interface ModelInfoResponse {
  selected_model: string;
  feature_count: number;
  feature_names: string[];
  decision_threshold: number;
  metadata: Record<string, unknown>;
  data_source?: 'production_api' | 'local_bundle_fallback';
  fallback_reason?: string;
}

export interface PredictionResponse {
  labels: number[];
  probabilities: number[] | null;
  feature_names: string[];
  customer_ids: string[];
  n_records: number;
  threshold: number;
}

export type AuthVerificationStatus =
  | 'verified'
  | 'not_configured'
  | 'unauthorized'
  | 'forbidden'
  | 'unverified_upstream_error';

export interface ApiDiagnosticsResponse {
  upstream_base_url: string;
  api_prefix: string;
  checked_at: string;
  api_available: boolean;
  connection_status:
    | 'connected'
    | 'timeout'
    | 'connection_error'
    | 'rate_limited'
    | 'server_error'
    | 'invalid_response';
  liveness_status_code: number | null;
  liveness_latency_ms: number | null;
  liveness_error: { code: string; message: string } | null;
  auth_configured: boolean;
  auth_status: AuthVerificationStatus;
  auth_status_code: number | null;
  auth_latency_ms: number | null;
  auth_error: { code: string; message: string } | null;
  readiness: HealthResponse | null;
  limits: LimitsResponse | null;
  last_successful_check: string | null;
  cold_start_suspected: boolean;
}

export interface ErrorDetail {
  code: string;
  message: string;
  retry_after_seconds?: number;
  errors?: Array<Record<string, unknown>> | null;
}

export interface ErrorResponse {
  detail: ErrorDetail;
}
