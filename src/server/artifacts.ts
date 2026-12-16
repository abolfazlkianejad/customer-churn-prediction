import fs from 'node:fs';
import path from 'node:path';
import { load as loadYaml } from 'js-yaml';
import type { ServerSettings } from './config.js';
import type { FieldDataType, SchemaField, SchemaResponse } from './types.js';

export interface DatasetSpec {
  name: string;
  target_column: string;
  positive_label: string;
  negative_label: string;
  id_column: string;
  expected_columns: string[];
  numeric_columns: string[];
  categorical_columns: string[];
  numeric_ranges: Record<string, [number, number]>;
  allowed_categories: Record<string, string[]>;
}

export interface LoadedArtifacts {
  spec: DatasetSpec;
  selectedModel: string;
  threshold: number;
  featureNames: string[];
  metadata: Record<string, unknown>;
  finalTestReport: Record<string, unknown> | null;
  modelComparison: Record<string, unknown> | null;
}

const PUBLIC_METADATA_SECTIONS = new Set([
  'schema_version',
  'artifact_bundle_schema_version',
  'experiment',
  'model',
  'selection',
  'dataset',
  'data_sizes',
  'features',
  'final_test',
  'decision_threshold',
  'generalization',
  'trained_at',
  'software_versions',
  'runtime_contract',
]);

const PUBLIC_DATASET_FIELDS = new Set([
  'name',
  'fingerprint_sha256',
  'dimensions',
  'target_column',
  'positive_label',
  'negative_label',
]);

const PATH_KEY_PARTS = ['path', 'dir', 'root', 'file'];

function redactPath(value: string): string {
  if (/^[A-Za-z]:[\\/]/.test(value) || value.startsWith('/') || value.startsWith('\\') || value.includes('\\')) {
    const parts = value.replace(/[\\/]+$/, '').split(/[\\/]+/).filter(Boolean);
    return parts.length > 0 ? parts[parts.length - 1] : '[redacted]';
  }
  return value;
}

function sanitizeMetadata(value: unknown): unknown {
  if (Array.isArray(value)) {
    return value.map((item) => sanitizeMetadata(item));
  }
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(value as Record<string, unknown>)) {
      const lower = k.toLowerCase();
      if (PATH_KEY_PARTS.some((part) => lower.includes(part)) && typeof v === 'string') {
        out[k] = redactPath(v);
      } else {
        out[k] = sanitizeMetadata(v);
      }
    }
    return out;
  }
  if (typeof value === 'string') {
    return redactPath(value);
  }
  return value;
}

export function projectPublicMetadata(metadata: Record<string, unknown>): Record<string, unknown> {
  const projected: Record<string, unknown> = {};
  for (const [key, val] of Object.entries(metadata)) {
    if (PUBLIC_METADATA_SECTIONS.has(key)) {
      projected[key] = val;
    }
  }
  if (projected.dataset && typeof projected.dataset === 'object' && !Array.isArray(projected.dataset)) {
    const ds: Record<string, unknown> = {};
    for (const [k, v] of Object.entries(projected.dataset as Record<string, unknown>)) {
      if (PUBLIC_DATASET_FIELDS.has(k)) {
        ds[k] = v;
      }
    }
    projected.dataset = ds;
  }
  const sanitized = sanitizeMetadata(projected);
  return sanitized && typeof sanitized === 'object' && !Array.isArray(sanitized)
    ? (sanitized as Record<string, unknown>)
    : {};
}

export function loadArtifacts(settings: ServerSettings): LoadedArtifacts {
  const dataYamlPath = path.resolve(settings.configsDir, 'data.yaml');
  const metadataPath = path.resolve(settings.modelsDir, 'model_metadata.json');
  const finalReportPath = path.resolve(settings.reportsDir, 'final_test_report.json');
  const comparisonPath = path.resolve(settings.reportsDir, 'model_comparison.json');

  const rawYaml = loadYaml(fs.readFileSync(dataYamlPath, 'utf-8')) as Record<string, unknown>;
  const datasetCfg = (rawYaml.dataset || {}) as Record<string, unknown>;
  const identityCfg = (rawYaml.identity || {}) as Record<string, unknown>;
  const colTypesCfg = (rawYaml.column_types || {}) as Record<string, unknown>;
  const validationCfg = (rawYaml.validation || {}) as Record<string, unknown>;

  const rawRanges = (validationCfg.numeric_ranges || {}) as Record<string, [number, number]>;
  const rawCats = (validationCfg.allowed_categories || {}) as Record<string, Array<string | number>>;
  const allowedCategories: Record<string, string[]> = {};
  for (const [col, values] of Object.entries(rawCats)) {
    allowedCategories[col] = values.map((v) => String(v));
  }

  const spec: DatasetSpec = {
    name: String(datasetCfg.name || 'ibm_telco_customer_churn'),
    target_column: String(datasetCfg.target_column || 'Churn'),
    positive_label: String(datasetCfg.positive_label || 'Yes'),
    negative_label: String(datasetCfg.negative_label || 'No'),
    id_column: String(identityCfg.id_column || 'customerID'),
    expected_columns: (rawYaml.expected_columns as string[]) || [],
    numeric_columns: (colTypesCfg.numeric as string[]) || [],
    categorical_columns: (colTypesCfg.categorical as string[]) || [],
    numeric_ranges: rawRanges,
    allowed_categories: allowedCategories,
  };

  const metadata = JSON.parse(fs.readFileSync(metadataPath, 'utf-8')) as Record<string, unknown>;
  const modelSection = (metadata.model || {}) as Record<string, unknown>;
  const featuresSection = (metadata.features || {}) as Record<string, unknown>;
  const finalTestSection = (metadata.final_test || {}) as Record<string, unknown>;

  const selectedModel = String(modelSection.selected || 'xgboost');
  const thresholdRaw = finalTestSection.decision_threshold ?? metadata.decision_threshold ?? 0.46;
  const threshold = typeof thresholdRaw === 'number' ? thresholdRaw : 0.46;
  const featureNames = Array.isArray(featuresSection.names)
    ? featuresSection.names.map((n) => String(n))
    : [];

  let finalTestReport: Record<string, unknown> | null = null;
  if (fs.existsSync(finalReportPath)) {
    finalTestReport = JSON.parse(fs.readFileSync(finalReportPath, 'utf-8')) as Record<string, unknown>;
  }
  let modelComparison: Record<string, unknown> | null = null;
  if (fs.existsSync(comparisonPath)) {
    modelComparison = JSON.parse(fs.readFileSync(comparisonPath, 'utf-8')) as Record<string, unknown>;
  }

  return {
    spec,
    selectedModel,
    threshold,
    featureNames,
    metadata,
    finalTestReport,
    modelComparison,
  };
}

export function buildSchemaResponse(spec: DatasetSpec): SchemaResponse {
  const numericSet = new Set(spec.numeric_columns);
  const categoricalSet = new Set(spec.categorical_columns);

  const declaredType = (name: string): FieldDataType => {
    if (name === spec.id_column) return 'identifier';
    if (name === spec.target_column) return 'target';
    if (numericSet.has(name)) return 'numeric';
    if (categoricalSet.has(name)) return 'categorical';
    return 'categorical';
  };

  const fields: SchemaField[] = spec.expected_columns.map((name) => {
    const dataType = declaredType(name);
    let allowedValues: string[] | null = null;
    if (name === spec.target_column) {
      allowedValues = [spec.positive_label, spec.negative_label];
    } else if (name in spec.allowed_categories) {
      allowedValues = [...spec.allowed_categories[name]];
    }

    let numericRange: { minimum: number; maximum: number } | null = null;
    if (name in spec.numeric_ranges) {
      const [minimum, maximum] = spec.numeric_ranges[name];
      numericRange = { minimum, maximum };
    }

    return {
      name,
      data_type: dataType,
      required: name !== spec.target_column,
      model_input: dataType === 'numeric' || dataType === 'categorical',
      allowed_values: allowedValues,
      numeric_range: numericRange,
      safe_default: null,
    };
  });

  const requiredFields = spec.expected_columns.filter((name) => name !== spec.target_column);
  const featureNames = spec.expected_columns.filter((name) => numericSet.has(name) || categoricalSet.has(name));

  return {
    schema_version: '1.0',
    id_column: spec.id_column,
    target_column: spec.target_column,
    target_required: false,
    positive_label: spec.positive_label,
    negative_label: spec.negative_label,
    feature_names: featureNames,
    required_fields: requiredFields,
    optional_fields: [spec.target_column],
    fields,
    extra_fields_ignored: true,
  };
}
