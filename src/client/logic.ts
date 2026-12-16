import type { SchemaField, SchemaResponse } from './api';

export function isTargetField(field: SchemaField, schema: SchemaResponse): boolean {
  return field.data_type === 'target' || field.name === schema.target_column;
}

export function shouldRenderField(field: SchemaField, schema: SchemaResponse): boolean {
  if (isTargetField(field, schema)) return false;
  return Boolean(field.model_input) || Boolean(field.required);
}

export function formFields(schema: SchemaResponse): SchemaField[] {
  return schema.fields.filter((f) => shouldRenderField(f, schema));
}

export function fieldLabel(field: SchemaField): string {
  return field.required ? `${field.name} *` : field.name;
}

export function fieldHelp(field: SchemaField): string {
  const parts = [`Type: ${field.data_type}`];
  if (field.numeric_range) {
    parts.push(`inclusive range ${field.numeric_range.minimum}..${field.numeric_range.maximum}`);
  }
  if (field.allowed_values && field.allowed_values.length > 0) {
    parts.push(`allowed: ${field.allowed_values.join(', ')}`);
  }
  if (field.safe_default === null || field.safe_default === undefined) {
    parts.push('no safe default provided');
  } else {
    parts.push(`default: ${String(field.safe_default)}`);
  }
  if (!field.model_input) {
    parts.push('identifier, not a model feature');
  }
  return parts.join('; ');
}

export function isBlank(value: unknown): boolean {
  if (value === null || value === undefined) return true;
  if (typeof value === 'string') return value.trim() === '';
  if (typeof value === 'number') return Number.isNaN(value);
  return false;
}

function parseFiniteNumeric(value: unknown): number | null {
  if (isBlank(value) || typeof value === 'boolean') return null;
  const parsed = typeof value === 'number' ? value : Number(String(value).trim());
  return Number.isFinite(parsed) ? parsed : null;
}

export function validateFieldValue(field: SchemaField, value: unknown): string[] {
  if (field.required && isBlank(value)) {
    return [`${field.name} is required.`];
  }
  if (isBlank(value)) return [];

  if (field.data_type === 'numeric') {
    const parsed = parseFiniteNumeric(value);
    if (parsed === null) {
      return [`${field.name} must be a finite number.`];
    }
    if (field.numeric_range) {
      if (parsed < field.numeric_range.minimum) {
        return [`${field.name} must be >= ${field.numeric_range.minimum}.`];
      }
      if (parsed > field.numeric_range.maximum) {
        return [`${field.name} must be <= ${field.numeric_range.maximum}.`];
      }
    }
    if (field.allowed_values) {
      const ok = field.allowed_values.some((item) => {
        const num = Number(item);
        return Number.isFinite(num) ? parsed === num : String(parsed) === item;
      });
      if (!ok) {
        return [`${field.name} must be one of: ${field.allowed_values.join(', ')}.`];
      }
    }
  }

  if (field.data_type === 'categorical' && field.allowed_values) {
    const strVal = typeof value === 'boolean' ? (value ? '1' : '0') : String(value).trim();
    if (!field.allowed_values.includes(strVal)) {
      return [`${field.name} must be one of: ${field.allowed_values.join(', ')}.`];
    }
  }

  return [];
}

export function validateRecord(record: Record<string, unknown>, schema: SchemaResponse): string[] {
  const issues: string[] = [];
  const fieldMap = new Map(schema.fields.map((f) => [f.name, f]));
  for (const name of schema.required_fields) {
    if (!(name in record) || isBlank(record[name])) {
      issues.push(`${name} is required.`);
      continue;
    }
    const field = fieldMap.get(name);
    if (field) {
      issues.push(...validateFieldValue(field, record[name]));
    }
  }
  return issues;
}

export function missingRequiredColumns(columns: string[], schema: SchemaResponse): string[] {
  const present = new Set(columns.map((c) => c.trim()));
  return schema.required_fields.filter((name) => !present.has(name));
}

export function unavailable(value: unknown): string {
  if (value === null || value === undefined || value === '') return 'Unavailable';
  if (typeof value === 'boolean') return value ? 'True' : 'False';
  return String(value);
}

export function formatNumber(value: unknown, digits = 4): string {
  if (value === null || value === undefined || typeof value === 'boolean') return 'Unavailable';
  const num = Number(value);
  if (!Number.isFinite(num)) return 'Unavailable';
  if (Number.isInteger(num) && digits === 0) return num.toLocaleString('en-US');
  return num.toLocaleString('en-US', {
    minimumFractionDigits: digits,
    maximumFractionDigits: digits,
  });
}

export function formatThreshold(value: unknown): string {
  return formatNumber(value, 4);
}

export function modelLabel(label: number): string {
  return label === 1 ? 'Churn' : 'No Churn';
}

const PUBLIC_TOP_LEVEL = [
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
];

function looksLikePath(value: string): boolean {
  return (
    value.startsWith('/') ||
    value.startsWith('\\') ||
    value.startsWith('C:\\') ||
    value.startsWith('C:/') ||
    value.includes('\\') ||
    value.startsWith('/app/')
  );
}

function removeSensitive(value: unknown): unknown {
  if (Array.isArray(value)) return value.map((item) => removeSensitive(item));
  if (value !== null && typeof value === 'object') {
    const out: Record<string, unknown> = {};
    for (const [key, child] of Object.entries(value as Record<string, unknown>)) {
      const normalized = key.toLowerCase();
      if (['path', 'dir', 'root', 'file', 'secret', 'key'].some((part) => normalized.includes(part))) {
        continue;
      }
      if (typeof child === 'string' && (looksLikePath(child) || normalized === 'raw_path')) {
        continue;
      }
      out[key] = removeSensitive(child);
    }
    return out;
  }
  if (typeof value === 'string' && looksLikePath(value)) {
    return '[redacted]';
  }
  return value;
}

export function safeMetadata(metadata: Record<string, unknown>): Record<string, unknown> {
  const projected: Record<string, unknown> = {};
  for (const key of PUBLIC_TOP_LEVEL) {
    if (key in metadata) {
      projected[key] = metadata[key];
    }
  }
  const cleaned = removeSensitive(projected);
  return cleaned && typeof cleaned === 'object' && !Array.isArray(cleaned)
    ? (cleaned as Record<string, unknown>)
    : {};
}
