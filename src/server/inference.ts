import type { DatasetSpec } from './artifacts.js';

export class ValidationException extends Error {
  readonly code: string;
  constructor(message: string, code = 'validation_failed') {
    super(message);
    this.code = code;
  }
}

function isBlank(value: unknown): boolean {
  if (value === null || value === undefined) return true;
  if (typeof value === 'string') return value.trim() === '';
  if (typeof value === 'number') return Number.isNaN(value);
  return false;
}

function parseNumeric(value: unknown): number | null {
  if (typeof value === 'boolean') return null;
  if (typeof value === 'number') {
    return Number.isFinite(value) ? value : null;
  }
  if (typeof value === 'string') {
    const trimmed = value.trim();
    if (!trimmed) return null;
    const parsed = Number(trimmed);
    return Number.isFinite(parsed) ? parsed : null;
  }
  return null;
}

/**
 * Validates raw inference payloads against the locked dataset schema contract
 * without duplicating or fabricating ML model scoring logic in Node.js.
 */
export function validateInferenceRecords(
  records: Array<Record<string, unknown>>,
  spec: DatasetSpec,
): void {
  if (!Array.isArray(records) || records.length === 0) {
    throw new ValidationException('Inference records failed validation: Dataset contains no rows.');
  }

  const requiredCols = spec.expected_columns.filter((col) => col !== spec.target_column);
  const seenIds = new Set<string>();

  for (let i = 0; i < records.length; i++) {
    const row = records[i];
    if (!row || typeof row !== 'object' || Array.isArray(row)) {
      throw new ValidationException(
        `Inference records failed validation: Row ${i + 1} must be a JSON object.`,
      );
    }

    const missingCols = requiredCols.filter((col) => !(col in row));
    if (missingCols.length > 0) {
      throw new ValidationException(
        `Inference records failed validation: Dataset validation failed with 1 error(s): MISSING_COLUMNS (${missingCols.sort().join(', ')})`,
      );
    }

    const rawId = row[spec.id_column];
    if (isBlank(rawId)) {
      throw new ValidationException(
        `Inference records failed validation: Dataset validation failed with 1 error(s): MISSING_VALUES (${spec.id_column})`,
      );
    }
    const customerId = String(rawId).trim();
    if (seenIds.has(customerId)) {
      throw new ValidationException(
        `Inference records failed validation: Dataset validation failed with 1 error(s): DUPLICATE_ID (${customerId})`,
      );
    }
    seenIds.add(customerId);

    for (const numCol of spec.numeric_columns) {
      const rawVal = row[numCol];
      if (isBlank(rawVal)) {
        if (numCol === 'TotalCharges') {
          continue;
        }
        throw new ValidationException(
          `Inference records failed validation: Dataset validation failed with 1 error(s): MISSING_VALUES (${numCol})`,
        );
      }
      const parsed = parseNumeric(rawVal);
      if (parsed === null) {
        throw new ValidationException(
          `Inference records failed validation: Dataset validation failed with 1 error(s): INVALID_NUMERIC (${numCol})`,
        );
      }
      if (numCol in spec.numeric_ranges) {
        const [minVal, maxVal] = spec.numeric_ranges[numCol];
        if (parsed < minVal || parsed > maxVal) {
          throw new ValidationException(
            `Inference records failed validation: Dataset validation failed with 1 error(s): NUMERIC_OUT_OF_RANGE (${numCol})`,
          );
        }
      }
      if (numCol in spec.allowed_categories) {
        const allowed = spec.allowed_categories[numCol];
        const matches = allowed.some((item) => Number(item) === parsed || item === String(parsed));
        if (!matches) {
          throw new ValidationException(
            `Inference records failed validation: Dataset validation failed with 1 error(s): UNEXPECTED_CATEGORY (${numCol})`,
          );
        }
      }
    }

    for (const catCol of spec.categorical_columns) {
      const rawVal = row[catCol];
      if (isBlank(rawVal)) {
        throw new ValidationException(
          `Inference records failed validation: Dataset validation failed with 1 error(s): MISSING_VALUES (${catCol})`,
        );
      }
      const strVal = typeof rawVal === 'boolean' ? (rawVal ? '1' : '0') : String(rawVal).trim();
      const allowed = spec.allowed_categories[catCol];
      if (allowed && !allowed.includes(strVal)) {
        throw new ValidationException(
          `Inference records failed validation: Dataset validation failed with 1 error(s): UNEXPECTED_CATEGORY (${catCol})`,
        );
      }
    }
  }
}
