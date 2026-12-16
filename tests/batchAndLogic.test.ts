import assert from 'node:assert/strict';
import test from 'node:test';
import {
  csvValidation,
  makeChunks,
  predictionsToCsv,
  processBatch,
  sanitizeUploadedFilename,
  validateCsvFileMeta,
} from '../src/client/batch.js';
import { missingRequiredColumns, validateRecord } from '../src/client/logic.js';
import type { SchemaResponse } from '../src/server/types.js';

const MOCK_SCHEMA: SchemaResponse = {
  schema_version: '1.0',
  id_column: 'customerID',
  target_column: 'Churn',
  target_required: false,
  positive_label: 'Yes',
  negative_label: 'No',
  feature_names: ['tenure', 'Contract'],
  required_fields: ['customerID', 'tenure', 'Contract'],
  optional_fields: ['Churn'],
  extra_fields_ignored: true,
  fields: [
    {
      name: 'customerID',
      data_type: 'identifier',
      required: true,
      model_input: false,
      allowed_values: null,
      numeric_range: null,
      safe_default: null,
    },
    {
      name: 'tenure',
      data_type: 'numeric',
      required: true,
      model_input: true,
      allowed_values: null,
      numeric_range: { minimum: 0, maximum: 72 },
      safe_default: null,
    },
    {
      name: 'Contract',
      data_type: 'categorical',
      required: true,
      model_input: true,
      allowed_values: ['Month-to-month', 'One year', 'Two year'],
      numeric_range: null,
      safe_default: null,
    },
  ],
};

test('validateRecord catches missing required fields, out-of-range numbers, and invalid categories', () => {
  const issues = validateRecord(
    { customerID: 'C1', tenure: 120, Contract: 'Weekly' },
    MOCK_SCHEMA,
  );
  assert.equal(issues.length, 2);
  assert.ok(issues.some((i) => i.includes('<= 72')));
  assert.ok(issues.some((i) => i.includes('must be one of')));

  assert.deepEqual(
    validateRecord({ customerID: 'C1', tenure: 12, Contract: 'One year' }, MOCK_SCHEMA),
    [],
  );
});

test('csvValidation detects missing columns and duplicate customer IDs', () => {
  assert.deepEqual(missingRequiredColumns(['customerID', 'tenure'], MOCK_SCHEMA), ['Contract']);

  const dup = csvValidation(
    {
      columns: ['customerID', 'tenure', 'Contract'],
      rows: [
        { customerID: 'C1', tenure: '12', Contract: 'One year' },
        { customerID: 'C1', tenure: '24', Contract: 'Two year' },
      ],
    },
    MOCK_SCHEMA,
  );
  assert.ok(dup.issues.some((i) => i.includes('Duplicate customer identifiers')));
});

test('makeChunks respects maxBatchRecords and maxRequestBytes and processBatch reports partial failures and progress', async () => {
  const rows = [
    { customerID: 'C1', tenure: 5, Contract: 'Month-to-month' },
    { customerID: 'C2', tenure: 15, Contract: 'One year' },
    { customerID: 'C3', tenure: 40, Contract: 'Two year' },
  ];

  const chunks = makeChunks(rows, 2, 100_000);
  assert.equal(chunks.length, 2);
  assert.equal(chunks[0].records.length, 2);
  assert.equal(chunks[1].records.length, 1);

  let call = 0;
  const progressEvents: Array<{ completedChunks: number; totalChunks: number; scoredRecords: number }> = [];
  const result = await processBatch(rows, {
    schema: MOCK_SCHEMA,
    maxBatchRecords: 2,
    maxRequestBytes: 100_000,
    onProgress: (info) => {
      progressEvents.push({
        completedChunks: info.completedChunks,
        totalChunks: info.totalChunks,
        scoredRecords: info.scoredRecords,
      });
    },
    predictBatch: async (recs) => {
      call++;
      if (call === 2) {
        throw new Error('Upstream chunk 2 failed');
      }
      return {
        labels: recs.map(() => 1),
        probabilities: recs.map(() => 0.72),
        feature_names: ['tenure'],
        customer_ids: recs.map((r) => String(r.customerID)),
        n_records: recs.length,
        threshold: 0.46,
      };
    },
  });

  assert.equal(result.totalRecords, 3);
  assert.equal(result.successfulRecords, 2);
  assert.equal(result.failedRecords, 1);
  assert.equal(result.failedChunks.length, 1);
  assert.deepEqual(progressEvents, [
    { completedChunks: 1, totalChunks: 2, scoredRecords: 2 },
    { completedChunks: 2, totalChunks: 2, scoredRecords: 2 },
  ]);
});

test('predictionsToCsv sanitizes spreadsheet formula-injection prefixes', () => {
  const csv = predictionsToCsv([
    {
      customer_id: '=CMD|calc',
      input_index: 0,
      label: 1,
      prediction: 'Churn',
      churn_probability: 0.88,
      decision_threshold: 0.46,
    },
  ]);
  assert.ok(csv.includes("'=CMD|calc"));
});

test('validateCsvFileMeta and sanitizeUploadedFilename reject unsafe uploads and strip path traversal', () => {
  assert.equal(sanitizeUploadedFilename('C:\\fakepath\\..\\../customers<script>.csv'), 'customers_script_.csv');
  assert.ok(validateCsvFileMeta({ name: 'payload.html', size: 100, type: 'text/html' })?.includes('.csv'));
  assert.ok(validateCsvFileMeta({ name: 'bad.csv', size: 100, type: 'application/javascript' })?.includes('MIME'));
  assert.ok(validateCsvFileMeta({ name: 'empty.csv', size: 0, type: 'text/csv' })?.includes('empty'));
  assert.equal(validateCsvFileMeta({ name: 'customers.csv', size: 512, type: 'text/csv' }), null);
});

test('processBatch short-circuits remaining chunks on fatal auth error without fabricating results', async () => {
  const rows = [
    { customerID: 'C1', tenure: 5, Contract: 'Month-to-month' },
    { customerID: 'C2', tenure: 15, Contract: 'One year' },
    { customerID: 'C3', tenure: 40, Contract: 'Two year' },
  ];
  let calls = 0;
  const result = await processBatch(rows, {
    schema: MOCK_SCHEMA,
    maxBatchRecords: 1,
    maxRequestBytes: 100_000,
    predictBatch: async () => {
      calls++;
      const err = new Error('Server key missing') as Error & { code?: string; statusCode?: number };
      err.code = 'api_key_not_configured';
      err.statusCode = 503;
      throw err;
    },
  });

  assert.equal(calls, 1);
  assert.equal(result.successfulRecords, 0);
  assert.equal(result.failedRecords, 3);
  assert.equal(result.failedChunks.length, 3);
  assert.equal(result.results.length, 0);
});
