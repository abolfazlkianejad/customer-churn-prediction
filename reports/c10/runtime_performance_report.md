# C10 Runtime and Performance Verification

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 (10.0.26300), development machine |
| Python | 3.13.4 (project `.venv`) |
| Processor | Intel64 Family 6 Model 154 Stepping 3, GenuineIntel |
| scikit-learn | 1.9.1 |
| XGBoost | 3.1.2 |
| pandas / NumPy | 2.3.0 / 2.3.5 |
| Repetitions | 200 single-row calls, 50 batch calls; 10 warm-up calls |
| Input | First 64 raw rows of the supplied dataset (no labels used) |

These are **local development benchmarks, not production benchmarks**. They measure this Windows machine only.

## Bundle facts

| Item | Production | C6 candidate |
|---|---:|---:|
| Bundle directory size | 802,998 B | 300,233 B |
| `best_model.joblib` | 307,876 B | 286,191 B |
| `preprocessing_pipeline.joblib` | 7,469 B | 9,444 B |
| Feature count | 45 | 66 |
| Selected model | xgboost | c6_candidate |

## Latency (median / P95, milliseconds)

| Measurement | Production | C6 candidate |
|---|---:|---:|
| Bundle load (warm, 5 runs, median) | 42.9 | 39.8 |
| Preprocess single row | 5.56 / 8.28 | 15.25 / 17.19 |
| Model predict single row | 0.60 / 0.90 | 0.62 / 0.80 |
| End-to-end single row | 6.20 / 9.04 | 15.99 / 18.58 |
| Preprocess 64 rows | 5.58 / 5.96 | 16.00 / 17.28 |
| Model predict 64 rows | 0.72 / 0.82 | 0.85 / 1.01 |

First load of the production bundle in a fresh process was 0.159 s (disk-cache cold), later loads ~0.040 s.

## Cold start

Fresh Python process, imports plus validated production-bundle load: **3.704 s, 3.442 s, 3.541 s** (three runs). This is dominated by importing FastAPI/scikit-learn/XGBoost, not by the model. Not a Render benchmark.

## Memory

`tracemalloc` Python-heap attributable to loading the production bundle: **1.31 MB current, 1.87 MB peak**. This excludes native XGBoost allocations. **Total process memory: NOT VERIFIED** - no reliable local measurement was available (`psutil` is not installed and the ctypes working-set probe returned no data). No package was installed for this.

## Interpretation

- Both bundles are small and fast; predictions are sub-millisecond and end-to-end requests are milliseconds.
- The C6 candidate's preprocessing is ~2.7x slower per row (15.25 ms vs 5.56 ms) because it engineers 66 features. In absolute terms this is a few milliseconds and does not establish a meaningful operational difference.
- The C6 bundle loads slightly faster and is smaller, but the production bundle's warm load is already ~43 ms.
- No claim of production performance or of one model being operationally superior is made from these local samples.
