# BondForge Benchmark Results

## Environment
- **Execution Target**: host (Windows 11; container quick check runs under `python:3.12.13-slim`)
- **OS**: Windows-11-10.0.26300-SP0
- **CPU**: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (12 cores, AMD64)
- **Harness Threads**: 1 (single-process sequential benchmark harness; OpenBLAS defaults apply to NumPy)
- **Python**: 3.13.13
- **NumPy**: 2.3.0
- **Seed**: 20261204

## Generator & Metric Assumptions
- **Templates**: 100 distinct term sheets cycled across batch sizes (64 for single-bond latency; 1,000 samples in `full` mode)
- **Parameter Ranges**: `face_value=1000`, `coupon_rate` in `[0.04, 0.09]`, `frequencies` in `{1, 2, 4, 12}`, `day_counts` in `{ACT/ACT ICMA, 30/360 US, ACT/365F, ACT/360, 30E/360}`, `maturity` `2–9` years (`issue_date` in `2024-01-15..2024-04-13`), `unadjusted` / `weekend`, settlement `90–269` days post-issue
- **Yield Ranges**: `[0.01, 0.12]` (single-bond); `[0.02, 0.0999]` (batch)
- **Definitions**: `Cold E2E` = `clear_fast_caches()` + `price_batch_from_yield`; `Warm E2E` = warm-cache `price_batch_from_yield`; `Reprice` = pre-built 50k-row `PreparedBatch.price`; `Ref` = sequential `Decimal` `price_from_yield` on the same 1,000 bonds

## Single-Bond Latency (microseconds)

| Engine | p50 (us) | p95 (us) | p99 (us) |
| --- | ---: | ---: | ---: |
| reference_decimal | 877.95 | 5351.1 | 5547.26 |
| fast_cached_batch1 | 68.8 | 117.83 | 149.01 |
| fast_prepared_reprice | 38.4 | 46.41 | 67.82 |

## Batch Throughput & Memory

| Bonds | Warm E2E (s) | Warm E2E (bonds/s) | Reprice (s) | Reprice (bonds/s) | Peak Mem (MB) | Ref Speedup |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1,000 | 0.004959 | 201,649.5 | 0.001344 | 743,826.2 | 6.25 | 282.6x (reprice 1042.3x) |
| 100,000 | 0.488378 | 204,759.6 | 0.142652 | 701,008.6 | 172.99 | - |
| 1,000,000 | 4.886634 | 204,639.8 | 1.375617 | 726,946.5 | 221.07 | - |
