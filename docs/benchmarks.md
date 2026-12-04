# BondForge Benchmark Results

## Environment
- **OS**: Windows-11-10.0.26300-SP0
- **CPU**: AMD64 Family 25 Model 80 Stepping 0, AuthenticAMD (12 cores, AMD64)
- **Python**: 3.13.13
- **NumPy**: 2.3.0
- **Seed**: 20261204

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
