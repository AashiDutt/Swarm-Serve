# HAMi: two workers on one GPU

One quiet user on worker B. In 'beside', 24 users keep worker A busy.

| Setup | Quiet user | TTFT p50 s | TTFT p95 s | Gap p50 s | Gap p99 s | Answers | Errors | Busy worker, output tokens/s |
|---|---|---|---|---|---|---|---|---|
| H1 k3s, no limits | alone | 0.159 | 0.179 | 0.016 | 0.018 | 12 | 0 |  |
| H1 k3s, no limits | beside | 0.314 | 0.326 | 0.036 | 0.039 | 12 | 0 | 240 |
| H3 Memory limit and 50/50 compute | alone | 0.167 | 0.737 | 0.016 | 0.020 | 11 | 0 |  |
| H3 Memory limit and 50/50 compute | beside | 0.309 | 0.343 | 0.036 | 0.040 | 11 | 0 | 240 |
| H2 Memory limit | alone | 0.163 | 0.177 | 0.016 | 0.018 | 12 | 0 |  |
| H2 Memory limit | beside | 0.313 | 0.342 | 0.036 | 0.039 | 12 | 0 | 240 |
| H3 Memory limit and 50/50 compute | alone | 0.181 | 0.745 | 0.016 | 0.019 | 11 | 0 |  |
| H3 Memory limit and 50/50 compute | beside | 0.310 | 0.342 | 0.036 | 0.040 | 12 | 0 | 235 |
| H1 k3s, no limits | alone | 0.161 | 0.177 | 0.016 | 0.017 | 11 | 0 |  |
| H1 k3s, no limits | beside | 0.307 | 0.336 | 0.036 | 0.039 | 11 | 0 | 238 |

| Setup | What worker A sees | What worker B sees |
|---|---|---|
| H1 | 46068 MiB | 46068 MiB |
| H3 | 20610 MiB; CUDA_DEVICE_MEMORY_LIMIT_0=20610m CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/3d8ecd31-1757-492c-af44-4f7e5fb0a469.cache CUDA_DEVICE_SM_LIMIT=50 GPU_CORE_UTILIZATION_POLICY=force | 20610 MiB; CUDA_DEVICE_MEMORY_LIMIT_0=20610m CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/f1be21d2-a45f-450d-a90f-6a31a770e164.cache CUDA_DEVICE_SM_LIMIT=50 GPU_CORE_UTILIZATION_POLICY=force |
| H2 | 20610 MiB; CUDA_DEVICE_MEMORY_LIMIT_0=20610m CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/4994e224-0e6d-45b5-9699-1212d47d77d7.cache CUDA_DEVICE_SM_LIMIT=0 | 20610 MiB; CUDA_DEVICE_MEMORY_LIMIT_0=20610m CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/fe31e281-1798-4287-bccf-129528cef0da.cache CUDA_DEVICE_SM_LIMIT=0 |
| H3 | 20610 MiB; CUDA_DEVICE_MEMORY_LIMIT_0=20610m CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/efce1368-b1f3-4cb0-b158-1e9f606512d8.cache CUDA_DEVICE_SM_LIMIT=50 GPU_CORE_UTILIZATION_POLICY=force | 20610 MiB; CUDA_DEVICE_MEMORY_LIMIT_0=20610m CUDA_DEVICE_MEMORY_SHARED_CACHE=/usr/local/vgpu/4226f24f-39a9-4f78-bd5f-16e1c6f947ba.cache CUDA_DEVICE_SM_LIMIT=50 GPU_CORE_UTILIZATION_POLICY=force |
| H1 | 46068 MiB | 46068 MiB |
