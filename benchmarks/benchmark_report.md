### 1. Whole-Brain Sparse LIF Inference Latency (`dt = 0.1 ms`, `N = 138,639` neurons, `15,091,983` edges)

| Backend | Mean Step (ms) | P50 (ms) | P99 (ms) | Real-Time Factor | Peak RAM (MB) | Peak VRAM (MB) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| Brian2 (CPU, repo baseline) | 0.289 | 0.289 | 0.289 | 0.3459x | — | — |
| SciPy Sparse (CPU) | 2.727 | 2.628 | 4.246 | 0.0367x | 1125.1 | — |
| PyTorch Sparse (CPU) | 21.755 | 20.601 | 35.205 | 0.0046x | 1125.1 | — |
| PyTorch Sparse (CUDA) | 3.408 | 3.009 | 5.390 | 0.0293x | 1306.8 | 195.8 |

### 2. Zero-Copy SharedMemory IPC vs. Pickle Serialization (`float32[138,639]`)

| IPC Method | Mean Latency (ms) | P99 Latency (ms) | Relative Speedup |
| :--- | ---: | ---: | ---: |
| `pickle` Serialize + Deserialize | 0.0839 | 0.2168 | 1.0x |
| Zero-Copy `SharedMemory` Write | 0.0130 | 0.0174 | 6.4x |

### 3. Rendering & Producer Loop Stability (138,639-Neuron 3D OpenGL Point Cloud)

| Render Architecture | Mean Frame Time (ms) | P99 Frame (ms) | Jitter Std (ms) | Effective Loop FPS |
| :--- | ---: | ---: | ---: | ---: |
| Single-Process Blocking OpenGL | 42.78 | 57.16 | 10.89 | 23.4 |
| Zero-Copy SharedMemory (VisPy MP) | 18.08 | 21.33 | 1.74 | 55.3 |
