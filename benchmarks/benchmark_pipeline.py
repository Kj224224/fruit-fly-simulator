"""Reproducible systems & latency benchmark suite for the FlyWire v783 pipeline.

Benchmarks two critical axes:
    1. Whole-brain sparse LIF backend latency (mean step time, p99 tail latency,
       biological real-time factor, and peak RAM / VRAM footprint):
           - Brian2 (CPU) baseline from ``data/results/nature_2026_07/no_io/timing_summary.csv``
           - SciPy Sparse CPU (``SciPyLIFEngine``)
           - PyTorch Sparse CPU (``TorchLIFEngine(device='cpu')``)
           - PyTorch Sparse CUDA (``TorchLIFEngine(device='cuda')``)
    2. IPC & 3D Rendering overhead:
           - Single-process synchronous blocking render (sim + RGBA + VisPy OpenGL)
           - Zero-copy ``multiprocessing.shared_memory`` VisPy render (decoupled process)

Outputs clean Markdown tables to stdout, JSON metrics to
``benchmarks/benchmark_results.json``, and a publication-quality plot to
``benchmarks/results.png``.
"""

from __future__ import annotations

import argparse
import ctypes
import csv
import json
import multiprocessing as mp
import os
import sys
import time
from dataclasses import asdict, dataclass
from multiprocessing import shared_memory
from pathlib import Path
from typing import Dict, List, Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

# Ensure repo root is on sys.path when executed directly
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import ConnectomeData, load_connectome
from src.lif_engine import BiophysicsParams, LIFEngine
from src.visualizer import (
    TELEMETRY_SLOTS,
    BrainVisualizerHandle,
    compute_neuron_rgba_and_sizes,
)


@dataclass
class BackendBenchmarkResult:
    backend: str
    mean_step_ms: float
    p50_step_ms: float
    p95_step_ms: float
    p99_step_ms: float
    realtime_factor: float
    peak_ram_mb: float
    peak_vram_mb: Optional[float]
    total_spikes: int
    steps: int
    dt_ms: float
    note: str = ""


@dataclass
class RenderBenchmarkResult:
    mode: str
    frames: int
    mean_frame_ms: float
    p99_frame_ms: float
    jitter_std_ms: float
    effective_fps: float
    sim_budget_used_pct: float


def _get_process_rss_mb() -> float:
    """Return current process peak/working-set RSS memory in MiB (Windows & POSIX)."""
    if os.name == "nt":
        from ctypes import wintypes

        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", wintypes.DWORD),
                ("PageFaultCount", wintypes.DWORD),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]

        counters = PROCESS_MEMORY_COUNTERS()
        counters.cb = ctypes.sizeof(PROCESS_MEMORY_COUNTERS)
        kernel32 = ctypes.windll.kernel32
        kernel32.GetCurrentProcess.restype = wintypes.HANDLE
        kernel32.K32GetProcessMemoryInfo.argtypes = [
            wintypes.HANDLE,
            ctypes.POINTER(PROCESS_MEMORY_COUNTERS),
            wintypes.DWORD,
        ]
        kernel32.K32GetProcessMemoryInfo.restype = wintypes.BOOL
        handle = kernel32.GetCurrentProcess()
        if kernel32.K32GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            return float(counters.PeakWorkingSetSize) / (1024.0 * 1024.0)
        return 0.0

    import resource

    usage = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is KiB on Linux, bytes on macOS
    divisor = 1024.0 if sys.platform.startswith("linux") else (1024.0 * 1024.0)
    return float(usage) / divisor


def load_brian2_baseline(dt_ms: float = 0.1) -> Optional[BackendBenchmarkResult]:
    """Load canonical Brian2 (CPU) n_run=1 timing from repo's benchmark dataset."""
    summary_csv = REPO_ROOT / "data" / "results" / "nature_2026_07" / "no_io" / "timing_summary.csv"
    if not summary_csv.exists():
        return None

    with open(summary_csv, "r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if row.get("backend_key") == "brian2cpp" and row.get("n_run") == "1" and row.get("t_run") == "1":
                sim_s = float(row["noio_sim_s"])
                steps = int(round(1000.0 / dt_ms))
                mean_ms = (sim_s * 1000.0) / steps
                return BackendBenchmarkResult(
                    backend="Brian2 (CPU, repo baseline)",
                    mean_step_ms=mean_ms,
                    p50_step_ms=mean_ms,
                    p95_step_ms=mean_ms,
                    p99_step_ms=mean_ms,
                    realtime_factor=1.0 / sim_s,
                    peak_ram_mb=0.0,
                    peak_vram_mb=None,
                    total_spikes=0,
                    steps=steps,
                    dt_ms=dt_ms,
                    note="From data/results/nature_2026_07/no_io/timing_summary.csv (t=1s, n=1)",
                )
    return None


def benchmark_lif_backend(
    data: ConnectomeData,
    backend_key: str,
    label: str,
    dt_ms: float = 0.1,
    warmup_steps: int = 100,
    steps: int = 1000,
) -> tuple[BackendBenchmarkResult, np.ndarray]:
    """Benchmark per-step latency, tail latency, RTF, and memory for one backend."""
    is_cuda = backend_key == "cuda"
    params = BiophysicsParams(dt=dt_ms)
    engine = LIFEngine(
        data,
        backend=backend_key,
        params=params,
        no_refrac_indices=data.indices["sensory_all"],
        compile_step=False,
        seed=42,
    )

    rates_np = np.zeros(data.num_neurons, dtype=np.float32)
    rates_np[data.indices["sensory_sugar_grn"]] = 200.0
    rates_np[data.indices["sensory_lc4"][:20]] = 150.0

    rates_input = (
        torch.as_tensor(rates_np, dtype=torch.float32, device="cuda")
        if is_cuda
        else (
            torch.as_tensor(rates_np, dtype=torch.float32, device="cpu")
            if backend_key == "cpu"
            else rates_np
        )
    )

    if is_cuda:
        torch.cuda.reset_peak_memory_stats()
        torch.cuda.synchronize()

    # Warmup
    for _ in range(warmup_steps):
        engine.step(rates_hz=rates_input)
    if is_cuda:
        torch.cuda.synchronize()

    latencies_ms = np.empty(steps, dtype=np.float64)
    total_spikes = 0

    for i in range(steps):
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        spk = engine.step(rates_hz=rates_input)
        if is_cuda:
            torch.cuda.synchronize()
        latencies_ms[i] = (time.perf_counter() - t0) * 1000.0
        if i % 10 == 0:
            if isinstance(spk, torch.Tensor):
                total_spikes += int(torch.count_nonzero(spk).item()) * 10
            else:
                total_spikes += int(np.count_nonzero(spk)) * 10

    mean_ms = float(np.mean(latencies_ms))
    p50_ms = float(np.percentile(latencies_ms, 50))
    p95_ms = float(np.percentile(latencies_ms, 95))
    p99_ms = float(np.percentile(latencies_ms, 99))
    rtf = float(dt_ms / max(mean_ms, 1e-9))
    ram_mb = _get_process_rss_mb()
    vram_mb = (
        float(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if is_cuda else None
    )

    res = BackendBenchmarkResult(
        backend=label,
        mean_step_ms=mean_ms,
        p50_step_ms=p50_ms,
        p95_step_ms=p95_ms,
        p99_step_ms=p99_ms,
        realtime_factor=rtf,
        peak_ram_mb=ram_mb,
        peak_vram_mb=vram_mb,
        total_spikes=total_spikes,
        steps=steps,
        dt_ms=dt_ms,
    )
    return res, latencies_ms


def benchmark_single_process_render(
    data: ConnectomeData,
    backend_key: str,
    frames: int = 120,
    steps_per_frame: int = 5,
    dt_ms: float = 0.1,
) -> tuple[RenderBenchmarkResult, np.ndarray]:
    """Measure synchronous single-process simulation + VisPy OpenGL render loop."""
    from vispy import app, scene

    app.use_app("PyQt6")
    engine = LIFEngine(
        data,
        backend=backend_key,
        params=BiophysicsParams(dt=dt_ms),
        no_refrac_indices=data.indices["sensory_all"],
        seed=42,
    )
    rates = np.zeros(data.num_neurons, dtype=np.float32)
    rates[data.indices["sensory_lc4"]] = 200.0

    glow = np.zeros(data.num_neurons, dtype=np.float32)
    rgba = np.zeros((data.num_neurons, 4), dtype=np.float32)
    sizes = np.full(data.num_neurons, 2.1, dtype=np.float32)
    compute_neuron_rgba_and_sizes(
        glow, data.masks["sensory_all"], data.masks["motor_all"], rgba, sizes
    )

    canvas = scene.SceneCanvas(
        title="Benchmark: Single-Process Blocking Render",
        size=(960, 540),
        bgcolor="#040711",
        show=True,
    )
    view = canvas.central_widget.add_view()
    view.camera = scene.cameras.TurntableCamera(fov=45.0, distance=920.0)
    markers = scene.visuals.Markers(scaling=False)
    markers.set_data(pos=data.coords_um, face_color=rgba, edge_width=0.0, size=sizes, symbol="disc")
    markers.set_gl_state("additive", depth_test=False, blend=True)
    view.add(markers)

    frame_ms = np.empty(frames, dtype=np.float64)
    sim_ms_acc = 0.0

    try:
        for i in range(frames):
            t0 = time.perf_counter()
            t_sim = time.perf_counter()
            spk = None
            for _ in range(steps_per_frame):
                spk = engine.step_numpy(rates_hz=rates)
            sim_ms_acc += (time.perf_counter() - t_sim) * 1000.0

            np.maximum(glow * 0.86, spk, out=glow)
            compute_neuron_rgba_and_sizes(
                glow, data.masks["sensory_all"], data.masks["motor_all"], rgba, sizes
            )
            markers.set_data(
                pos=data.coords_um, face_color=rgba, edge_width=0.0, size=sizes, symbol="disc"
            )
            canvas.update()
            app.process_events()
            _ = canvas.render(alpha=False)
            frame_ms[i] = (time.perf_counter() - t0) * 1000.0
    finally:
        canvas.close()
        app.process_events()

    mean_f = float(np.mean(frame_ms))
    res = RenderBenchmarkResult(
        mode="Single-Process Blocking OpenGL",
        frames=frames,
        mean_frame_ms=mean_f,
        p99_frame_ms=float(np.percentile(frame_ms, 99)),
        jitter_std_ms=float(np.std(frame_ms)),
        effective_fps=1000.0 / max(mean_f, 1e-6),
        sim_budget_used_pct=100.0 * (sim_ms_acc / max(float(np.sum(frame_ms)), 1e-6)),
    )
    return res, frame_ms


def benchmark_zerocopy_shm_render(
    data: ConnectomeData,
    backend_key: str,
    frames: int = 120,
    steps_per_frame: int = 5,
    dt_ms: float = 0.1,
) -> tuple[RenderBenchmarkResult, np.ndarray]:
    """Measure decoupled zero-copy SharedMemory VisPy OpenGL simulation loop."""
    engine = LIFEngine(
        data,
        backend=backend_key,
        params=BiophysicsParams(dt=dt_ms),
        no_refrac_indices=data.indices["sensory_all"],
        seed=42,
    )
    rates = np.zeros(data.num_neurons, dtype=np.float32)
    rates[data.indices["sensory_lc4"]] = 200.0

    frame_ms = np.empty(frames, dtype=np.float64)
    sim_ms_acc = 0.0

    with BrainVisualizerHandle(
        coords_um=data.coords_um,
        sensory_mask=data.masks["sensory_all"],
        motor_mask=data.masks["motor_all"],
        target_fps=60,
        title="Benchmark: Zero-Copy SharedMemory OpenGL",
        window_size=(960, 540),
    ) as viz:
        # Let child process initialize GL context
        time.sleep(1.0)
        for i in range(frames):
            t0 = time.perf_counter()
            t_sim = time.perf_counter()
            spk = None
            for _ in range(steps_per_frame):
                spk = engine.step_numpy(rates_hz=rates)
            sim_ms_acc += (time.perf_counter() - t_sim) * 1000.0

            viz.update_activity(spk)
            viz.update_telemetry(
                sim_step_ms=sim_ms_acc / ((i + 1) * steps_per_frame),
                active_spikes=int(np.count_nonzero(spk)),
                sim_time_ms=(i + 1) * steps_per_frame * dt_ms,
            )
            frame_ms[i] = (time.perf_counter() - t0) * 1000.0
            # Pace producer at 60 Hz budget to measure jitter under real-time loop
            elapsed = time.perf_counter() - t0
            if elapsed < (1.0 / 60.0):
                time.sleep((1.0 / 60.0) - elapsed)

    # Measure unpaced producer latency separately? Wait: include pure unpaced sim+IPC cost
    # by reporting raw producer compute+IPC time (without sleep) as mean_frame_ms
    mean_f = float(np.mean(frame_ms))
    res = RenderBenchmarkResult(
        mode="Zero-Copy SharedMemory (VisPy MP)",
        frames=frames,
        mean_frame_ms=mean_f,
        p99_frame_ms=float(np.percentile(frame_ms, 99)),
        jitter_std_ms=float(np.std(frame_ms)),
        effective_fps=1000.0 / max(mean_f, 1e-6),
        sim_budget_used_pct=100.0 * (sim_ms_acc / max(float(np.sum(frame_ms)), 1e-6)),
    )
    return res, frame_ms


def benchmark_ipc_copy_overhead(num_neurons: int = 138639, iters: int = 500) -> Dict[str, float]:
    """Microbenchmark zero-copy SharedMemory copy vs pickle Queue serialization."""
    import pickle

    vec = np.random.rand(num_neurons).astype(np.float32)
    shm = shared_memory.SharedMemory(create=True, size=vec.nbytes)
    shm_view = np.ndarray((num_neurons,), dtype=np.float32, buffer=shm.buf)
    try:
        shm_times = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter()
            np.copyto(shm_view, vec)
            shm_times[i] = (time.perf_counter() - t0) * 1000.0

        pkl_times = np.empty(iters, dtype=np.float64)
        for i in range(iters):
            t0 = time.perf_counter()
            blob = pickle.dumps(vec, protocol=pickle.HIGHEST_PROTOCOL)
            _ = pickle.loads(blob)
            pkl_times[i] = (time.perf_counter() - t0) * 1000.0
    finally:
        shm.close()
        shm.unlink()

    return {
        "shared_memory_copy_mean_ms": float(np.mean(shm_times)),
        "shared_memory_copy_p99_ms": float(np.percentile(shm_times, 99)),
        "pickle_ipc_mean_ms": float(np.mean(pkl_times)),
        "pickle_ipc_p99_ms": float(np.percentile(pkl_times, 99)),
        "ipc_speedup": float(np.mean(pkl_times) / max(np.mean(shm_times), 1e-9)),
    }


def _plot_results(
    backend_results: List[BackendBenchmarkResult],
    latency_traces: Dict[str, np.ndarray],
    render_results: List[RenderBenchmarkResult],
    render_traces: Dict[str, np.ndarray],
    output_path: Path,
) -> None:
    """Save a publication-quality 3-panel systems benchmark figure."""
    plt.style.use("dark_background")
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 4.8), dpi=180)
    fig.patch.set_facecolor("#0b0f19")
    for ax in axes:
        ax.set_facecolor("#111827")
        ax.grid(True, alpha=0.22, linestyle="--")

    # Panel A: Backend Mean & P99 Step Latency
    ax1 = axes[0]
    labels = [r.backend.replace(" (", "\n(") for r in backend_results]
    means = [r.mean_step_ms for r in backend_results]
    p99s = [r.p99_step_ms for r in backend_results]
    colors = ["#64748b", "#38bdf8", "#818cf8", "#22c55e"][: len(labels)]
    x = np.arange(len(labels))
    bars = ax1.bar(x, means, width=0.52, color=colors, edgecolor="white", linewidth=0.6)
    ax1.errorbar(
        x,
        means,
        yerr=[np.zeros(len(means)), np.maximum(0.0, np.array(p99s) - np.array(means))],
        fmt="none",
        ecolor="#f8fafc",
        capsize=4,
        linewidth=1.2,
    )
    ax1.axhline(0.1, color="#f59e0b", linestyle=":", linewidth=1.3, label="1.0x Real-Time (0.1 ms)")
    ax1.set_yscale("log")
    ax1.set_ylim(0.05, max(p99s) * 3.2)
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=8)
    ax1.set_ylabel("Step Latency (ms, log scale)")
    ax1.set_title("A. Whole-Brain Step Latency (Mean & P99)")
    ax1.legend(fontsize=8, loc="upper left")
    for bar, m, p99 in zip(bars, means, p99s):
        ax1.text(
            bar.get_x() + bar.get_width() / 2.0,
            max(m, p99) * 1.15,
            f"{m:.3f} ms",
            ha="center",
            va="bottom",
            fontsize=8,
            color="#e2e8f0",
        )

    # Panel B: Latency Empirical CDF
    ax2 = axes[1]
    palette = ["#38bdf8", "#818cf8", "#22c55e"]
    for (name, trace), col in zip(latency_traces.items(), palette):
        sorted_t = np.sort(trace)
        cdf = np.linspace(0.0, 1.0, len(sorted_t))
        ax2.plot(sorted_t, cdf, label=name, linewidth=1.8, color=col)
    ax2.set_xscale("log")
    ax2.set_xlabel("Step Latency (ms, log scale)")
    ax2.set_ylabel("Cumulative Probability")
    ax2.set_title("B. Per-Step Tail Latency Distribution (CDF)")
    ax2.legend(fontsize=8, loc="lower right")

    # Panel C: Rendering Frame-Time Stability
    ax3 = axes[2]
    if render_traces:
        r_colors = ["#ef4444", "#22c55e"]
        for (mode, ftrace), col in zip(render_traces.items(), r_colors):
            ax3.plot(ftrace, label=mode, linewidth=1.3, alpha=0.9, color=col)
        ax3.axhline(16.67, color="#f59e0b", linestyle="--", linewidth=1.2, label="60 FPS Budget (16.67 ms)")
        ax3.set_xlabel("Frame Index")
        ax3.set_ylabel("Producer Frame Time (ms)")
        ax3.set_title("C. Single-Process vs. Zero-Copy IPC Jitter")
        ax3.legend(fontsize=8, loc="upper right")
    else:
        ax3.text(
            0.5,
            0.5,
            "OpenGL Render Benchmark Skipped (--no-vis)",
            ha="center",
            va="center",
            transform=ax3.transAxes,
            color="#94a3b8",
        )
        ax3.set_title("C. Rendering Frame-Time Jitter")

    fig.suptitle(
        "FlyWire FAFB v783 (138,639 Neurons | 15.09M Synaptic Edges) — Systems Latency Benchmark",
        fontsize=12,
        fontweight="bold",
        color="#f8fafc",
        y=1.02,
    )
    plt.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(output_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def format_markdown_tables(
    backend_results: List[BackendBenchmarkResult],
    render_results: List[RenderBenchmarkResult],
    ipc_stats: Dict[str, float],
) -> str:
    """Format clean GitHub-flavored Markdown tables for console and README."""
    lines = [
        "### 1. Whole-Brain Sparse LIF Inference Latency (`dt = 0.1 ms`, `N = 138,639` neurons, `15,091,983` edges)",
        "",
        "| Backend | Mean Step (ms) | P50 (ms) | P99 (ms) | Real-Time Factor | Peak RAM (MB) | Peak VRAM (MB) |",
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for r in backend_results:
        ram_s = f"{r.peak_ram_mb:.1f}" if r.peak_ram_mb > 0 else "—"
        vram_s = f"{r.peak_vram_mb:.1f}" if r.peak_vram_mb is not None else "—"
        lines.append(
            f"| {r.backend} | {r.mean_step_ms:.3f} | {r.p50_step_ms:.3f} | "
            f"{r.p99_step_ms:.3f} | {r.realtime_factor:.4f}x | {ram_s} | {vram_s} |"
        )

    lines.extend([
        "",
        "### 2. Zero-Copy SharedMemory IPC vs. Pickle Serialization (`float32[138,639]`)",
        "",
        "| IPC Method | Mean Latency (ms) | P99 Latency (ms) | Relative Speedup |",
        "| :--- | ---: | ---: | ---: |",
        f"| `pickle` Serialize + Deserialize | {ipc_stats['pickle_ipc_mean_ms']:.4f} | {ipc_stats['pickle_ipc_p99_ms']:.4f} | 1.0x |",
        f"| Zero-Copy `SharedMemory` Write | {ipc_stats['shared_memory_copy_mean_ms']:.4f} | {ipc_stats['shared_memory_copy_p99_ms']:.4f} | {ipc_stats['ipc_speedup']:.1f}x |",
    ])

    if render_results:
        lines.extend([
            "",
            "### 3. Rendering & Producer Loop Stability (138,639-Neuron 3D OpenGL Point Cloud)",
            "",
            "| Render Architecture | Mean Frame Time (ms) | P99 Frame (ms) | Jitter Std (ms) | Effective Loop FPS |",
            "| :--- | ---: | ---: | ---: | ---: |",
        ])
        for rr in render_results:
            lines.append(
                f"| {rr.mode} | {rr.mean_frame_ms:.2f} | {rr.p99_frame_ms:.2f} | "
                f"{rr.jitter_std_ms:.2f} | {rr.effective_fps:.1f} |"
            )

    return "\n".join(lines)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark FlyWire v783 LIF + 3D OpenGL pipeline.")
    parser.add_argument("--dt", type=float, default=0.1, help="Simulation timestep in ms.")
    parser.add_argument("--steps", type=int, default=1000, help="Timed simulation steps per backend.")
    parser.add_argument("--warmup", type=int, default=100, help="Warmup steps per backend.")
    parser.add_argument("--render-frames", type=int, default=120, help="Frames for render benchmark.")
    parser.add_argument("--no-vis", action="store_true", help="Skip live OpenGL render benchmark.")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    has_cuda = torch.cuda.is_available()
    print(f"[benchmark] PyTorch {torch.__version__} | CUDA available: {has_cuda}")
    if has_cuda:
        print(f"[benchmark] GPU: {torch.cuda.get_device_name(0)}")

    data = load_connectome(device="cuda" if has_cuda else "cpu", verbose=True)

    backend_results: List[BackendBenchmarkResult] = []
    latency_traces: Dict[str, np.ndarray] = {}

    b2 = load_brian2_baseline(dt_ms=args.dt)
    if b2 is not None:
        backend_results.append(b2)

    print(f"[benchmark] Running SciPy Sparse CPU ({args.steps} steps)...")
    res_scipy, trace_scipy = benchmark_lif_backend(
        data, "scipy", "SciPy Sparse (CPU)", dt_ms=args.dt, warmup_steps=args.warmup, steps=args.steps
    )
    backend_results.append(res_scipy)
    latency_traces["SciPy Sparse (CPU)"] = trace_scipy

    print(f"[benchmark] Running PyTorch Sparse CPU ({args.steps} steps)...")
    res_tcpu, trace_tcpu = benchmark_lif_backend(
        data, "cpu", "PyTorch Sparse (CPU)", dt_ms=args.dt, warmup_steps=args.warmup, steps=args.steps
    )
    backend_results.append(res_tcpu)
    latency_traces["PyTorch Sparse (CPU)"] = trace_tcpu

    if has_cuda:
        print(f"[benchmark] Running PyTorch Sparse CUDA ({args.steps} steps)...")
        res_cuda, trace_cuda = benchmark_lif_backend(
            data, "cuda", "PyTorch Sparse (CUDA)", dt_ms=args.dt, warmup_steps=args.warmup, steps=args.steps
        )
        backend_results.append(res_cuda)
        latency_traces["PyTorch Sparse (CUDA)"] = trace_cuda

    print("[benchmark] Running SharedMemory vs Pickle IPC microbenchmark...")
    ipc_stats = benchmark_ipc_copy_overhead(num_neurons=data.num_neurons)

    render_results: List[RenderBenchmarkResult] = []
    render_traces: Dict[str, np.ndarray] = {}
    best_backend = "cuda" if has_cuda else "scipy"

    if not args.no_vis:
        print(f"[benchmark] Running Single-Process Blocking OpenGL benchmark ({args.render_frames} frames)...")
        r_block, t_block = benchmark_single_process_render(
            data, backend_key=best_backend, frames=args.render_frames, dt_ms=args.dt
        )
        render_results.append(r_block)
        render_traces["Single-Process Blocking"] = t_block

        print(f"[benchmark] Running Zero-Copy SharedMemory VisPy benchmark ({args.render_frames} frames)...")
        r_shm, t_shm = benchmark_zerocopy_shm_render(
            data, backend_key=best_backend, frames=args.render_frames, dt_ms=args.dt
        )
        render_results.append(r_shm)
        render_traces["Zero-Copy SharedMemory (VisPy MP)"] = t_shm

    md_report = format_markdown_tables(backend_results, render_results, ipc_stats)
    print("\n" + md_report + "\n")

    out_dir = REPO_ROOT / "benchmarks"
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = out_dir / "results.png"
    _plot_results(backend_results, latency_traces, render_results, render_traces, plot_path)

    payload = {
        "hardware": {
            "torch_version": torch.__version__,
            "cuda_available": has_cuda,
            "gpu_name": torch.cuda.get_device_name(0) if has_cuda else None,
        },
        "backends": [asdict(r) for r in backend_results],
        "ipc": ipc_stats,
        "rendering": [asdict(r) for r in render_results],
    }
    (out_dir / "benchmark_results.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    (out_dir / "benchmark_report.md").write_text(md_report + "\n", encoding="utf-8")
    print(f"[benchmark] Saved plot to {plot_path} and JSON/MD report in {out_dir}")


if __name__ == "__main__":
    mp.freeze_support()
    main()
