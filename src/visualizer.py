"""Zero-copy 60 FPS OpenGL / VisPy 3D whole-brain visualizer.

Runs in an isolated ``multiprocessing.Process`` (PyQt6 + VisPy OpenGL) and
reads neural activity directly from a ``multiprocessing.shared_memory`` float32
buffer of shape ``(N,)``, completely eliminating Python GIL contention between
the neural simulation loop and 60 FPS GPU rendering.

Supports:
    - Additive blending (``depth_test=False``) over all 138,639 FlyWire neurons
    - Smoothly decaying per-neuron spike glow
    - Distinct color-coding:
        * Dormant background: slate blue
        * Active interneurons: cyan -> white
        * Sensory inputs (LC4 / GRNs / P9): magenta
        * Descending motor outputs (DNa01 / DNa02 / P9_oDN1 / MDN / GF / MN9): amber/gold
    - Optional ``--record demo.mp4`` (or ``.gif``) 60 FPS capture via OpenCV / imageio
    - Clean Windows ``spawn`` and Linux ``fork`` compatibility
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from multiprocessing import shared_memory
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np


TELEMETRY_SLOTS = 8
# Telemetry indices in shared float32[8] buffer:
# [0]=sim_step_ms, [1]=active_spikes, [2]=sim_time_ms, [3]=game_step,
# [4]=game_score, [5]=left_motor_hz, [6]=right_motor_hz, [7]=stop_signal


def compute_neuron_rgba_and_sizes(
    glow: np.ndarray,
    sensory_mask: np.ndarray,
    motor_mask: np.ndarray,
    rgba_out: np.ndarray,
    size_out: np.ndarray,
) -> None:
    """Vectorized in-place RGBA & point-size update for 138,639 neurons.

    Color scheme:
        - Dormant background: slate blue ``(0.14, 0.24, 0.44, 0.14)``
        - Active interneurons: cyan -> white
        - Sensory inputs: magenta -> bright pink-white
        - Descending motor outputs: amber/gold -> bright gold-white
    """
    g = np.clip(glow, 0.0, 1.0)
    g2 = g * g

    # Base dormant slate blue
    r = rgba_out[:, 0]
    gr = rgba_out[:, 1]
    b = rgba_out[:, 2]
    a = rgba_out[:, 3]

    # Interneurons: translucent slate blue silhouette -> vivid cyan -> white
    r[:] = 0.14 + 0.14 * g + 0.72 * g2
    gr[:] = 0.28 + 0.66 * g + 0.06 * g2
    b[:] = 0.56 + 0.44 * g
    a[:] = 0.068 + 0.90 * g

    # Sensory afferents: magenta
    if np.any(sensory_mask):
        gs = g[sensory_mask]
        r[sensory_mask] = 0.92 + 0.08 * gs
        gr[sensory_mask] = 0.14 + 0.76 * gs * gs
        b[sensory_mask] = 0.82 + 0.18 * gs
        a[sensory_mask] = 0.42 + 0.58 * gs

    # Descending motor outputs: amber / gold
    if np.any(motor_mask):
        gm = g[motor_mask]
        r[motor_mask] = 1.00
        gr[motor_mask] = 0.68 + 0.28 * gm
        b[motor_mask] = 0.08 + 0.72 * gm * gm
        a[motor_mask] = 0.55 + 0.45 * gm

    size_out[:] = 1.6 + 6.2 * g
    if np.any(sensory_mask):
        size_out[sensory_mask] = 4.5 + 5.5 * g[sensory_mask]
    if np.any(motor_mask):
        size_out[motor_mask] = 5.5 + 6.5 * g[motor_mask]


class _VideoRecorder:
    """Incremental 60 FPS video/GIF recorder using OpenCV or imageio."""

    def __init__(self, output_path: Path, fps: int = 60) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = fps
        self._cv_writer = None
        self._imageio_writer = None
        self._is_gif = self.output_path.suffix.lower() == ".gif"

    def write_frame(self, rgb_frame: np.ndarray) -> None:
        import cv2

        if self._is_gif:
            resized = cv2.resize(rgb_frame, (960, 540), interpolation=cv2.INTER_AREA)
            if self._imageio_writer is None:
                import imageio.v2 as imageio

                self._imageio_writer = imageio.get_writer(
                    str(self.output_path), mode="I", fps=min(self.fps, 30), loop=0
                )
            self._imageio_writer.append_data(resized)
            return

        resized = cv2.resize(rgb_frame, (1280, 720), interpolation=cv2.INTER_AREA)
        if self._cv_writer is None:
            h, w, _ = resized.shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, float(self.fps), (w, h)
            )
        self._cv_writer.write(cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))

    def close(self) -> None:
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None
        if self._imageio_writer is not None:
            self._imageio_writer.close()
            self._imageio_writer = None


def _visualizer_process_main(
    shm_activity_name: str,
    shm_telemetry_name: str,
    coords_um: np.ndarray,
    sensory_mask: np.ndarray,
    motor_mask: np.ndarray,
    target_fps: int,
    decay: float,
    record_path: Optional[str],
    title: str,
    auto_rotate: bool,
    window_size: Tuple[int, int],
    ready_event: Optional[object] = None,
    shm_env_name: Optional[str] = None,
    env_overlay_shape: Optional[Tuple[int, int, int]] = None,
    shm_brain_name: Optional[str] = None,
    brain_frame_shape: Optional[Tuple[int, int, int]] = None,
    window_pos: Optional[Tuple[int, int]] = None,
) -> None:
    """Entrypoint executed inside the spawned OpenGL / PyQt6 child process."""
    from PyQt6.QtGui import QImage, QPixmap
    from PyQt6.QtWidgets import QLabel
    from vispy import app, scene

    app.use_app("PyQt6")

    num_neurons = coords_um.shape[0]
    shm_act = shared_memory.SharedMemory(name=shm_activity_name)
    shm_tel = shared_memory.SharedMemory(name=shm_telemetry_name)
    activity_view = np.ndarray((num_neurons,), dtype=np.float32, buffer=shm_act.buf)
    telemetry_view = np.ndarray((TELEMETRY_SLOTS,), dtype=np.float32, buffer=shm_tel.buf)
    shm_env = shared_memory.SharedMemory(name=shm_env_name) if shm_env_name else None
    env_view = (
        np.ndarray(env_overlay_shape, dtype=np.uint8, buffer=shm_env.buf)
        if (shm_env is not None and env_overlay_shape is not None)
        else None
    )
    shm_brain = shared_memory.SharedMemory(name=shm_brain_name) if shm_brain_name else None
    brain_view = (
        np.ndarray(brain_frame_shape, dtype=np.uint8, buffer=shm_brain.buf)
        if (shm_brain is not None and brain_frame_shape is not None)
        else None
    )

    glow = np.zeros(num_neurons, dtype=np.float32)
    rgba = np.zeros((num_neurons, 4), dtype=np.float32)
    sizes = np.full(num_neurons, 1.6, dtype=np.float32)
    compute_neuron_rgba_and_sizes(glow, sensory_mask, motor_mask, rgba, sizes)

    canvas = scene.SceneCanvas(
        title=title,
        keys="interactive",
        size=window_size,
        bgcolor="#040711",
        show=True,
    )
    if window_pos is not None:
        canvas.native.move(int(window_pos[0]), int(window_pos[1]))
    view = canvas.central_widget.add_view()
    view.camera = scene.cameras.TurntableCamera(
        fov=45.0,
        elevation=18.0,
        azimuth=28.0,
        distance=960.0,
        center=(0.0, 0.0, 0.0),
    )

    markers = scene.visuals.Markers(scaling=False)
    markers.set_data(
        pos=coords_um,
        face_color=rgba,
        edge_width=0.0,
        size=sizes,
        symbol="disc",
    )
    markers.set_gl_state("additive", depth_test=False, blend=True)
    view.add(markers)

    hud_text = scene.visuals.Text(
        text="Initializing FlyWire v783 Renderer...",
        color="#d7ecff",
        font_size=10,
        anchor_x="left",
        anchor_y="bottom",
        pos=(20, 88),
        parent=canvas.scene,
    )

    env_label: Optional[QLabel] = None
    if env_view is not None and env_overlay_shape is not None:
        oh, ow, _ = env_overlay_shape
        env_label = QLabel(canvas.native)
        env_label.setFixedSize(ow, oh)
        env_label.setStyleSheet("border: 1px solid #334155; background-color: #060a11;")
        env_label.move(max(12, canvas.size[0] - ow - 16), max(12, canvas.size[1] - oh - 16))
        env_label.show()

    recorder = _VideoRecorder(Path(record_path), fps=target_fps) if record_path else None

    frame_times = []
    last_frame_t = time.perf_counter()
    tick_count = 0

    def _on_close(_event=None) -> None:
        telemetry_view[7] = 1.0

    canvas.events.close.connect(_on_close)

    def _on_timer(_event) -> None:
        nonlocal glow, last_frame_t, tick_count
        if telemetry_view[7] >= 0.5:
            if recorder is not None:
                recorder.close()
            app.quit()
            return

        now = time.perf_counter()
        dt_frame = max(now - last_frame_t, 1e-6)
        last_frame_t = now
        frame_times.append(dt_frame)
        if len(frame_times) > 60:
            frame_times.pop(0)
        fps = len(frame_times) / max(sum(frame_times), 1e-6)

        # Zero-copy read of current brain activity buffer
        np.maximum(glow * decay, activity_view, out=glow)
        compute_neuron_rgba_and_sizes(glow, sensory_mask, motor_mask, rgba, sizes)
        markers.set_data(
            pos=coords_um,
            face_color=rgba,
            edge_width=0.0,
            size=sizes,
            symbol="disc",
        )

        if auto_rotate:
            view.camera.azimuth = (view.camera.azimuth + 0.22) % 360.0

        sim_ms = float(telemetry_view[0])
        spk = int(telemetry_view[1])
        sim_t = float(telemetry_view[2])
        g_step = int(telemetry_view[3])
        g_score = float(telemetry_view[4])
        l_hz = float(telemetry_view[5])
        r_hz = float(telemetry_view[6])

        hud_text.text = (
            f"FlyWire v783 ({num_neurons:,} neurons) | Render: {fps:5.1f} FPS\n"
            f"Sim Step: {sim_ms:5.2f} ms | Sim Time: {sim_t:7.1f} ms | Spikes: {spk:,}\n"
            f"Closed-Loop Step: {g_step} | Score: {g_score:.1f} | Motor L/R: {l_hz:.1f}/{r_hz:.1f} Hz\n"
            f"[Slate=Dormant | Cyan=Active | Magenta=Sensory | Amber=Motor]"
        )

        rendered_frame: Optional[np.ndarray] = None
        if recorder is not None:
            # Record every 2nd tick for lightweight GIFs, every tick for MP4
            if not recorder._is_gif or (tick_count % 2 == 0):
                rendered_frame = canvas.render(alpha=False)[:, :, :3]
                recorder.write_frame(rendered_frame)

        if brain_view is not None and brain_frame_shape is not None:
            import cv2

            if rendered_frame is None:
                rendered_frame = canvas.render(alpha=False)[:, :, :3]
            bh, bw, _ = brain_frame_shape
            if rendered_frame.shape[0] != bh or rendered_frame.shape[1] != bw:
                rendered_frame = cv2.resize(rendered_frame, (bw, bh), interpolation=cv2.INTER_AREA)
            np.copyto(brain_view, rendered_frame)

        if env_label is not None and env_view is not None:
            oh, ow, _ = env_view.shape
            env_label.move(max(12, canvas.native.width() - ow - 16), max(12, canvas.native.height() - oh - 16))
            qimg = QImage(env_view.data, ow, oh, ow * 3, QImage.Format.Format_RGB888)
            env_label.setPixmap(QPixmap.fromImage(qimg))

        tick_count += 1

    timer = app.Timer(interval=1.0 / float(target_fps), connect=_on_timer, start=True)
    if ready_event is not None:
        ready_event.set()
    try:
        app.run()
    finally:
        timer.stop()
        if recorder is not None:
            recorder.close()
        shm_act.close()
        shm_tel.close()
        if shm_env is not None:
            shm_env.close()
        if shm_brain is not None:
            shm_brain.close()


class BrainVisualizerHandle:
    """Parent-process controller for the zero-copy SharedMemory 3D renderer."""

    def __init__(
        self,
        coords_um: np.ndarray,
        sensory_mask: np.ndarray,
        motor_mask: np.ndarray,
        target_fps: int = 60,
        decay: float = 0.86,
        record_path: Optional[str] = None,
        title: str = "Drosophila Whole-Brain Connectome (Zero-Copy OpenGL)",
        auto_rotate: bool = True,
        window_size: Tuple[int, int] = (1280, 720),
        env_overlay_shape: Optional[Tuple[int, int, int]] = None,
        brain_frame_shape: Optional[Tuple[int, int, int]] = None,
        window_pos: Optional[Tuple[int, int]] = None,
    ) -> None:
        if record_path and window_size == (1280, 720):
            window_size = (960, 540)
        self.num_neurons = int(coords_um.shape[0])
        self._shm_act = shared_memory.SharedMemory(
            create=True, size=self.num_neurons * np.dtype(np.float32).itemsize
        )
        self._shm_tel = shared_memory.SharedMemory(
            create=True, size=TELEMETRY_SLOTS * np.dtype(np.float32).itemsize
        )
        self.activity = np.ndarray(
            (self.num_neurons,), dtype=np.float32, buffer=self._shm_act.buf
        )
        self.telemetry = np.ndarray(
            (TELEMETRY_SLOTS,), dtype=np.float32, buffer=self._shm_tel.buf
        )
        self.activity.fill(0.0)
        self.telemetry.fill(0.0)

        self._shm_env = None
        self.env_frame = None
        if env_overlay_shape is not None:
            n_bytes = int(np.prod(env_overlay_shape)) * np.dtype(np.uint8).itemsize
            self._shm_env = shared_memory.SharedMemory(create=True, size=n_bytes)
            self.env_frame = np.ndarray(
                env_overlay_shape, dtype=np.uint8, buffer=self._shm_env.buf
            )
            self.env_frame.fill(0)

        self._shm_brain = None
        self.brain_frame = None
        if brain_frame_shape is not None:
            n_bytes = int(np.prod(brain_frame_shape)) * np.dtype(np.uint8).itemsize
            self._shm_brain = shared_memory.SharedMemory(create=True, size=n_bytes)
            self.brain_frame = np.ndarray(
                brain_frame_shape, dtype=np.uint8, buffer=self._shm_brain.buf
            )
            self.brain_frame.fill(0)

        ctx = mp.get_context("spawn")
        self._ready_event = ctx.Event()
        self._proc = ctx.Process(
            target=_visualizer_process_main,
            args=(
                self._shm_act.name,
                self._shm_tel.name,
                np.asarray(coords_um, dtype=np.float32),
                np.asarray(sensory_mask, dtype=bool),
                np.asarray(motor_mask, dtype=bool),
                int(target_fps),
                float(decay),
                record_path,
                title,
                bool(auto_rotate),
                tuple(window_size),
                self._ready_event,
                self._shm_env.name if self._shm_env is not None else None,
                env_overlay_shape,
                self._shm_brain.name if self._shm_brain is not None else None,
                brain_frame_shape,
                window_pos,
            ),
            daemon=True,
        )
        self._proc.start()
        self._ready_event.wait(timeout=10.0)

    @property
    def is_alive(self) -> bool:
        return self._proc.is_alive() and float(self.telemetry[7]) < 0.5

    def update_activity(self, spikes_or_rates: np.ndarray) -> None:
        """Write latest (N,) float32 neural activity into shared memory (zero-copy IPC)."""
        np.copyto(self.activity, np.asarray(spikes_or_rates, dtype=np.float32))

    def update_env_frame(self, rgb_frame: np.ndarray) -> None:
        """Write latest (H, W, 3) uint8 environment inset frame into shared memory."""
        if self.env_frame is not None:
            np.copyto(self.env_frame, np.asarray(rgb_frame, dtype=np.uint8))

    def update_telemetry(
        self,
        sim_step_ms: float = 0.0,
        active_spikes: int = 0,
        sim_time_ms: float = 0.0,
        game_step: int = 0,
        game_score: float = 0.0,
        left_motor_hz: float = 0.0,
        right_motor_hz: float = 0.0,
    ) -> None:
        self.telemetry[0] = float(sim_step_ms)
        self.telemetry[1] = float(active_spikes)
        self.telemetry[2] = float(sim_time_ms)
        self.telemetry[3] = float(game_step)
        self.telemetry[4] = float(game_score)
        self.telemetry[5] = float(left_motor_hz)
        self.telemetry[6] = float(right_motor_hz)

    def read_brain_frame(self) -> Optional[np.ndarray]:
        """Read latest captured (H, W, 3) uint8 RGB frame from the 3D brain renderer."""
        if self.brain_frame is None:
            return None
        return self.brain_frame.copy()

    def close(self) -> None:
        try:
            self.telemetry[7] = 1.0
            if self._proc.is_alive():
                self._proc.join(timeout=12.0)
            if self._proc.is_alive():
                self._proc.terminate()
                self._proc.join(timeout=1.0)
        finally:
            for shm in (self._shm_act, self._shm_tel, self._shm_env, self._shm_brain):
                if shm is None:
                    continue
                try:
                    shm.close()
                except Exception:
                    pass
                try:
                    shm.unlink()
                except Exception:
                    pass

    def __enter__(self) -> "BrainVisualizerHandle":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


FlyBrainVisualizer = BrainVisualizerHandle


def run_standalone_demo(
    duration_sec: float = 8.0,
    fps: int = 60,
    record_path: Optional[str] = None,
) -> None:
    """Launch a standalone visualization demo driven by synthetic/connectome pulses."""
    from .data_loader import load_connectome
    from .lif_engine import LIFEngine

    data = load_connectome(device="cpu", verbose=True)
    engine = LIFEngine(
        data,
        backend="scipy",
        no_refrac_indices=data.indices["sensory_all"],
    )
    rates = np.zeros(data.num_neurons, dtype=np.float32)
    rates[data.indices["sensory_lc4"]] = 200.0
    rates[data.indices["sensory_sugar_grn"]] = 150.0

    with BrainVisualizerHandle(
        coords_um=data.coords_um,
        sensory_mask=data.masks["sensory_all"],
        motor_mask=data.masks["motor_all"],
        target_fps=fps,
        record_path=record_path,
    ) as viz:
        t_start = time.perf_counter()
        step_idx = 0
        while viz.is_alive and (time.perf_counter() - t_start) < duration_sec:
            t0 = time.perf_counter()
            spk = engine.step_numpy(rates_hz=rates)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            step_idx += 1
            viz.update_activity(spk)
            viz.update_telemetry(
                sim_step_ms=dt_ms,
                active_spikes=int(np.count_nonzero(spk)),
                sim_time_ms=step_idx * engine._impl.params.dt,
            )
            time.sleep(1.0 / fps)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Zero-copy 3D FlyWire brain visualizer demo.")
    parser.add_argument("--duration", type=float, default=10.0, help="Demo duration in seconds.")
    parser.add_argument("--fps", type=int, default=60, help="Target render FPS.")
    parser.add_argument("--record", type=str, default=None, help="Optional output path (.mp4 or .gif).")
    return parser.parse_args()


if __name__ == "__main__":
    mp.freeze_support()
    args = _parse_args()
    run_standalone_demo(duration_sec=args.duration, fps=args.fps, record_path=args.record)
