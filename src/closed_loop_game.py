"""Real-time sensorimotor closed-loop Gymnasium integration.

Connects the whole-brain FlyWire v783 sparse LIF engine (``src/lif_engine.py``)
and the zero-copy OpenGL 3D visualizer (``src/visualizer.py``) to a 60 FPS
Gymnasium environment (``CartPole-v1`` or a custom 2D Drosophila obstacle
avoidance & foraging arena):

    1. Encoder: Converts Gymnasium state observations into bilateral Poisson
       firing rates injected into FlyWire sensory afferents (LC4, sugar GRNs, P9).
    2. Whole-brain inference: Steps all 138,639 LIF neurons and writes spiking
       activity into the zero-copy ``SharedMemory`` buffer for 60 FPS OpenGL.
    3. Decoder: Reads sliding-window firing rates (Hz) from left/right
       descending motor neurons (DNa01, DNa02, P9_oDN1) to select game actions.
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import time
from collections import deque
from typing import Deque, Dict, Optional, Tuple

import gymnasium as gym
from gymnasium import spaces
import numpy as np
import torch

from .data_loader import ConnectomeData, load_connectome
from .lif_engine import BiophysicsParams, LIFEngine
from .visualizer import BrainVisualizerHandle


class DrosophilaArenaEnv(gym.Env):
    """Lightweight 2D Drosophila foraging & looming-obstacle avoidance arena.

    Observation vector (4 floats in ``[-1, 1]`` or ``[0, 1]``):
        - ``left_looming``: proximity threat on the left visual field ``[0, 1]``
        - ``right_looming``: proximity threat on the right visual field ``[0, 1]``
        - ``sugar_bearing``: normalized relative bearing to nearest sugar target ``[-1, 1]``
        - ``sugar_proximity``: closeness to nearest sugar target ``[0, 1]``

    Discrete actions:
        - ``0``: Turn left
        - ``1``: Walk forward
        - ``2``: Turn right
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 60}

    def __init__(self, render_mode: Optional[str] = None, seed: int = 42) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.observation_space = spaces.Box(
            low=np.array([0.0, 0.0, -1.0, 0.0], dtype=np.float32),
            high=np.array([1.0, 1.0, 1.0, 1.0], dtype=np.float32),
            dtype=np.float32,
        )
        self.action_space = spaces.Discrete(3)
        self._rng = np.random.default_rng(seed)
        self.arena_radius = 1.0
        self.max_steps = 600
        self._reset_state()

    def _reset_state(self) -> None:
        self.pos = np.array([0.0, 0.0], dtype=np.float32)
        self.heading = float(self._rng.uniform(-np.pi, np.pi))
        self.step_count = 0
        self.obstacles = self._rng.uniform(-0.75, 0.75, size=(5, 2)).astype(np.float32)
        self.sugar = self._spawn_sugar()

    def _spawn_sugar(self) -> np.ndarray:
        return self._rng.uniform(-0.78, 0.78, size=(2,)).astype(np.float32)

    def _get_obs(self) -> np.ndarray:
        fwd = np.array([np.cos(self.heading), np.sin(self.heading)], dtype=np.float32)
        left_vec = np.array([-fwd[1], fwd[0]], dtype=np.float32)

        left_loom = 0.0
        right_loom = 0.0
        for obs in self.obstacles:
            delta = obs - self.pos
            dist = float(np.linalg.norm(delta)) + 1e-6
            if dist < 0.45 and float(np.dot(delta, fwd)) > -0.05:
                intensity = float(np.clip((0.45 - dist) / 0.45, 0.0, 1.0))
                side = float(np.dot(delta, left_vec))
                if side >= 0.0:
                    left_loom = max(left_loom, intensity)
                else:
                    right_loom = max(right_loom, intensity)

        # Wall looming
        wall_dist = max(0.0, self.arena_radius - float(np.linalg.norm(self.pos)))
        if wall_dist < 0.25:
            next_pos = self.pos + 0.1 * fwd
            if np.linalg.norm(next_pos) > np.linalg.norm(self.pos):
                wall_intensity = float((0.25 - wall_dist) / 0.25)
                cross = float(self.pos[0] * fwd[1] - self.pos[1] * fwd[0])
                if cross >= 0:
                    right_loom = max(right_loom, wall_intensity)
                else:
                    left_loom = max(left_loom, wall_intensity)

        to_sugar = self.sugar - self.pos
        sugar_dist = float(np.linalg.norm(to_sugar)) + 1e-6
        sugar_angle = float(np.arctan2(to_sugar[1], to_sugar[0]) - self.heading)
        sugar_angle = float((sugar_angle + np.pi) % (2 * np.pi) - np.pi)
        sugar_bearing = float(sugar_angle / np.pi)
        sugar_prox = float(np.clip(1.0 - sugar_dist / 1.5, 0.0, 1.0))

        return np.array(
            [left_loom, right_loom, sugar_bearing, sugar_prox], dtype=np.float32
        )

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        super().reset(seed=seed)
        self._reset_state()
        return self._get_obs(), {}

    def step(self, action: int) -> Tuple[np.ndarray, float, bool, bool, dict]:
        self.step_count += 1
        if action == 0:
            self.heading += 0.12
        elif action == 2:
            self.heading -= 0.12

        speed = 0.025 if action == 1 else 0.018
        self.pos += speed * np.array(
            [np.cos(self.heading), np.sin(self.heading)], dtype=np.float32
        )

        reward = 0.02
        terminated = False

        # Collision with arena wall
        if float(np.linalg.norm(self.pos)) >= self.arena_radius:
            self.pos = self.pos / (np.linalg.norm(self.pos) + 1e-6) * 0.96
            self.heading += np.pi * 0.5
            reward -= 1.0

        # Collision with obstacles
        for obs in self.obstacles:
            if float(np.linalg.norm(self.pos - obs)) < 0.10:
                reward -= 2.0
                terminated = True
                break

        # Sugar reward
        if float(np.linalg.norm(self.pos - self.sugar)) < 0.14:
            reward += 5.0
            self.sugar = self._spawn_sugar()

        truncated = self.step_count >= self.max_steps
        return self._get_obs(), float(reward), terminated, truncated, {}

    def render(self) -> Optional[np.ndarray]:
        import cv2

        size = 260
        center = size // 2
        scale = int(size * 0.42)
        canvas = np.full((size, size, 3), (18, 11, 7), dtype=np.uint8)  # BGR dark navy

        # Arena boundary & grid
        cv2.circle(canvas, (center, center), scale, (110, 75, 45), 2, cv2.LINE_AA)
        cv2.circle(canvas, (center, center), scale // 2, (40, 30, 22), 1, cv2.LINE_AA)

        def to_px(pt: np.ndarray) -> Tuple[int, int]:
            return (int(center + pt[0] * scale), int(center - pt[1] * scale))

        # Obstacles (red looming hazards)
        for obs in self.obstacles:
            p = to_px(obs)
            cv2.circle(canvas, p, max(4, int(0.085 * scale)), (55, 55, 225), -1, cv2.LINE_AA)
            cv2.circle(canvas, p, max(6, int(0.11 * scale)), (90, 90, 255), 1, cv2.LINE_AA)

        # Sugar target (gold/amber reward)
        sp = to_px(self.sugar)
        cv2.circle(canvas, sp, max(4, int(0.075 * scale)), (45, 200, 255), -1, cv2.LINE_AA)
        cv2.circle(canvas, sp, max(7, int(0.13 * scale)), (70, 225, 255), 1, cv2.LINE_AA)

        # Fly agent triangle
        fp = to_px(self.pos)
        fwd = np.array([np.cos(self.heading), -np.sin(self.heading)])
        perp = np.array([-fwd[1], fwd[0]])
        nose = (np.array(fp) + fwd * 10).astype(np.int32)
        left_w = (np.array(fp) - fwd * 6 + perp * 6).astype(np.int32)
        right_w = (np.array(fp) - fwd * 6 - perp * 6).astype(np.int32)
        tri = np.array([nose, left_w, right_w], dtype=np.int32)
        cv2.fillConvexPoly(canvas, tri, (255, 230, 90), cv2.LINE_AA)
        cv2.polylines(canvas, [tri], True, (255, 255, 255), 1, cv2.LINE_AA)

        cv2.putText(
            canvas,
            f"2D Arena | Step {self.step_count}",
            (10, 18),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.44,
            (235, 220, 200),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            canvas,
            "Gold=Sugar | Red=Looming",
            (10, size - 10),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (180, 170, 160),
            1,
            cv2.LINE_AA,
        )
        return cv2.cvtColor(canvas, cv2.COLOR_BGR2RGB)

    def close(self) -> None:
        pass


class SensorimotorBridge:
    """Biologically grounded spike encoder & descending motor rate decoder."""

    def __init__(
        self,
        connectome: ConnectomeData,
        env_name: str,
        dt_ms: float,
        window_ms: float = 25.0,
    ) -> None:
        self.connectome = connectome
        self.env_name = env_name
        self.dt_ms = dt_ms
        self.window_steps = max(4, int(round(window_ms / dt_ms)))
        self.rates_hz = np.zeros(connectome.num_neurons, dtype=np.float32)

        self.lc4_left = connectome.indices["sensory_lc4_left"]
        self.lc4_right = connectome.indices["sensory_lc4_right"]
        self.sugar_grn = connectome.indices["sensory_sugar_grn"]
        self.p9_left = np.array(
            [connectome.id_to_idx[720575940627652358]], dtype=np.int64
        )
        self.p9_right = np.array(
            [connectome.id_to_idx[720575940635872101]], dtype=np.int64
        )

        self.motor_left = connectome.indices["motor_left"]
        self.motor_right = connectome.indices["motor_right"]
        self.left_hist: Deque[int] = deque(maxlen=self.window_steps)
        self.right_hist: Deque[int] = deque(maxlen=self.window_steps)

    def reset(self) -> None:
        self.left_hist.clear()
        self.right_hist.clear()
        self.rates_hz.fill(0.0)

    def encode_observation(self, obs: np.ndarray) -> np.ndarray:
        """Encode Gymnasium state observation into sensory Poisson rates (Hz)."""
        self.rates_hz.fill(0.0)
        if self.env_name == "cartpole":
            # obs = [cart_pos, cart_vel, pole_angle, pole_ang_vel]
            pos, vel, theta, theta_dot = [float(x) for x in obs]
            drive = 2.5 * theta + 0.65 * theta_dot + 0.15 * pos + 0.08 * vel
            mag = float(np.clip(abs(drive) / 0.35, 0.0, 1.0))
            stim_hz = 80.0 + 280.0 * mag

            # Baseline foraging/locomotion drive
            self.rates_hz[self.sugar_grn] = 80.0
            if drive < 0.0:
                self.rates_hz[self.lc4_left] = stim_hz
                self.rates_hz[self.p9_left] = stim_hz
            else:
                self.rates_hz[self.lc4_right] = stim_hz
                self.rates_hz[self.p9_right] = stim_hz
        else:
            # arena: [left_looming, right_looming, sugar_bearing, sugar_proximity]
            left_loom, right_loom, sugar_bearing, sugar_prox = [float(x) for x in obs]
            self.rates_hz[self.sugar_grn] = 90.0 + 180.0 * sugar_prox
            self.rates_hz[self.lc4_left] = 40.0 + 300.0 * left_loom
            self.rates_hz[self.lc4_right] = 40.0 + 300.0 * right_loom
            if sugar_bearing >= 0.0:
                self.rates_hz[self.p9_left] = 100.0 + 180.0 * abs(sugar_bearing)
                self.rates_hz[self.p9_right] = 70.0
            else:
                self.rates_hz[self.p9_right] = 100.0 + 180.0 * abs(sugar_bearing)
                self.rates_hz[self.p9_left] = 70.0

        return self.rates_hz

    def record_spikes(self, spikes: np.ndarray) -> None:
        """Accumulate left/right descending motor spikes into sliding window."""
        self.left_hist.append(int(np.count_nonzero(spikes[self.motor_left])))
        self.right_hist.append(int(np.count_nonzero(spikes[self.motor_right])))

    def decode_action(self, obs: np.ndarray) -> Tuple[int, float, float]:
        """Compute left/right motor firing rates (Hz) and select game action."""
        n_steps = max(len(self.left_hist), 1)
        win_sec = n_steps * (self.dt_ms / 1000.0)
        n_l = max(len(self.motor_left), 1)
        n_r = max(len(self.motor_right), 1)

        left_hz = float(sum(self.left_hist)) / (n_l * win_sec)
        right_hz = float(sum(self.right_hist)) / (n_r * win_sec)

        if self.env_name == "cartpole":
            if abs(left_hz - right_hz) > 1e-3:
                action = 0 if left_hz > right_hz else 1
            else:
                # Minimal tie-break when motor silence occurs at step 0
                action = 0 if float(obs[2]) < 0.0 else 1
            return action, left_hz, right_hz

        diff = right_hz - left_hz
        if diff > 15.0:
            action = 2  # turn right
        elif diff < -15.0:
            action = 0  # turn left
        else:
            action = 1  # walk forward
        return action, left_hz, right_hz


def run_closed_loop(
    env_name: str = "cartpole",
    backend: str = "auto",
    dt_ms: float = 0.1,
    steps_per_frame: int = 10,
    target_fps: int = 60,
    max_steps: int = 600,
    use_vis: bool = True,
    record_path: Optional[str] = None,
    seed: int = 42,
) -> Dict[str, float]:
    """Execute the real-time sensorimotor closed loop and return run telemetry."""
    torch_dev = "cuda" if (backend in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    data = load_connectome(device=torch_dev, verbose=True)

    params = BiophysicsParams(dt=dt_ms)
    engine = LIFEngine(
        data,
        backend=backend,
        params=params,
        no_refrac_indices=data.indices["sensory_all"],
        seed=seed,
    )
    bridge = SensorimotorBridge(data, env_name=env_name, dt_ms=dt_ms)

    if env_name == "cartpole":
        env = gym.make("CartPole-v1")
    elif env_name == "arena":
        env = DrosophilaArenaEnv(render_mode="rgb_array", seed=seed)
    else:
        raise ValueError(f"Unsupported env '{env_name}'. Expected 'cartpole' or 'arena'.")

    viz: Optional[BrainVisualizerHandle] = None
    if use_vis:
        viz = BrainVisualizerHandle(
            coords_um=data.coords_um,
            sensory_mask=data.masks["sensory_all"],
            motor_mask=data.masks["motor_all"],
            target_fps=target_fps,
            record_path=record_path,
            title=f"FlyWire v783 Closed-Loop ({env_name} | {engine.backend_name})",
            env_overlay_shape=((260, 260, 3) if env_name == "arena" else None),
        )

    obs, _ = env.reset(seed=seed)
    episode = 1
    episode_reward = 0.0
    total_rewards = []
    step_latencies_ms = []
    frame_latencies_ms = []
    spike_counts = []
    frame_period = 1.0 / float(target_fps)

    print(
        f"[closed_loop] Starting env={env_name}, backend={engine.backend_name}, "
        f"dt={dt_ms}ms, steps/frame={steps_per_frame}, vis={'on' if use_vis else 'off'}"
    )

    is_torch_gpu = engine.device.startswith("cuda")
    rates_gpu = (
        torch.zeros(data.num_neurons, dtype=torch.float32, device="cuda")
        if is_torch_gpu
        else None
    )
    frame_activity_gpu = (
        torch.zeros(data.num_neurons, dtype=torch.float32, device="cuda")
        if is_torch_gpu
        else None
    )
    motor_left_t = (
        torch.as_tensor(bridge.motor_left, dtype=torch.long, device="cuda")
        if is_torch_gpu
        else None
    )
    motor_right_t = (
        torch.as_tensor(bridge.motor_right, dtype=torch.long, device="cuda")
        if is_torch_gpu
        else None
    )
    sensory_idx_np = data.indices["sensory_all"]

    try:
        frame_activity = np.zeros(data.num_neurons, dtype=np.float32)
        for game_step in range(1, max_steps + 1):
            if viz is not None and not viz.is_alive:
                print("\n[closed_loop] Visualizer window closed; stopping.")
                break

            t_frame_start = time.perf_counter()
            rates_hz = bridge.encode_observation(obs)

            t_sim_start = time.perf_counter()
            total_frame_spikes = 0

            if is_torch_gpu:
                assert rates_gpu is not None and frame_activity_gpu is not None
                assert motor_left_t is not None and motor_right_t is not None
                rates_gpu.zero_()
                rates_gpu[sensory_idx_np] = torch.as_tensor(
                    rates_hz[sensory_idx_np], dtype=torch.float32, device="cuda"
                )
                frame_activity_gpu.zero_()
                left_counts = []
                right_counts = []
                for _ in range(steps_per_frame):
                    spk_t = engine.step(rates_hz=rates_gpu)
                    torch.maximum(frame_activity_gpu, spk_t, out=frame_activity_gpu)
                    left_counts.append(spk_t[motor_left_t].sum())
                    right_counts.append(spk_t[motor_right_t].sum())
                # Single D2H transfer per frame for SharedMemory visualization + counts
                l_vals = torch.stack(left_counts).cpu().numpy()
                r_vals = torch.stack(right_counts).cpu().numpy()
                for lv, rv in zip(l_vals, r_vals):
                    bridge.left_hist.append(int(lv))
                    bridge.right_hist.append(int(rv))
                np.copyto(frame_activity, frame_activity_gpu.cpu().numpy())
                total_frame_spikes = int(np.count_nonzero(frame_activity))
            else:
                frame_activity.fill(0.0)
                for _ in range(steps_per_frame):
                    spk = engine.step_numpy(rates_hz=rates_hz)
                    bridge.record_spikes(spk)
                    np.maximum(frame_activity, spk, out=frame_activity)
                    total_frame_spikes += int(np.count_nonzero(spk))

            sim_ms = (time.perf_counter() - t_sim_start) * 1000.0
            step_latencies_ms.append(sim_ms / steps_per_frame)
            spike_counts.append(total_frame_spikes)

            action, left_hz, right_hz = bridge.decode_action(obs)
            obs, reward, terminated, truncated, _ = env.step(action)
            episode_reward += float(reward)

            if viz is not None:
                viz.update_activity(frame_activity)
                if env_name == "arena":
                    arena_rgb = env.render()
                    if arena_rgb is not None:
                        viz.update_env_frame(arena_rgb)
                viz.update_telemetry(
                    sim_step_ms=sim_ms / steps_per_frame,
                    active_spikes=int(np.count_nonzero(frame_activity)),
                    sim_time_ms=game_step * steps_per_frame * dt_ms,
                    game_step=game_step,
                    game_score=episode_reward,
                    left_motor_hz=left_hz,
                    right_motor_hz=right_hz,
                )

            if terminated or truncated:
                total_rewards.append(episode_reward)
                obs, _ = env.reset()
                bridge.reset()
                engine.reset()
                episode += 1
                episode_reward = 0.0

            elapsed = time.perf_counter() - t_frame_start
            if use_vis and elapsed < frame_period:
                time.sleep(frame_period - elapsed)
            total_frame_ms = (time.perf_counter() - t_frame_start) * 1000.0
            frame_latencies_ms.append(total_frame_ms)

            if game_step % 15 == 0 or game_step == max_steps:
                fps_now = 1000.0 / max(np.mean(frame_latencies_ms[-30:]), 1e-3)
                print(
                    f"\r[Step {game_step:4d}/{max_steps} | Ep {episode:2d} | Score {episode_reward:5.1f}] "
                    f"SimStep: {step_latencies_ms[-1]:5.2f} ms | LoopFPS: {fps_now:5.1f} | "
                    f"Spikes/frame: {total_frame_spikes:5d} | Motor L/R: {left_hz:5.1f}/{right_hz:5.1f} Hz",
                    end="",
                    flush=True,
                )
        print()
    finally:
        env.close()
        if viz is not None:
            viz.close()

    if episode_reward > 0:
        total_rewards.append(episode_reward)

    summary = {
        "steps_completed": float(len(step_latencies_ms)),
        "mean_sim_step_ms": float(np.mean(step_latencies_ms)) if step_latencies_ms else 0.0,
        "p99_sim_step_ms": float(np.percentile(step_latencies_ms, 99)) if step_latencies_ms else 0.0,
        "mean_loop_fps": float(1000.0 / max(np.mean(frame_latencies_ms), 1e-6)) if frame_latencies_ms else 0.0,
        "mean_spikes_per_frame": float(np.mean(spike_counts)) if spike_counts else 0.0,
        "mean_episode_reward": float(np.mean(total_rewards)) if total_rewards else 0.0,
    }
    print(
        f"[closed_loop] Done | mean_step={summary['mean_sim_step_ms']:.3f} ms "
        f"(p99={summary['p99_sim_step_ms']:.3f} ms) | "
        f"mean_fps={summary['mean_loop_fps']:.1f} | "
        f"mean_reward={summary['mean_episode_reward']:.1f}"
    )
    return summary


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Real-time closed-loop Gymnasium + FlyWire v783 LIF + 3D OpenGL pipeline."
    )
    parser.add_argument(
        "--env",
        choices=("cartpole", "arena"),
        default="cartpole",
        help="Gymnasium environment ('cartpole' or 'arena').",
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "cpu", "scipy"),
        default="auto",
        help="Simulation backend ('cuda', 'cpu' [PyTorch CPU], 'scipy', or 'auto').",
    )
    parser.add_argument("--dt", type=float, default=0.1, help="LIF timestep in ms (0.1 or 1.0).")
    parser.add_argument(
        "--steps-per-frame",
        type=int,
        default=10,
        help="Number of LIF timesteps per 60 Hz environment frame.",
    )
    parser.add_argument("--fps", type=int, default=60, help="Target closed-loop & render FPS.")
    parser.add_argument("--max-steps", type=int, default=600, help="Total closed-loop frames to run.")
    parser.add_argument("--no-vis", action="store_true", help="Disable 3D OpenGL visualizer.")
    parser.add_argument(
        "--record",
        type=str,
        default=None,
        help="Optional video/GIF recording path (e.g. demo.mp4 or demo.gif).",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    mp.freeze_support()
    args = _parse_args()
    run_closed_loop(
        env_name=args.env,
        backend=args.device,
        dt_ms=args.dt,
        steps_per_frame=args.steps_per_frame,
        target_fps=args.fps,
        max_steps=args.max_steps,
        use_vis=not args.no_vis,
        record_path=args.record,
        seed=args.seed,
    )
