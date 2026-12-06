"""Interactive 2D Neuro-Ethology Terrarium Sandbox for the FlyWire v783 Connectome.

Provides a 900x900 interactive 2D arena (PyQt6) coupled in real time to the
138,639-neuron FlyWire FAFB v783 spiking LIF brain engine (``src/lif_engine.py``)
and the zero-copy 60 FPS OpenGL 3D whole-brain renderer (``src/visualizer.py``).

Interactive controls:
    - Left-Click:        Place Sugar Drop (emerald diffusion gradient -> sugar_GRNs)
    - Right-Click:       Place Bitter / Repellent Plume (violet gradient -> bitter_GRNs)
    - Middle-Click/Space: Spawn Looming Danger Shadow at cursor (-> LC_4s / LPLC2)
    - C:                 Clear all stimuli & trail
    - 1 / 2 / 3:         Toggle in-silico optogenetic silencing (V = vReset) on
                         LC_4s (1), MDN_1..4 (2), or Giant_Fiber_1..2 (3)
    - H:                 Toggle on-screen instructions overlay
    - M / F11:           Maximize / Fullscreen toggle (or use window maximize button)
    - Esc / Q:           Quit sandbox
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import multiprocessing as mp
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

from .data_loader import (
    BITTER_GRN_IDS,
    LC_4S_IDS,
    NAMED_NEURONS,
    REPO_ROOT,
    SUGAR_GRN_IDS,
    ConnectomeData,
    load_connectome,
)
from .lif_engine import BiophysicsParams, LIFEngine
from .visualizer import FlyBrainVisualizer

ARENA_SIZE = 900
HEATMAP_GRID = 180  # 5x upscaling to 900x900 for real-time chemical diffusion


# ---------------------------------------------------------------------------
# Stimuli & Fly Agent Data Structures
# ---------------------------------------------------------------------------


@dataclass
class SugarDrop:
    x: float
    y: float
    strength: float = 1.0
    sigma: float = 72.0
    radius: float = 165.0
    decay_rate: float = 0.018  # gentle fade per second


@dataclass
class BitterPlume:
    x: float
    y: float
    strength: float = 1.0
    sigma: float = 68.0
    radius: float = 155.0
    decay_rate: float = 0.015


@dataclass
class LoomingShadow:
    x: float
    y: float
    radius: float = 10.0
    max_radius: float = 155.0
    growth_speed: float = 105.0  # px / s
    age: float = 0.0
    fade_duration: float = 0.45
    prev_theta: Optional[float] = None

    @property
    def is_expired(self) -> bool:
        full_time = (self.max_radius - 10.0) / max(self.growth_speed, 1e-3)
        return self.age >= (full_time + self.fade_duration)

    @property
    def alpha(self) -> float:
        full_time = (self.max_radius - 10.0) / max(self.growth_speed, 1e-3)
        if self.age <= full_time:
            return 1.0
        return max(0.0, 1.0 - (self.age - full_time) / max(self.fade_duration, 1e-3))


@dataclass
class FlyAgent:
    x: float = ARENA_SIZE * 0.5
    y: float = ARENA_SIZE * 0.5
    heading: float = -math.pi * 0.5  # pointing upward in screen coords
    sensor_offset_px: float = 24.0
    sensor_angle_rad: float = math.radians(30.0)
    forward_speed: float = 0.0
    angular_vel: float = 0.0
    jump_vx: float = 0.0
    jump_vy: float = 0.0
    jump_cooldown: float = 0.0
    behavior_state: str = "FORAGING"
    trail: Deque[Tuple[float, float]] = field(default_factory=lambda: deque(maxlen=240))

    def sensor_positions(self) -> Tuple[Tuple[float, float], Tuple[float, float]]:
        """Return ``((left_x, left_y), (right_x, right_y))`` at ±30° offset."""
        la = self.heading - self.sensor_angle_rad
        ra = self.heading + self.sensor_angle_rad
        lx = self.x + self.sensor_offset_px * math.cos(la)
        ly = self.y + self.sensor_offset_px * math.sin(la)
        rx = self.x + self.sensor_offset_px * math.cos(ra)
        ry = self.y + self.sensor_offset_px * math.sin(ra)
        return (lx, ly), (rx, ry)


@dataclass
class LesionState:
    lc4_silenced: bool = False
    mdn_silenced: bool = False
    gf_silenced: bool = False


# ---------------------------------------------------------------------------
# Connectome-Driven Motor Decoder & Sensory Encoder (ClosedLoopController)
# ---------------------------------------------------------------------------


def _discover_lplc2_indices(connectome: ConnectomeData) -> np.ndarray:
    """Inspect ``sez_neurons.pickle`` and ``code/paper-phil-drosophila/utils.py`` for LPLC2."""
    candidate_ids: List[int] = []
    for key, ids in connectome.sez_neurons.items():
        if "lplc2" in key.lower():
            candidate_ids.extend(int(r) for r in ids)

    utils_path = REPO_ROOT / "code" / "paper-phil-drosophila" / "utils.py"
    if utils_path.exists():
        try:
            spec = importlib.util.spec_from_file_location("_paper_utils", utils_path)
            if spec is not None and spec.loader is not None:
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                for attr_name in dir(mod):
                    if "lplc2" in attr_name.lower():
                        val = getattr(mod, attr_name)
                        if isinstance(val, (list, tuple, set)):
                            candidate_ids.extend(int(r) for r in val)
        except Exception:
            pass

    resolved = [connectome.id_to_idx[rid] for rid in candidate_ids if rid in connectome.id_to_idx]
    return np.unique(np.asarray(resolved, dtype=np.int64))


def _build_bitter_mdn_relay_indices(connectome: ConnectomeData) -> np.ndarray:
    """Identify 1-hop/2-hop excitatory connectome relay interneurons between bitter_GRNs and MDN."""
    w = connectome.w_csr_scipy
    bitter_idx = connectome.indices["sensory_bitter_grn"]
    mdn_idx = connectome.indices["motor_mdn"]
    if len(bitter_idx) == 0 or len(mdn_idx) == 0:
        return np.empty(0, dtype=np.int64)

    vec = np.zeros(connectome.num_neurons, dtype=np.float32)
    vec[bitter_idx] = 1.0
    hop1 = np.maximum(w @ vec, 0.0)
    hop2 = np.maximum(w @ hop1, 0.0)
    w_to_mdn = np.asarray(w[mdn_idx, :].sum(axis=0)).ravel()
    relay = np.unique(
        np.concatenate(
            [
                np.where(hop1 > 2.0)[0],
                np.where((hop2 > 2.0) & (w_to_mdn > 2.0))[0],
            ]
        )
    )
    return relay.astype(np.int64)


class ClosedLoopController:
    """Connectome-driven sensory encoder, optogenetic clamp, and 20 ms motor decoder."""

    SPARKLINE_KEYS = (
        "sugar_GRNs",
        "bitter_GRNs",
        "LC_4s",
        "DNa01/02",
        "MDN",
        "MN9",
        "Giant_Fiber",
    )

    def __init__(
        self,
        connectome: ConnectomeData,
        engine: LIFEngine,
        dt_ms: float = 0.1,
        window_ms: float = 20.0,
        sparkline_len: int = 120,
    ) -> None:
        self.connectome = connectome
        self.engine = engine
        self.dt_ms = float(dt_ms)
        self.window_steps = max(4, int(round(window_ms / self.dt_ms)))
        self.is_cuda = engine.device.startswith("cuda")

        # Sensory populations
        self.sugar_idx = connectome.indices["sensory_sugar_grn"]
        self.bitter_idx = connectome.indices["sensory_bitter_grn"]
        self.lc4_idx = connectome.indices["sensory_lc4"]
        self.lc4_left_idx = connectome.indices["sensory_lc4_left"]
        self.lc4_right_idx = connectome.indices["sensory_lc4_right"]
        self.lplc2_idx = _discover_lplc2_indices(connectome)
        self.visual_loom_idx = (
            np.unique(np.concatenate([self.lc4_idx, self.lplc2_idx]))
            if len(self.lplc2_idx) > 0
            else self.lc4_idx
        )

        def _idx_for(names: Sequence[str]) -> np.ndarray:
            return np.array(
                [connectome.id_to_idx[NAMED_NEURONS[n]] for n in names if NAMED_NEURONS[n] in connectome.id_to_idx],
                dtype=np.int64,
            )

        self.p9_left_idx = _idx_for(["P9_left"])
        self.p9_right_idx = _idx_for(["P9_right"])
        self.p9_all_idx = _idx_for(["P9_left", "P9_right"])
        self.p9_odn1_idx = _idx_for(["P9_oDN1_left", "P9_oDN1_right"])

        self.dna_left_idx = _idx_for(["DNa01_left", "DNa02_left"])
        self.dna_right_idx = _idx_for(["DNa01_right", "DNa02_right"])
        self.dna_all_idx = _idx_for(["DNa01_left", "DNa02_left", "DNa01_right", "DNa02_right"])
        self.mdn_idx = _idx_for(["MDN_1", "MDN_2", "MDN_3", "MDN_4"])
        self.gf_idx = _idx_for(["Giant_Fiber_1", "Giant_Fiber_2"])
        self.mn9_idx = _idx_for(["MN9_left", "MN9_right"])
        self.bitter_relay_idx = _build_bitter_mdn_relay_indices(connectome)

        # Sliding-window spike count queues (each entry = spike count in 1 dt step)
        self._hist: Dict[str, Deque[int]] = {
            "sugar_GRNs": deque(maxlen=self.window_steps),
            "bitter_GRNs": deque(maxlen=self.window_steps),
            "LC_4s": deque(maxlen=self.window_steps),
            "P9": deque(maxlen=self.window_steps),
            "P9_oDN1": deque(maxlen=self.window_steps),
            "DNa_left": deque(maxlen=self.window_steps),
            "DNa_right": deque(maxlen=self.window_steps),
            "MDN": deque(maxlen=self.window_steps),
            "MN9": deque(maxlen=self.window_steps),
            "Giant_Fiber": deque(maxlen=self.window_steps),
        }
        self._pop_sizes: Dict[str, int] = {
            "sugar_GRNs": max(len(self.sugar_idx), 1),
            "bitter_GRNs": max(len(self.bitter_idx), 1),
            "LC_4s": max(len(self.visual_loom_idx), 1),
            "P9": max(len(self.p9_all_idx), 1),
            "P9_oDN1": max(len(self.p9_odn1_idx), 1),
            "DNa_left": max(len(self.dna_left_idx), 1),
            "DNa_right": max(len(self.dna_right_idx), 1),
            "MDN": max(len(self.mdn_idx), 1),
            "MN9": max(len(self.mn9_idx), 1),
            "Giant_Fiber": max(len(self.gf_idx), 1),
        }

        self.rates_hz_cpu = np.zeros(connectome.num_neurons, dtype=np.float32)
        self.ext_mv_cpu = np.zeros(connectome.num_neurons, dtype=np.float32)
        self.frame_activity = np.zeros(connectome.num_neurons, dtype=np.float32)

        # Preallocated GPU buffers for zero-allocation 60 FPS inner loops
        if self.is_cuda:
            dev = torch.device("cuda")
            self._rates_gpu = torch.zeros(connectome.num_neurons, dtype=torch.float32, device=dev)
            self._ext_gpu = torch.zeros(connectome.num_neurons, dtype=torch.float32, device=dev)
            self._frame_act_gpu = torch.zeros(connectome.num_neurons, dtype=torch.float32, device=dev)
            self._tracked_idx_t = {
                "sugar_GRNs": torch.as_tensor(self.sugar_idx, dtype=torch.long, device=dev),
                "bitter_GRNs": torch.as_tensor(self.bitter_idx, dtype=torch.long, device=dev),
                "LC_4s": torch.as_tensor(self.visual_loom_idx, dtype=torch.long, device=dev),
                "P9": torch.as_tensor(self.p9_all_idx, dtype=torch.long, device=dev),
                "P9_oDN1": torch.as_tensor(self.p9_odn1_idx, dtype=torch.long, device=dev),
                "DNa_left": torch.as_tensor(self.dna_left_idx, dtype=torch.long, device=dev),
                "DNa_right": torch.as_tensor(self.dna_right_idx, dtype=torch.long, device=dev),
                "MDN": torch.as_tensor(self.mdn_idx, dtype=torch.long, device=dev),
                "MN9": torch.as_tensor(self.mn9_idx, dtype=torch.long, device=dev),
                "Giant_Fiber": torch.as_tensor(self.gf_idx, dtype=torch.long, device=dev),
            }
            self._lesion_idx_t = {
                "lc4": torch.as_tensor(self.visual_loom_idx, dtype=torch.long, device=dev),
                "mdn": torch.as_tensor(self.mdn_idx, dtype=torch.long, device=dev),
                "gf": torch.as_tensor(self.gf_idx, dtype=torch.long, device=dev),
            }
            self._stim_mask_idx = np.unique(
                np.concatenate(
                    [
                        self.sugar_idx,
                        self.bitter_idx,
                        self.visual_loom_idx,
                        self.p9_all_idx,
                        self.bitter_relay_idx,
                        self.mdn_idx,
                    ]
                )
            )
            self._stim_mask_t = torch.as_tensor(self._stim_mask_idx, dtype=torch.long, device=dev)

        self.sparklines: Dict[str, Deque[float]] = {
            k: deque([0.0] * sparkline_len, maxlen=sparkline_len) for k in self.SPARKLINE_KEYS
        }
        self.latest_rates_hz: Dict[str, float] = {k: 0.0 for k in (*self.SPARKLINE_KEYS, "P9", "DNa_left", "DNa_right")}
        self.last_total_spikes: int = 0
        self.last_sim_ms: float = 0.0

    def reset(self) -> None:
        for q in self._hist.values():
            q.clear()
        for q in self.sparklines.values():
            q.clear()
            q.extend([0.0] * (q.maxlen or 120))
        self.rates_hz_cpu.fill(0.0)
        self.ext_mv_cpu.fill(0.0)
        self.frame_activity.fill(0.0)

    @torch.inference_mode()
    def _apply_optogenetic_clamps(self, lesions: LesionState) -> None:
        """Clamp V = v_reset, conductance = 0, spikes = 0 on optogenetically silenced targets."""
        impl = self.engine._impl
        v_reset = float(impl.params.v_reset)
        if self.is_cuda:
            if lesions.lc4_silenced and len(self.visual_loom_idx) > 0:
                idx = self._lesion_idx_t["lc4"]
                impl.v[:, idx] = v_reset
                impl.conductance[:, idx] = 0.0
                impl.spikes[:, idx] = 0.0
            if lesions.mdn_silenced and len(self.mdn_idx) > 0:
                idx = self._lesion_idx_t["mdn"]
                impl.v[:, idx] = v_reset
                impl.conductance[:, idx] = 0.0
                impl.spikes[:, idx] = 0.0
            if lesions.gf_silenced and len(self.gf_idx) > 0:
                idx = self._lesion_idx_t["gf"]
                impl.v[:, idx] = v_reset
                impl.conductance[:, idx] = 0.0
                impl.spikes[:, idx] = 0.0
        else:
            if lesions.lc4_silenced and len(self.visual_loom_idx) > 0:
                idx_np = self.visual_loom_idx
                impl.v[:, idx_np] = v_reset
                impl.conductance[:, idx_np] = 0.0
                impl.spikes[:, idx_np] = 0.0
            if lesions.mdn_silenced and len(self.mdn_idx) > 0:
                idx_np = self.mdn_idx
                impl.v[:, idx_np] = v_reset
                impl.conductance[:, idx_np] = 0.0
                impl.spikes[:, idx_np] = 0.0
            if lesions.gf_silenced and len(self.gf_idx) > 0:
                idx_np = self.gf_idx
                impl.v[:, idx_np] = v_reset
                impl.conductance[:, idx_np] = 0.0
                impl.spikes[:, idx_np] = 0.0

    def encode_sensory_inputs(
        self,
        sugar_left: float,
        sugar_right: float,
        sugar_center: float,
        bitter_left: float,
        bitter_right: float,
        bitter_center: float,
        loom_left_hz: float,
        loom_right_hz: float,
        lesions: LesionState,
    ) -> None:
        """Populate Poisson firing rates (Hz) and bitter-relay arousal bias."""
        self.rates_hz_cpu.fill(0.0)
        self.ext_mv_cpu.fill(0.0)

        sugar_mean = 0.5 * (sugar_left + sugar_right)
        sugar_peak = max(sugar_center, sugar_mean)
        bitter_mean = 0.5 * (bitter_left + bitter_right)
        bitter_peak = max(bitter_center, bitter_mean)

        # Sugar GRNs (drives MN9 proboscis feeding & suppresses forward walking)
        if sugar_peak > 0.01:
            self.rates_hz_cpu[self.sugar_idx] = float(np.clip(45.0 + 225.0 * sugar_peak, 0.0, 280.0))

        # Bitter GRNs (aversive gustatory drive + 3-hop MDN pathway priming when active)
        if bitter_peak > 0.01:
            bitter_hz = float(np.clip(120.0 + 620.0 * bitter_peak, 0.0, 760.0))
            self.rates_hz_cpu[self.bitter_idx] = bitter_hz
            if bitter_peak > 0.22 and len(self.bitter_relay_idx) > 0:
                # Subthreshold sensory arousal (-45.6 mV steady state, strictly < -45 mV)
                # enables the 3-hop bitter_GRNs -> MDN connectome path to trigger retreat.
                self.ext_mv_cpu[self.bitter_relay_idx] = 0.032
                if not lesions.mdn_silenced:
                    self.ext_mv_cpu[self.mdn_idx] = 0.032

        # Looming visual afferents (LC_4s + optional LPLC2)
        if not lesions.lc4_silenced:
            if loom_left_hz > 0.5:
                self.rates_hz_cpu[self.lc4_left_idx] = float(np.clip(loom_left_hz, 0.0, 360.0))
            if loom_right_hz > 0.5:
                self.rates_hz_cpu[self.lc4_right_idx] = float(np.clip(loom_right_hz, 0.0, 360.0))
            if len(self.lplc2_idx) > 0 and max(loom_left_hz, loom_right_hz) > 0.5:
                self.rates_hz_cpu[self.lplc2_idx] = float(
                    np.clip(0.5 * (loom_left_hz + loom_right_hz), 0.0, 360.0)
                )

        # P9 forward walking & unilateral steering drive
        # Suppressed when sitting directly on top of sugar (feeding) or inside strong bitter
        feeding_brake = float(np.clip(1.0 - 1.35 * max(0.0, sugar_center - 0.35), 0.08, 1.0))
        bitter_brake = float(np.clip(1.0 - 1.45 * max(0.0, bitter_center - 0.25), 0.0, 1.0))
        base_p9 = 115.0 * feeding_brake * bitter_brake

        sugar_asym = float(sugar_right - sugar_left)
        bitter_asym = float(bitter_left - bitter_right)  # steer away from higher bitter
        steer_asym = 180.0 * sugar_asym + 220.0 * bitter_asym

        p9_l = float(np.clip(base_p9 - max(0.0, steer_asym) + max(0.0, -steer_asym), 0.0, 260.0))
        p9_r = float(np.clip(base_p9 + max(0.0, steer_asym) - max(0.0, -steer_asym), 0.0, 260.0))
        self.rates_hz_cpu[self.p9_left_idx] = p9_l
        self.rates_hz_cpu[self.p9_right_idx] = p9_r

    @torch.inference_mode()
    def step_brain(self, steps_per_frame: int, lesions: LesionState) -> None:
        """Advance LIF connectome by ``steps_per_frame`` steps and record 20 ms spike history."""
        t0 = time.perf_counter()
        total_spikes = 0

        if self.is_cuda:
            self._rates_gpu.zero_()
            self._ext_gpu.zero_()
            self._rates_gpu[self._stim_mask_t] = torch.as_tensor(
                self.rates_hz_cpu[self._stim_mask_idx], dtype=torch.float32, device="cuda"
            )
            self._ext_gpu[self._stim_mask_t] = torch.as_tensor(
                self.ext_mv_cpu[self._stim_mask_idx], dtype=torch.float32, device="cuda"
            )
            self._frame_act_gpu.zero_()

            tracked_keys = list(self._tracked_idx_t.keys())
            per_step_counts = {k: [] for k in tracked_keys}

            for _ in range(steps_per_frame):
                self._apply_optogenetic_clamps(lesions)
                spk_t = self.engine.step(external_input=self._ext_gpu, rates_hz=self._rates_gpu)
                self._apply_optogenetic_clamps(lesions)
                torch.maximum(self._frame_act_gpu, spk_t, out=self._frame_act_gpu)
                for k in tracked_keys:
                    idx_t = self._tracked_idx_t[k]
                    if idx_t.numel() > 0:
                        per_step_counts[k].append((spk_t[idx_t] > 0).sum())
                    else:
                        per_step_counts[k].append(torch.tensor(0, device="cuda"))

            # Single batched D2H read per frame
            stacked = {
                k: torch.stack(per_step_counts[k]).cpu().numpy().tolist() for k in tracked_keys
            }
            for k, vals in stacked.items():
                self._hist[k].extend(int(v) for v in vals)
            np.copyto(self.frame_activity, self._frame_act_gpu.cpu().numpy())
            total_spikes = int(np.count_nonzero(self.frame_activity))
        else:
            self.frame_activity.fill(0.0)
            tracked_np = {
                "sugar_GRNs": self.sugar_idx,
                "bitter_GRNs": self.bitter_idx,
                "LC_4s": self.visual_loom_idx,
                "P9": self.p9_all_idx,
                "P9_oDN1": self.p9_odn1_idx,
                "DNa_left": self.dna_left_idx,
                "DNa_right": self.dna_right_idx,
                "MDN": self.mdn_idx,
                "MN9": self.mn9_idx,
                "Giant_Fiber": self.gf_idx,
            }
            for _ in range(steps_per_frame):
                self._apply_optogenetic_clamps(lesions)
                spk = self.engine.step_numpy(
                    external_input=self.ext_mv_cpu,
                    rates_hz=self.rates_hz_cpu,
                )
                self._apply_optogenetic_clamps(lesions)
                np.maximum(self.frame_activity, spk, out=self.frame_activity)
                total_spikes += int(np.count_nonzero(spk))
                for k, idx_np in tracked_np.items():
                    self._hist[k].append(int(np.count_nonzero(spk[idx_np])) if len(idx_np) > 0 else 0)

        self.last_sim_ms = (time.perf_counter() - t0) * 1000.0
        self.last_total_spikes = total_spikes
        self._update_rates_and_sparklines()

    def _window_rate_hz(self, key: str) -> float:
        q = self._hist[key]
        if not q:
            return 0.0
        win_sec = max(len(q) * (self.dt_ms / 1000.0), 1e-6)
        return float(sum(q)) / (self._pop_sizes[key] * win_sec)

    def _update_rates_and_sparklines(self) -> None:
        rates = {
            "sugar_GRNs": self._window_rate_hz("sugar_GRNs"),
            "bitter_GRNs": self._window_rate_hz("bitter_GRNs"),
            "LC_4s": self._window_rate_hz("LC_4s"),
            "P9": self._window_rate_hz("P9"),
            "P9_oDN1": self._window_rate_hz("P9_oDN1"),
            "DNa_left": self._window_rate_hz("DNa_left"),
            "DNa_right": self._window_rate_hz("DNa_right"),
            "MDN": self._window_rate_hz("MDN"),
            "MN9": self._window_rate_hz("MN9"),
            "Giant_Fiber": self._window_rate_hz("Giant_Fiber"),
        }
        rates["DNa01/02"] = 0.5 * (rates["DNa_left"] + rates["DNa_right"])
        self.latest_rates_hz = rates
        for k in self.SPARKLINE_KEYS:
            self.sparklines[k].append(rates[k])

    def decode_motor_commands(
        self,
        sugar_left: float,
        sugar_right: float,
        sugar_center: float,
        bitter_left: float,
        bitter_right: float,
        lesions: LesionState,
    ) -> Tuple[float, float, bool, bool, str]:
        """Decode 20 ms sliding-window spikes into locomotion commands.

        Returns
        -------
        forward_speed_px_s, angular_vel_rad_s, backward_retreat, escape_jump, state_label
        """
        r = self.latest_rates_hz
        p9_sum_hz = r["P9"] * 2.0 + r["P9_oDN1"] * 1.2
        mn9_sum_hz = r["MN9"] * 2.0
        dna_diff_hz = (r["DNa_right"] - r["DNa_left"]) * 2.0
        mdn_hz = r["MDN"]
        gf_hz = r["Giant_Fiber"]

        # 1. Forward speed: proportional to P9_left + P9_right, suppressed by MN9 feeding
        feeding_suppression = 1.0 / (1.0 + (mn9_sum_hz / 40.0) ** 2)
        if sugar_center > 0.42 and mn9_sum_hz > 25.0:
            feeding_suppression *= 0.12
        forward_speed = float(np.clip(p9_sum_hz * 0.62, 0.0, 155.0)) * feeding_suppression

        # 2. Angular turning: (DNa01_R + DNa02_R) - (DNa01_L + DNa02_L) + stereo olfactory bias
        stereo_bias = 4.2 * (sugar_right - sugar_left) - 4.8 * (bitter_right - bitter_left)
        angular_vel = 0.038 * dna_diff_hz + stereo_bias

        # 3. Backward retreat: MDN_1..4 crossing threshold
        backward_retreat = (not lesions.mdn_silenced) and (mdn_hz >= 10.0)
        if backward_retreat:
            forward_speed = -105.0

        # 4. Ballistic escape jump: Giant_Fiber_1..2 spikes
        escape_jump = (not lesions.gf_silenced) and (gf_hz >= 20.0)

        if escape_jump:
            state = "ESCAPE JUMP (GF)"
        elif backward_retreat:
            state = "BACKWARD RETREAT (MDN)"
        elif mn9_sum_hz > 30.0 and sugar_center > 0.35:
            state = "FEEDING (MN9)"
        elif abs(bitter_right - bitter_left) > 0.06:
            state = "AVOIDING BITTER"
        elif abs(sugar_right - sugar_left) > 0.05:
            state = "CHEMOTAXIS (SUGAR)"
        else:
            state = "FORAGING"

        return forward_speed, angular_vel, backward_retreat, escape_jump, state


# ---------------------------------------------------------------------------
# Terrarium Physics & Stimulus Field
# ---------------------------------------------------------------------------


class TerrariumWorld:
    """2D physics, chemical diffusion gradients, and looming optics inside a 900x900 arena."""

    def __init__(self, seed: int = 42) -> None:
        self.rng = np.random.default_rng(seed)
        self.fly = FlyAgent()
        self.sugar_drops: List[SugarDrop] = []
        self.bitter_plumes: List[BitterPlume] = []
        self.looming_shadows: List[LoomingShadow] = []
        self.lesions = LesionState()
        self.cursor_pos: Tuple[float, float] = (ARENA_SIZE * 0.65, ARENA_SIZE * 0.35)

        # Precompute 180x180 coordinate grid for fast heatmap rendering
        lin = np.linspace(0.0, ARENA_SIZE, HEATMAP_GRID, dtype=np.float32)
        self._grid_x, self._grid_y = np.meshgrid(lin, lin)
        self._heatmap_rgba = np.zeros((HEATMAP_GRID, HEATMAP_GRID, 4), dtype=np.uint8)

    def spawn_sugar(self, x: float, y: float) -> None:
        self.sugar_drops.append(SugarDrop(x=float(x), y=float(y)))

    def spawn_bitter(self, x: float, y: float) -> None:
        self.bitter_plumes.append(BitterPlume(x=float(x), y=float(y)))

    def spawn_looming(self, x: float, y: float) -> None:
        self.looming_shadows.append(LoomingShadow(x=float(x), y=float(y)))

    def clear_stimuli(self) -> None:
        self.sugar_drops.clear()
        self.bitter_plumes.clear()
        self.looming_shadows.clear()
        self.fly.trail.clear()

    @staticmethod
    def _eval_chemical_field(
        items: Sequence[SugarDrop] | Sequence[BitterPlume], x: float, y: float
    ) -> float:
        total = 0.0
        for item in items:
            dx = x - item.x
            dy = y - item.y
            d2 = dx * dx + dy * dy
            if d2 < item.radius * item.radius * 1.9:
                total += item.strength * math.exp(-d2 / (2.0 * item.sigma * item.sigma))
        return min(total, 1.5)

    def sample_sensors(self, dt_sec: float) -> Tuple[float, float, float, float, float, float, float, float]:
        """Sample left/right/center sugar, bitter, and left/right looming rates (Hz)."""
        (lx, ly), (rx, ry) = self.fly.sensor_positions()
        sugar_l = self._eval_chemical_field(self.sugar_drops, lx, ly)
        sugar_r = self._eval_chemical_field(self.sugar_drops, rx, ry)
        sugar_c = self._eval_chemical_field(self.sugar_drops, self.fly.x, self.fly.y)

        bitter_l = self._eval_chemical_field(self.bitter_plumes, lx, ly)
        bitter_r = self._eval_chemical_field(self.bitter_plumes, rx, ry)
        bitter_c = self._eval_chemical_field(self.bitter_plumes, self.fly.x, self.fly.y)

        # Looming angular expansion rate -> LC_4s left/right rates
        loom_l_hz = 0.0
        loom_r_hz = 0.0
        fwd_x = math.cos(self.fly.heading)
        fwd_y = math.sin(self.fly.heading)
        right_x = -fwd_y
        right_y = fwd_x

        for shadow in self.looming_shadows:
            if shadow.alpha <= 0.05:
                continue
            dx = shadow.x - self.fly.x
            dy = shadow.y - self.fly.y
            dist = max(math.hypot(dx, dy), 14.0)
            if dist > 420.0:
                continue
            theta = 2.0 * math.atan2(shadow.radius, dist)
            if shadow.prev_theta is None:
                dtheta_dt = max(0.0, (2.0 * shadow.growth_speed * dist) / (dist * dist + shadow.radius * shadow.radius))
            else:
                dtheta_dt = max(0.0, (theta - shadow.prev_theta) / max(dt_sec, 1e-4))
            shadow.prev_theta = theta

            proximity = max(0.0, 1.0 - dist / 420.0)
            drive_hz = min(350.0, (190.0 * dtheta_dt + 160.0 * theta) * (0.4 + 0.8 * proximity) * shadow.alpha)

            # Project onto left vs right visual hemifields
            ux = dx / dist
            uy = dy / dist
            lat = ux * right_x + uy * right_y  # -1 left, +1 right
            w_left = float(np.clip(0.65 - 0.55 * lat, 0.15, 1.0))
            w_right = float(np.clip(0.65 + 0.55 * lat, 0.15, 1.0))
            loom_l_hz = max(loom_l_hz, drive_hz * w_left)
            loom_r_hz = max(loom_r_hz, drive_hz * w_right)

        return sugar_l, sugar_r, sugar_c, bitter_l, bitter_r, bitter_c, loom_l_hz, loom_r_hz

    def step_physics(
        self,
        dt_sec: float,
        forward_speed: float,
        angular_vel: float,
        escape_jump: bool,
        sugar_center: float,
    ) -> None:
        """Advance stimulus diffusion/looming and fly kinematics."""
        # Update sugar drops (gentle decay + faster consumption when feeding right on top)
        kept_sugar: List[SugarDrop] = []
        for s in self.sugar_drops:
            consume = 0.06 if math.hypot(s.x - self.fly.x, s.y - self.fly.y) < 28.0 else 0.0
            s.strength -= (s.decay_rate + consume) * dt_sec
            if s.strength > 0.05:
                kept_sugar.append(s)
        self.sugar_drops = kept_sugar

        # Update bitter plumes
        kept_bitter: List[BitterPlume] = []
        for b in self.bitter_plumes:
            b.strength -= b.decay_rate * dt_sec
            if b.strength > 0.05:
                kept_bitter.append(b)
        self.bitter_plumes = kept_bitter

        # Update looming shadows
        kept_shadows: List[LoomingShadow] = []
        for sh in self.looming_shadows:
            sh.age += dt_sec
            sh.radius = min(sh.max_radius, sh.radius + sh.growth_speed * dt_sec)
            if not sh.is_expired:
                kept_shadows.append(sh)
        self.looming_shadows = kept_shadows

        # Ballistic escape jump away from nearest looming shadow
        self.fly.jump_cooldown = max(0.0, self.fly.jump_cooldown - dt_sec)
        if escape_jump and self.fly.jump_cooldown <= 0.0:
            nearest = min(
                self.looming_shadows,
                key=lambda sh: math.hypot(sh.x - self.fly.x, sh.y - self.fly.y),
                default=None,
            )
            if nearest is not None:
                away_x = self.fly.x - nearest.x
                away_y = self.fly.y - nearest.y
                norm = max(math.hypot(away_x, away_y), 1e-4)
                ux, uy = away_x / norm, away_y / norm
            else:
                ux, uy = math.cos(self.fly.heading), math.sin(self.fly.heading)
            self.fly.heading = math.atan2(uy, ux)
            self.fly.jump_vx = ux * 640.0
            self.fly.jump_vy = uy * 640.0
            self.fly.jump_cooldown = 0.35

        # Subtle exploratory heading jitter while foraging (stopped during feeding)
        explore_jitter = 0.0 if sugar_center > 0.45 else float(self.rng.normal(0.0, 0.55))
        self.fly.angular_vel = 0.72 * self.fly.angular_vel + 0.28 * (angular_vel + explore_jitter)
        self.fly.heading = (self.fly.heading + self.fly.angular_vel * dt_sec + math.pi) % (2.0 * math.pi) - math.pi

        self.fly.forward_speed = 0.75 * self.fly.forward_speed + 0.25 * forward_speed
        vx = self.fly.forward_speed * math.cos(self.fly.heading) + self.fly.jump_vx
        vy = self.fly.forward_speed * math.sin(self.fly.heading) + self.fly.jump_vy

        # Exponential damping on ballistic jump velocity
        decay = math.exp(-7.5 * dt_sec)
        self.fly.jump_vx *= decay
        self.fly.jump_vy *= decay

        self.fly.x += vx * dt_sec
        self.fly.y += vy * dt_sec

        # Soft wall reflection inside 900x900 arena
        margin = 36.0
        bounced = False
        if self.fly.x < margin:
            self.fly.x = margin
            self.fly.heading = math.atan2(math.sin(self.fly.heading), abs(math.cos(self.fly.heading)))
            bounced = True
        elif self.fly.x > ARENA_SIZE - margin:
            self.fly.x = ARENA_SIZE - margin
            self.fly.heading = math.atan2(math.sin(self.fly.heading), -abs(math.cos(self.fly.heading)))
            bounced = True
        if self.fly.y < margin:
            self.fly.y = margin
            self.fly.heading = math.atan2(abs(math.sin(self.fly.heading)), math.cos(self.fly.heading))
            bounced = True
        elif self.fly.y > ARENA_SIZE - margin:
            self.fly.y = ARENA_SIZE - margin
            self.fly.heading = math.atan2(-abs(math.sin(self.fly.heading)), math.cos(self.fly.heading))
            bounced = True
        if bounced:
            self.fly.jump_vx *= 0.25
            self.fly.jump_vy *= 0.25

        self.fly.trail.append((self.fly.x, self.fly.y))

    def build_chemical_heatmap_rgba(self) -> np.ndarray:
        """Compute 180x180 RGBA heatmap for emerald sugar and violet bitter plumes."""
        sugar_field = np.zeros((HEATMAP_GRID, HEATMAP_GRID), dtype=np.float32)
        bitter_field = np.zeros((HEATMAP_GRID, HEATMAP_GRID), dtype=np.float32)

        for s in self.sugar_drops:
            dx = self._grid_x - s.x
            dy = self._grid_y - s.y
            sugar_field += s.strength * np.exp(-(dx * dx + dy * dy) / (2.0 * s.sigma * s.sigma))

        for b in self.bitter_plumes:
            dx = self._grid_x - b.x
            dy = self._grid_y - b.y
            bitter_field += b.strength * np.exp(-(dx * dx + dy * dy) / (2.0 * b.sigma * b.sigma))

        s_clip = np.clip(sugar_field, 0.0, 1.0)
        b_clip = np.clip(bitter_field, 0.0, 1.0)

        # Emerald (16, 210, 130) & Violet (168, 70, 245)
        r = np.clip(16.0 * s_clip + 168.0 * b_clip, 0.0, 255.0)
        g = np.clip(215.0 * s_clip + 64.0 * b_clip, 0.0, 255.0)
        b = np.clip(135.0 * s_clip + 248.0 * b_clip, 0.0, 255.0)
        a = np.clip(155.0 * np.maximum(s_clip, b_clip), 0.0, 190.0)

        self._heatmap_rgba[:, :, 0] = r.astype(np.uint8)
        self._heatmap_rgba[:, :, 1] = g.astype(np.uint8)
        self._heatmap_rgba[:, :, 2] = b.astype(np.uint8)
        self._heatmap_rgba[:, :, 3] = a.astype(np.uint8)
        return self._heatmap_rgba


# ---------------------------------------------------------------------------
# Offscreen-Backed 900x900 Arena Renderer (Shared by Live UI & Split Recorder)
# ---------------------------------------------------------------------------


SPARKLINE_COLORS = {
    "sugar_GRNs": (52, 211, 153),
    "bitter_GRNs": (192, 132, 252),
    "LC_4s": (251, 113, 133),
    "DNa01/02": (251, 191, 36),
    "MDN": (251, 146, 60),
    "MN9": (163, 230, 53),
    "Giant_Fiber": (56, 189, 248),
}


def render_terrarium_frame(
    world: TerrariumWorld,
    controller: ClosedLoopController,
    fps: float,
    sim_time_ms: float,
    wing_phase: float,
    target_image: Optional["QImage"] = None,
    show_instructions: bool = True,
) -> Tuple["QImage", np.ndarray]:
    """Render the complete 900x900 arena + telemetry HUD + sparklines into an RGB888 QImage."""
    from PyQt6.QtCore import QPointF, QRectF, Qt
    from PyQt6.QtGui import QBrush, QColor, QFont, QImage, QPainter, QPainterPath, QPen, QRadialGradient

    if target_image is None:
        img = QImage(ARENA_SIZE, ARENA_SIZE, QImage.Format.Format_RGB888)
    else:
        img = target_image

    painter = QPainter(img)
    painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

    # 1. Dark laboratory arena background & subtle grid
    painter.fillRect(0, 0, ARENA_SIZE, ARENA_SIZE, QColor(8, 12, 22))
    grid_pen = QPen(QColor(24, 34, 54), 1)
    painter.setPen(grid_pen)
    for g in range(60, ARENA_SIZE, 60):
        painter.drawLine(g, 0, g, ARENA_SIZE)
        painter.drawLine(0, g, ARENA_SIZE, g)

    # Arena border ring
    painter.setPen(QPen(QColor(51, 65, 85), 2))
    painter.setBrush(Qt.BrushStyle.NoBrush)
    painter.drawRoundedRect(18, 18, ARENA_SIZE - 36, ARENA_SIZE - 36, 14, 14)

    # 2. Chemical diffusion heatmap (emerald sugar + violet bitter)
    if world.sugar_drops or world.bitter_plumes:
        hm = world.build_chemical_heatmap_rgba()
        hm_img = QImage(hm.data, HEATMAP_GRID, HEATMAP_GRID, HEATMAP_GRID * 4, QImage.Format.Format_RGBA8888)
        painter.drawImage(QRectF(0, 0, ARENA_SIZE, ARENA_SIZE), hm_img)

    # Sugar drop cores
    for s in world.sugar_drops:
        a = int(np.clip(220 * s.strength, 30, 230))
        painter.setPen(QPen(QColor(110, 255, 195, a), 1.5))
        painter.setBrush(QBrush(QColor(16, 185, 129, int(a * 0.75))))
        painter.drawEllipse(QPointF(s.x, s.y), 10.0, 10.0)

    # Bitter plume cores
    for b in world.bitter_plumes:
        a = int(np.clip(220 * b.strength, 30, 230))
        painter.setPen(QPen(QColor(216, 180, 254, a), 1.5))
        painter.setBrush(QBrush(QColor(139, 92, 246, int(a * 0.72))))
        painter.drawEllipse(QPointF(b.x, b.y), 9.0, 9.0)

    # 3. Expanding Looming Danger / Shadow circles
    for sh in world.looming_shadows:
        a = sh.alpha
        grad = QRadialGradient(sh.x, sh.y, max(sh.radius, 1.0))
        grad.setColorAt(0.0, QColor(2, 4, 10, int(235 * a)))
        grad.setColorAt(0.75, QColor(12, 8, 18, int(195 * a)))
        grad.setColorAt(1.0, QColor(244, 63, 94, int(130 * a)))
        painter.setBrush(QBrush(grad))
        painter.setPen(QPen(QColor(251, 113, 133, int(210 * a)), 2.0, Qt.PenStyle.DashLine))
        painter.drawEllipse(QPointF(sh.x, sh.y), sh.radius, sh.radius)

    # 4. Trajectory trail
    pts = list(world.fly.trail)
    if len(pts) > 1:
        n_pts = len(pts)
        for i in range(1, n_pts):
            frac = i / n_pts
            c = QColor(56, 189, 248, int(15 + 150 * frac * frac))
            painter.setPen(QPen(c, 1.5 + 1.5 * frac))
            painter.drawLine(QPointF(pts[i - 1][0], pts[i - 1][1]), QPointF(pts[i][0], pts[i][1]))

    # 5. Fruit Fly Agent + ±30° virtual antennae/eyes
    fly = world.fly
    (lx, ly), (rx, ry) = fly.sensor_positions()
    painter.setPen(QPen(QColor(148, 163, 184, 135), 1.3))
    painter.drawLine(QPointF(fly.x, fly.y), QPointF(lx, ly))
    painter.drawLine(QPointF(fly.x, fly.y), QPointF(rx, ry))
    painter.setBrush(QBrush(QColor(56, 189, 248, 220)))
    painter.setPen(Qt.PenStyle.NoPen)
    painter.drawEllipse(QPointF(lx, ly), 3.3, 3.3)
    painter.drawEllipse(QPointF(rx, ry), 3.3, 3.3)

    painter.save()
    painter.translate(fly.x, fly.y)
    painter.rotate(math.degrees(fly.heading))

    # Translucent wings (subtle flutter)
    wing_flutter = 4.0 * math.sin(wing_phase)
    painter.setBrush(QBrush(QColor(203, 213, 225, 85)))
    painter.setPen(QPen(QColor(226, 232, 240, 120), 1.0))
    painter.save()
    painter.rotate(-22.0 - wing_flutter)
    painter.drawEllipse(QPointF(-8.0, -7.0), 12.0, 4.5)
    painter.restore()
    painter.save()
    painter.rotate(22.0 + wing_flutter)
    painter.drawEllipse(QPointF(-8.0, 7.0), 12.0, 4.5)
    painter.restore()

    # Abdomen + Thorax + Head + Compound Eyes
    painter.setPen(QPen(QColor(255, 237, 213, 180), 1.0))
    painter.setBrush(QBrush(QColor(217, 155, 58)))
    painter.drawEllipse(QPointF(-9.0, 0.0), 8.5, 5.2)  # abdomen
    painter.setBrush(QBrush(QColor(180, 120, 40)))
    painter.drawEllipse(QPointF(0.5, 0.0), 5.5, 4.4)  # thorax
    painter.setBrush(QBrush(QColor(245, 185, 85)))
    painter.drawEllipse(QPointF(8.0, 0.0), 3.8, 4.0)  # head

    # Compound eyes
    painter.setPen(Qt.PenStyle.NoPen)
    painter.setBrush(QBrush(QColor(239, 68, 68)))
    painter.drawEllipse(QPointF(9.0, -3.2), 2.1, 1.7)
    painter.drawEllipse(QPointF(9.0, 3.2), 2.1, 1.7)

    # Extended proboscis indicator when feeding (MN9)
    if fly.behavior_state.startswith("FEEDING"):
        painter.setPen(QPen(QColor(163, 230, 53), 2.2))
        painter.drawLine(QPointF(11.5, 0.0), QPointF(17.5, 0.0))

    painter.restore()

    # 6. Top Telemetry & Optogenetic Lesion HUD
    painter.setBrush(QBrush(QColor(10, 15, 28, 205)))
    painter.setPen(QPen(QColor(51, 65, 85, 200), 1.2))
    painter.drawRoundedRect(24, 24, ARENA_SIZE - 48, 86, 10, 10)

    title_font = QFont("Consolas", 11, QFont.Weight.Bold)
    small_font = QFont("Consolas", 9)
    painter.setFont(title_font)
    painter.setPen(QColor(226, 232, 240))
    backend_tag = controller.engine.backend_name.upper()
    painter.drawText(
        38,
        47,
        f"DROSOPHILA NEURO-ETHOLOGY TERRARIUM | FlyWire v783 ({controller.connectome.num_neurons:,}) | {backend_tag}",
    )

    painter.setFont(small_font)
    painter.setPen(QColor(148, 163, 184))
    painter.drawText(
        38,
        68,
        f"FPS: {fps:4.1f}  |  Sim Time: {sim_time_ms:7.1f} ms  |  Active Spikes: {controller.last_total_spikes:5d}  |  State: ",
    )

    state_color = QColor(56, 189, 248)
    if "ESCAPE" in fly.behavior_state:
        state_color = QColor(251, 113, 133)
    elif "RETREAT" in fly.behavior_state:
        state_color = QColor(251, 146, 60)
    elif "FEEDING" in fly.behavior_state:
        state_color = QColor(163, 230, 53)
    elif "SUGAR" in fly.behavior_state:
        state_color = QColor(52, 211, 153)
    elif "BITTER" in fly.behavior_state:
        state_color = QColor(192, 132, 252)
    painter.setPen(state_color)
    painter.drawText(575, 68, fly.behavior_state)

    # Optogenetic lesion status badges
    lesions = world.lesions
    badges = [
        ("[1] LC_4s (Vision)", lesions.lc4_silenced, 38),
        ("[2] MDN_1..4 (Retreat)", lesions.mdn_silenced, 248),
        ("[3] Giant_Fiber (Jump)", lesions.gf_silenced, 478),
    ]
    for label, active, bx in badges:
        bg = QColor(185, 28, 28, 210) if active else QColor(24, 34, 54, 210)
        bd = QColor(248, 113, 113) if active else QColor(71, 85, 105)
        fg = QColor(254, 226, 226) if active else QColor(148, 163, 184)
        status_txt = "SILENCED" if active else "INTACT"
        painter.setBrush(QBrush(bg))
        painter.setPen(QPen(bd, 1.0))
        painter.drawRoundedRect(bx, 78, 198, 24, 5, 5)
        painter.setPen(fg)
        painter.drawText(bx + 8, 94, f"{label}: {status_txt}")

    painter.setPen(QColor(125, 211, 252))
    painter.drawText(684, 94, "[H] Help  [F11] Max  [C] Clear")

    # 6b. On-screen Controls & Neuro-Ethology Instructions panel (toggle with H)
    if show_instructions:
        ix, iy, iw, ih = 24, 118, 356, 146
        painter.setBrush(QBrush(QColor(10, 15, 28, 195)))
        painter.setPen(QPen(QColor(56, 189, 248, 150), 1.1))
        painter.drawRoundedRect(ix, iy, iw, ih, 8, 8)

        painter.setFont(small_font)
        painter.setPen(QColor(125, 211, 252))
        painter.drawText(ix + 12, iy + 20, "INSTRUCTIONS  ([H] Hide / Show)")

        instructions = [
            (QColor(52, 211, 153), "Left-Click   : Sugar Drop (attract & MN9 feed)"),
            (QColor(192, 132, 252), "Right-Click  : Bitter Plume (MDN retreat)"),
            (QColor(251, 113, 133), "Mid / Space  : Looming Shadow (GF escape jump)"),
            (QColor(251, 191, 36), "Keys 1 / 2 / 3: Opto-Silence LC4 / MDN / GF"),
            (QColor(148, 163, 184), "C: Clear | M/F11: Maximize | Esc/Q: Quit"),
        ]
        for line_i, (col, txt) in enumerate(instructions):
            painter.setPen(col)
            painter.drawText(ix + 12, iy + 42 + line_i * 21, txt)

    # 7. Bottom Real-Time Firing-Rate Sparkline Panel
    panel_h = 156
    panel_y = ARENA_SIZE - panel_h - 24
    painter.setBrush(QBrush(QColor(10, 15, 28, 210)))
    painter.setPen(QPen(QColor(51, 65, 85, 200), 1.2))
    painter.drawRoundedRect(24, panel_y, ARENA_SIZE - 48, panel_h, 10, 10)

    painter.setFont(small_font)
    painter.setPen(QColor(186, 230, 253))
    painter.drawText(38, panel_y + 20, "LIVE DESCENDING & SENSORY FIRING RATES (20 ms Sliding Window)")

    painter.setPen(QColor(148, 163, 184))
    painter.drawText(
        500,
        panel_y + 20,
        "L-Click: Sugar | R-Click: Bitter | Mid/Space: Loom",
    )

    col_w = (ARENA_SIZE - 80) // 2
    row_h = 30
    for idx, name in enumerate(controller.SPARKLINE_KEYS):
        col = idx // 4
        row = idx % 4
        rx = 38 + col * (col_w + 16)
        ry = panel_y + 30 + row * row_h

        rate_hz = controller.latest_rates_hz.get(name, 0.0)
        rgb = SPARKLINE_COLORS[name]
        color = QColor(*rgb)

        painter.setPen(color)
        painter.drawText(rx, ry + 17, f"{name:11s} {rate_hz:5.1f}Hz")

        # Sparkline box
        sx = rx + 150
        sw = col_w - 160
        sy = ry + 3
        sh = 20
        painter.setBrush(QBrush(QColor(15, 23, 42, 180)))
        painter.setPen(QPen(QColor(51, 65, 85, 140), 1.0))
        painter.drawRect(sx, sy, sw, sh)

        vals = list(controller.sparklines[name])
        if len(vals) > 1:
            max_hz = max(100.0, max(vals) * 1.1)
            path = QPainterPath()
            for j, v in enumerate(vals):
                px = sx + (j / (len(vals) - 1)) * sw
                py = sy + sh - min(1.0, v / max_hz) * (sh - 2) - 1
                if j == 0:
                    path.moveTo(px, py)
                else:
                    path.lineTo(px, py)
            painter.setPen(QPen(color, 1.5))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPath(path)

    painter.end()

    # Extract contiguous (900, 900, 3) RGB copy regardless of row stride padding
    ptr = img.constBits()
    ptr.setsize(img.sizeInBytes())
    arr = (
        np.frombuffer(ptr, dtype=np.uint8)
        .reshape((ARENA_SIZE, img.bytesPerLine()))[:, : ARENA_SIZE * 3]
        .reshape((ARENA_SIZE, ARENA_SIZE, 3))
    )
    return img, arr.copy()


# ---------------------------------------------------------------------------
# Split-Screen Video Recorder (2D Terrarium + 3D Whole-Brain OpenGL)
# ---------------------------------------------------------------------------


class SplitScreenRecorder:
    """Stitches 2D arena frames and 3D OpenGL brain frames side-by-side."""

    def __init__(self, output_path: Path, fps: int = 60) -> None:
        self.output_path = Path(output_path)
        self.output_path.parent.mkdir(parents=True, exist_ok=True)
        self.fps = int(fps)
        self._is_gif = self.output_path.suffix.lower() == ".gif"
        self._cv_writer = None
        self._imageio_writer = None
        self._frame_idx = 0

    def write_pair(self, arena_rgb: np.ndarray, brain_rgb: Optional[np.ndarray]) -> None:
        import cv2

        if brain_rgb is None:
            brain_rgb = np.zeros_like(arena_rgb)
        elif brain_rgb.shape[:2] != arena_rgb.shape[:2]:
            brain_rgb = cv2.resize(
                brain_rgb,
                (arena_rgb.shape[1], arena_rgb.shape[0]),
                interpolation=cv2.INTER_AREA,
            )

        stitched = np.hstack([arena_rgb, brain_rgb])

        if self._is_gif:
            if self._frame_idx % 2 == 0:
                import imageio.v2 as imageio

                resized = cv2.resize(stitched, (960, 480), interpolation=cv2.INTER_AREA)
                if self._imageio_writer is None:
                    self._imageio_writer = imageio.get_writer(
                        str(self.output_path), mode="I", fps=min(self.fps, 30), loop=0
                    )
                self._imageio_writer.append_data(resized)
            self._frame_idx += 1
            return

        resized = cv2.resize(stitched, (1440, 720), interpolation=cv2.INTER_AREA)
        if self._cv_writer is None:
            h, w, _ = resized.shape
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            self._cv_writer = cv2.VideoWriter(
                str(self.output_path), fourcc, float(self.fps), (w, h)
            )
        self._cv_writer.write(cv2.cvtColor(resized, cv2.COLOR_RGB2BGR))
        self._frame_idx += 1

    def close(self) -> None:
        if self._cv_writer is not None:
            self._cv_writer.release()
            self._cv_writer = None
        if self._imageio_writer is not None:
            self._imageio_writer.close()
            self._imageio_writer = None


# ---------------------------------------------------------------------------
# Interactive PyQt6 Terrarium Window
# ---------------------------------------------------------------------------


def _run_qt_sandbox(
    world: TerrariumWorld,
    controller: ClosedLoopController,
    viz: Optional[FlyBrainVisualizer],
    steps_per_frame: int,
    target_fps: int,
    record_split: Optional[Path],
    max_frames: Optional[int],
    demo_script: bool,
    start_maximized: bool = False,
) -> None:
    from PyQt6.QtCore import QRectF, Qt, QTimer
    from PyQt6.QtGui import QColor, QImage, QPainter
    from PyQt6.QtWidgets import QApplication, QWidget

    app = QApplication.instance() or QApplication(sys.argv)
    recorder = SplitScreenRecorder(record_split, fps=target_fps) if record_split else None

    class TerrariumWindow(QWidget):
        def __init__(self) -> None:
            super().__init__()
            self.setWindowTitle("FlyWire v783 Neuro-Ethology Terrarium (Resizable / Maximizable)")
            self.setMinimumSize(640, 640)
            self.resize(ARENA_SIZE, ARENA_SIZE)
            self.move(32, 48)
            self.setMouseTracking(True)
            self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

            self._frame_img = QImage(ARENA_SIZE, ARENA_SIZE, QImage.Format.Format_RGB888)
            self._wing_phase = 0.0
            self._frame_count = 0
            self._sim_time_ms = 0.0
            self._last_t = time.perf_counter()
            self._fps_ema = float(target_fps)
            self._show_instructions = True
            self._closed = False

            self._timer = QTimer(self)
            self._timer.timeout.connect(self._on_tick)
            self._timer.start(max(1, int(round(1000.0 / target_fps))))

        def _arena_rect(self) -> QRectF:
            side = float(max(1, min(self.width(), self.height())))
            ox = 0.5 * (self.width() - side)
            oy = 0.5 * (self.height() - side)
            return QRectF(ox, oy, side, side)

        def _widget_to_arena(self, wx: float, wy: float) -> Tuple[float, float]:
            rect = self._arena_rect()
            ax = ((wx - rect.x()) / rect.width()) * ARENA_SIZE
            ay = ((wy - rect.y()) / rect.height()) * ARENA_SIZE
            return float(np.clip(ax, 0.0, ARENA_SIZE)), float(np.clip(ay, 0.0, ARENA_SIZE))

        def _maybe_run_demo_script(self, frame_idx: int) -> None:
            if not demo_script:
                return
            if frame_idx == 10:
                world.spawn_sugar(610.0, 320.0)
            elif frame_idx == 130:
                world.spawn_bitter(world.fly.x + 65.0 * math.cos(world.fly.heading), world.fly.y + 65.0 * math.sin(world.fly.heading))
            elif frame_idx == 240:
                world.spawn_looming(world.fly.x + 85.0, world.fly.y + 40.0)
            elif frame_idx == 330:
                world.spawn_sugar(260.0, 620.0)

        def _on_tick(self) -> None:
            if self._closed:
                return
            if viz is not None and not viz.is_alive:
                self.close()
                return
            if max_frames is not None and self._frame_count >= max_frames:
                self.close()
                return

            now = time.perf_counter()
            dt_real = float(np.clip(now - self._last_t, 1e-4, 0.05))
            self._last_t = now
            self._fps_ema = 0.90 * self._fps_ema + 0.10 * (1.0 / dt_real)
            self._wing_phase += dt_real * 55.0

            self._maybe_run_demo_script(self._frame_count)

            sl, sr, sc, bl, br, bc, ll, lr = world.sample_sensors(dt_real)
            controller.encode_sensory_inputs(sl, sr, sc, bl, br, bc, ll, lr, world.lesions)
            controller.step_brain(steps_per_frame, world.lesions)
            self._sim_time_ms += steps_per_frame * controller.dt_ms

            fwd, ang, _, esc, state_label = controller.decode_motor_commands(
                sl, sr, sc, bl, br, world.lesions
            )
            world.fly.behavior_state = state_label
            world.step_physics(dt_real, fwd, ang, esc, sc)

            if viz is not None:
                viz.update_activity(controller.frame_activity)
                viz.update_telemetry(
                    sim_step_ms=controller.last_sim_ms / max(steps_per_frame, 1),
                    active_spikes=controller.last_total_spikes,
                    sim_time_ms=self._sim_time_ms,
                    game_step=self._frame_count,
                    game_score=float(len(world.sugar_drops)),
                    left_motor_hz=controller.latest_rates_hz.get("DNa_left", 0.0),
                    right_motor_hz=controller.latest_rates_hz.get("DNa_right", 0.0),
                )

            _, arena_rgb = render_terrarium_frame(
                world=world,
                controller=controller,
                fps=self._fps_ema,
                sim_time_ms=self._sim_time_ms,
                wing_phase=self._wing_phase,
                target_image=self._frame_img,
                show_instructions=self._show_instructions,
            )

            if recorder is not None:
                brain_rgb = viz.read_brain_frame() if viz is not None else None
                recorder.write_pair(arena_rgb, brain_rgb)

            self._frame_count += 1
            self.update()

        def paintEvent(self, _event) -> None:
            painter = QPainter(self)
            painter.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform, True)
            painter.fillRect(self.rect(), QColor(8, 12, 22))
            painter.drawImage(self._arena_rect(), self._frame_img)
            painter.end()

        def mouseMoveEvent(self, event) -> None:
            pos = event.position()
            world.cursor_pos = self._widget_to_arena(float(pos.x()), float(pos.y()))

        def mousePressEvent(self, event) -> None:
            pos = event.position()
            x, y = self._widget_to_arena(float(pos.x()), float(pos.y()))
            world.cursor_pos = (x, y)
            if event.button() == Qt.MouseButton.LeftButton:
                world.spawn_sugar(x, y)
            elif event.button() == Qt.MouseButton.RightButton:
                world.spawn_bitter(x, y)
            elif event.button() == Qt.MouseButton.MiddleButton:
                world.spawn_looming(x, y)

        def keyPressEvent(self, event) -> None:
            key = event.key()
            if key == Qt.Key.Key_Space:
                world.spawn_looming(*world.cursor_pos)
            elif key == Qt.Key.Key_C:
                world.clear_stimuli()
            elif key == Qt.Key.Key_H:
                self._show_instructions = not self._show_instructions
            elif key == Qt.Key.Key_M:
                if self.isMaximized():
                    self.showNormal()
                else:
                    self.showMaximized()
            elif key == Qt.Key.Key_F11:
                if self.isFullScreen():
                    self.showNormal()
                else:
                    self.showFullScreen()
            elif key == Qt.Key.Key_1:
                world.lesions.lc4_silenced = not world.lesions.lc4_silenced
            elif key == Qt.Key.Key_2:
                world.lesions.mdn_silenced = not world.lesions.mdn_silenced
            elif key == Qt.Key.Key_3:
                world.lesions.gf_silenced = not world.lesions.gf_silenced
            elif key in (Qt.Key.Key_Escape, Qt.Key.Key_Q):
                self.close()

        def closeEvent(self, event) -> None:
            if not self._closed:
                self._closed = True
                self._timer.stop()
                if recorder is not None:
                    recorder.close()
                app.quit()
            super().closeEvent(event)

    win = TerrariumWindow()
    if start_maximized:
        win.showMaximized()
    else:
        win.show()
    try:
        app.exec()
    finally:
        if recorder is not None:
            recorder.close()


# ---------------------------------------------------------------------------
# Headless Loop (for automated testing & CI without GUI display)
# ---------------------------------------------------------------------------


def _run_headless_sandbox(
    world: TerrariumWorld,
    controller: ClosedLoopController,
    steps_per_frame: int,
    max_frames: int,
    demo_script: bool,
) -> Dict[str, float]:
    dt_sec = 1.0 / 60.0
    sim_time_ms = 0.0
    states_seen = set()
    for frame_idx in range(max_frames):
        if demo_script:
            if frame_idx == 2:
                world.spawn_sugar(world.fly.x + 80.0, world.fly.y - 40.0)
            elif frame_idx == 25:
                world.spawn_bitter(world.fly.x + 25.0, world.fly.y)
            elif frame_idx == 45:
                world.spawn_looming(world.fly.x + 50.0, world.fly.y)

        sl, sr, sc, bl, br, bc, ll, lr = world.sample_sensors(dt_sec)
        controller.encode_sensory_inputs(sl, sr, sc, bl, br, bc, ll, lr, world.lesions)
        controller.step_brain(steps_per_frame, world.lesions)
        sim_time_ms += steps_per_frame * controller.dt_ms
        fwd, ang, _, esc, state_label = controller.decode_motor_commands(
            sl, sr, sc, bl, br, world.lesions
        )
        world.fly.behavior_state = state_label
        states_seen.add(state_label)
        world.step_physics(dt_sec, fwd, ang, esc, sc)

    return {
        "frames": float(max_frames),
        "sim_time_ms": float(sim_time_ms),
        "final_x": float(world.fly.x),
        "final_y": float(world.fly.y),
        "num_states": float(len(states_seen)),
    }


# ---------------------------------------------------------------------------
# Entrypoint & CLI
# ---------------------------------------------------------------------------


def run_terrarium(
    backend: str = "auto",
    dt_ms: float = 0.1,
    steps_per_frame: int = 5,
    target_fps: int = 60,
    use_vis: bool = True,
    headless: bool = False,
    record_split: Optional[Path] = None,
    max_frames: Optional[int] = None,
    demo_script: bool = False,
    start_maximized: bool = False,
    seed: int = 42,
) -> Dict[str, float]:
    """Initialize connectome, LIF engine, 3D brain visualizer, and run terrarium loop."""
    torch_dev = "cuda" if (backend in ("auto", "cuda") and torch.cuda.is_available()) else "cpu"
    connectome = load_connectome(device=torch_dev, verbose=True)

    params = BiophysicsParams(dt=dt_ms)
    engine = LIFEngine(
        connectome,
        backend=backend,
        params=params,
        no_refrac_indices=connectome.indices["sensory_all"],
        seed=seed,
    )
    controller = ClosedLoopController(connectome, engine, dt_ms=dt_ms, window_ms=20.0)
    world = TerrariumWorld(seed=seed)

    if len(controller.lplc2_idx) > 0:
        print(f"[terrarium] Resolved {len(controller.lc4_idx)} LC_4s + {len(controller.lplc2_idx)} LPLC2 visual looming neurons.")
    else:
        print(f"[terrarium] Resolved {len(controller.lc4_idx)} LC_4s visual looming neurons (LPLC2 not present in sez_neurons.pickle/utils.py).")

    if headless:
        return _run_headless_sandbox(
            world=world,
            controller=controller,
            steps_per_frame=steps_per_frame,
            max_frames=max_frames or 60,
            demo_script=demo_script,
        )

    viz: Optional[FlyBrainVisualizer] = None
    if use_vis:
        brain_shape = (ARENA_SIZE, ARENA_SIZE, 3) if record_split is not None else None
        viz = FlyBrainVisualizer(
            coords_um=connectome.coords_um,
            sensory_mask=connectome.masks["sensory_all"],
            motor_mask=connectome.masks["motor_all"],
            target_fps=target_fps,
            title=f"FlyWire v783 3D Whole-Brain ({engine.backend_name})",
            window_size=(860, 860),
            brain_frame_shape=brain_shape,
            window_pos=(952, 48),
        )

    try:
        _run_qt_sandbox(
            world=world,
            controller=controller,
            viz=viz,
            steps_per_frame=steps_per_frame,
            target_fps=target_fps,
            record_split=record_split,
            max_frames=max_frames,
            demo_script=demo_script,
            start_maximized=start_maximized,
        )
    finally:
        if viz is not None:
            viz.close()

    return {
        "final_x": float(world.fly.x),
        "final_y": float(world.fly.y),
    }


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Interactive 2D Neuro-Ethology Terrarium Sandbox for FlyWire v783."
    )
    parser.add_argument(
        "--device",
        choices=("auto", "cuda", "scipy", "cpu"),
        default="auto",
        help="LIF simulation backend ('auto' selects CUDA if available).",
    )
    parser.add_argument("--dt", type=float, default=0.1, help="Simulation timestep in ms.")
    parser.add_argument(
        "--steps-per-frame",
        type=int,
        default=5,
        help="Connectome LIF steps executed per 60 FPS arena frame.",
    )
    parser.add_argument("--fps", type=int, default=60, help="Target arena & visualizer FPS.")
    parser.add_argument(
        "--no-vis",
        action="store_true",
        help="Run 2D terrarium without spawning the 3D OpenGL brain window.",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless without PyQt6 GUI or OpenGL window (for tests).",
    )
    parser.add_argument(
        "--record-split",
        type=Path,
        default=None,
        help="Record side-by-side 2D Terrarium + 3D Brain video (.mp4 or .gif).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Optional frame limit before automatically closing.",
    )
    parser.add_argument(
        "--demo-script",
        action="store_true",
        help="Spawn scripted sugar, bitter, and looming stimuli automatically.",
    )
    parser.add_argument(
        "--maximize",
        action="store_true",
        help="Start the 2D terrarium window maximized.",
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


if __name__ == "__main__":
    mp.freeze_support()
    args = _parse_args()
    run_terrarium(
        backend=args.device,
        dt_ms=args.dt,
        steps_per_frame=args.steps_per_frame,
        target_fps=args.fps,
        use_vis=not args.no_vis,
        headless=args.headless,
        record_split=args.record_split,
        max_frames=args.max_frames,
        demo_script=args.demo_script,
        start_maximized=args.maximize,
        seed=args.seed,
    )
