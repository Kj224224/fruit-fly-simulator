"""Unit and parity tests for the FlyWire v783 inference & closed-loop pipeline."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data_loader import load_connectome
from src.lif_engine import BiophysicsParams, LIFEngine, SciPyLIFEngine, TorchLIFEngine
from src.terrarium_game import ClosedLoopController, LesionState, TerrariumWorld


def test_synthetic_scipy_torch_parity() -> None:
    """Verify SciPy CPU and PyTorch CUDA/CPU engines match step-for-step."""
    n = 64
    rng = np.random.default_rng(123)
    w_dense = rng.choice([0.0, 5.0, -5.0, 12.0], size=(n, n), p=[0.85, 0.08, 0.05, 0.02]).astype(
        np.float32
    )
    w_scipy = sp.csr_matrix(w_dense)
    w_torch = torch.sparse_csr_tensor(
        torch.from_numpy(w_scipy.indptr.astype(np.int64)),
        torch.from_numpy(w_scipy.indices.astype(np.int64)),
        torch.from_numpy(w_scipy.data.astype(np.float32)),
        size=w_scipy.shape,
    )

    params = BiophysicsParams(dt=0.1)
    scipy_eng = SciPyLIFEngine(w_scipy, params=params, no_refrac_indices=[0, 1])
    device = "cuda" if torch.cuda.is_available() else "cpu"
    torch_eng = TorchLIFEngine(w_torch, params=params, device=device, no_refrac_indices=[0, 1])

    stim = np.zeros(n, dtype=np.float32)
    stim[:4] = 15.0  # Strong suprathreshold drive

    scipy_spikes_total = 0
    torch_spikes_total = 0
    for step_idx in range(100):
        s1 = scipy_eng.step(external_input=stim if step_idx % 5 == 0 else None)
        s2 = torch_eng.step(external_input=stim if step_idx % 5 == 0 else None).detach().cpu().numpy()
        assert np.array_equal(s1, s2), f"Spike mismatch at step {step_idx}"
        assert np.allclose(scipy_eng.v[0], torch_eng.v[0].detach().cpu().numpy(), atol=1e-4)
        scipy_spikes_total += int(s1.sum())
        torch_spikes_total += int(s2.sum())

    assert scipy_spikes_total > 0 and scipy_spikes_total == torch_spikes_total


def test_full_connectome_parity() -> None:
    """Verify full 138,639-neuron connectome parity across SciPy CPU and PyTorch."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    data = load_connectome(device=device, verbose=False)
    assert data.num_neurons == 138639
    assert data.num_edges == 15091983
    assert data.coords_um.shape == (138639, 3)
    assert np.all(np.isfinite(data.coords_um))

    scipy_eng = SciPyLIFEngine(data.w_csr_scipy, no_refrac_indices=data.indices["sensory_all"])
    torch_eng = TorchLIFEngine(
        data.w_csr_torch, device=device, no_refrac_indices=data.indices["sensory_all"]
    )

    stim = np.zeros(data.num_neurons, dtype=np.float32)
    stim[data.indices["sensory_sugar_grn"]] = 68.75  # 250 * 0.275 mV pulse
    for step_idx in range(40):
        ext = stim if step_idx in (0, 10, 20, 30) else None
        s1 = scipy_eng.step(external_input=ext)
        s2 = torch_eng.step(external_input=ext).detach().cpu().numpy()
        assert np.array_equal(s1, s2), f"Full-brain spike mismatch at step {step_idx}"


def test_terrarium_controller_and_optogenetic_lesions() -> None:
    """Verify TerrariumWorld gradients, ClosedLoopController decoding, and 1/2/3 clamping."""
    device = "cuda" if torch.cuda.is_available() else "cpu"
    backend = "cuda" if device == "cuda" else "scipy"
    data = load_connectome(device=device, verbose=False)
    engine = LIFEngine(
        data,
        backend=backend,
        no_refrac_indices=data.indices["sensory_all"],
        seed=7,
    )
    ctrl = ClosedLoopController(data, engine, dt_ms=0.1, window_ms=20.0)
    world = TerrariumWorld(seed=7)

    # 1. Sugar drop right on top of fly activates sugar_GRNs and MN9 feeding suppression
    world.spawn_sugar(world.fly.x, world.fly.y)
    sl, sr, sc, bl, br, bc, ll, lr = world.sample_sensors(1.0 / 60.0)
    assert sc > 0.9
    for _ in range(15):
        ctrl.encode_sensory_inputs(sl, sr, sc, bl, br, bc, ll, lr, world.lesions)
        ctrl.step_brain(20, world.lesions)
    assert ctrl.latest_rates_hz["sugar_GRNs"] > 50.0
    assert ctrl.latest_rates_hz["MN9"] > 10.0

    # 2. Bitter plume activates bitter_GRNs and MDN_1..4 retreat; Key 2 silences MDN
    world.clear_stimuli()
    engine.reset()
    ctrl.reset()
    world.spawn_bitter(world.fly.x, world.fly.y)
    sl, sr, sc, bl, br, bc, ll, lr = world.sample_sensors(1.0 / 60.0)
    for _ in range(25):
        ctrl.encode_sensory_inputs(sl, sr, sc, bl, br, bc, ll, lr, world.lesions)
        ctrl.step_brain(20, world.lesions)
    assert ctrl.latest_rates_hz["bitter_GRNs"] > 100.0
    assert ctrl.latest_rates_hz["MDN"] >= 10.0
    _, _, retreat_intact, _, _ = ctrl.decode_motor_commands(sl, sr, sc, bl, br, world.lesions)
    assert retreat_intact

    world.lesions = LesionState(mdn_silenced=True)
    engine.reset()
    ctrl.reset()
    for _ in range(25):
        ctrl.encode_sensory_inputs(sl, sr, sc, bl, br, bc, ll, lr, world.lesions)
        ctrl.step_brain(20, world.lesions)
    assert ctrl.latest_rates_hz["MDN"] == 0.0
    _, _, retreat_lesioned, _, _ = ctrl.decode_motor_commands(sl, sr, sc, bl, br, world.lesions)
    assert not retreat_lesioned

    # 3. Looming shadow drives LC_4s -> Giant_Fiber escape jump; Key 1 & Key 3 abolish jump
    world.clear_stimuli()
    world.lesions = LesionState()
    engine.reset()
    ctrl.reset()
    world.spawn_looming(world.fly.x + 40.0, world.fly.y)
    for _ in range(12):
        sl, sr, sc, bl, br, bc, ll, lr = world.sample_sensors(1.0 / 60.0)
        ctrl.encode_sensory_inputs(sl, sr, sc, bl, br, bc, ll, lr, world.lesions)
        ctrl.step_brain(20, world.lesions)
        world.step_physics(1.0 / 60.0, 0.0, 0.0, False, sc)
    assert ctrl.latest_rates_hz["LC_4s"] > 20.0
    assert ctrl.latest_rates_hz["Giant_Fiber"] > 20.0
    _, _, _, jump_intact, _ = ctrl.decode_motor_commands(sl, sr, sc, bl, br, world.lesions)
    assert jump_intact

    for lesion in (LesionState(lc4_silenced=True), LesionState(gf_silenced=True)):
        engine.reset()
        ctrl.reset()
        for _ in range(12):
            sl, sr, sc, bl, br, bc, ll, lr = world.sample_sensors(1.0 / 60.0)
            ctrl.encode_sensory_inputs(sl, sr, sc, bl, br, bc, ll, lr, lesion)
            ctrl.step_brain(20, lesion)
        assert ctrl.latest_rates_hz["Giant_Fiber"] == 0.0
        _, _, _, jump_lesioned, _ = ctrl.decode_motor_commands(sl, sr, sc, bl, br, lesion)
        assert not jump_lesioned


if __name__ == "__main__":
    test_synthetic_scipy_torch_parity()
    print("[PASS] test_synthetic_scipy_torch_parity")
    test_full_connectome_parity()
    print("[PASS] test_full_connectome_parity")
    test_terrarium_controller_and_optogenetic_lesions()
    print("[PASS] test_terrarium_controller_and_optogenetic_lesions")
