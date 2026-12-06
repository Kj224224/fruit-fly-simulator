"""High-throughput sparse Leaky Integrate-and-Fire (LIF) whole-brain engines.

Implements the Drosophila connectome LIF model with alpha-function synapses,
axonal transmission delay, and refractory period matching the biophysics
parameters in Shiu et al. (Nature 2024) and ``code/run_pytorch.py``:

    - dt = 0.1 ms (configurable, e.g. 0.1 ms or 1.0 ms)
    - tau_syn = 5.0 ms
    - t_delay = 1.8 ms
    - v_rest = v_reset = v_0 = -52.0 mV
    - v_threshold = -45.0 mV
    - tau_mem = 20.0 ms
    - t_refrac = 2.2 ms
    - w_scale = 0.275 mV
    - scale_poisson = 250.0

Provides two backends with an identical ``.step(external_input) -> spikes`` API:
    1. ``SciPyLIFEngine``: NumPy / SciPy sparse CPU engine with active-spike
       CSC column-scatter optimization when firing is sparse.
    2. ``TorchLIFEngine``: PyTorch sparse CSR (``torch.sparse.mm``) engine for
       CUDA GPU / CPU, with optional ``torch.compile`` acceleration for the
       dense membrane dynamics kernel.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence, Union

import numpy as np
import scipy.sparse as sp
import torch

from .data_loader import ConnectomeData


ArrayLike = Union[np.ndarray, torch.Tensor]


@dataclass(frozen=True)
class BiophysicsParams:
    """Biophysical constants matching Shiu et al. (2024) / ``code/run_pytorch.py``."""

    dt: float = 0.1             # ms
    tau_syn: float = 5.0        # ms
    t_delay: float = 1.8        # ms
    v_0: float = -52.0          # mV
    v_reset: float = -52.0      # mV
    v_rest: float = -52.0       # mV
    v_threshold: float = -45.0  # mV
    tau_mem: float = 20.0       # ms
    t_refrac: float = 2.2       # ms
    scale_poisson: float = 250.0
    w_scale: float = 0.275


def _compile_membrane_step():
    """Return a compiled or eager elementwise membrane + alpha-synapse step."""

    def _membrane_step(
        v: torch.Tensor,
        conductance: torch.Tensor,
        refrac: torch.Tensor,
        refrac_steps: torch.Tensor,
        prev_spikes: torch.Tensor,
        delayed_input: torch.Tensor,
        voltage_stim: torch.Tensor,
        syn_decay: float,
        mem_factor: float,
        v_rest: float,
        v_reset: float,
        v_threshold: float,
    ):
        refrac_next = torch.where(prev_spikes > 0.0, 0.0, refrac + 1.0)
        not_refrac = (refrac_next >= refrac_steps).to(dtype=v.dtype)

        conductance_new = conductance * syn_decay + delayed_input * not_refrac

        v_drive = v + voltage_stim
        v_next = v_drive + mem_factor * (conductance - (v_drive - v_rest))
        spikes = (v_next > v_threshold).to(dtype=v.dtype)

        v_out = torch.where(spikes > 0.0, v_reset, v_next)
        conductance_out = torch.where(spikes > 0.0, 0.0, conductance_new)
        return v_out, conductance_out, spikes, refrac_next

    return _membrane_step


class SciPyLIFEngine:
    """Vectorized NumPy / SciPy sparse LIF simulator for CPU execution."""

    def __init__(
        self,
        w_csr: sp.csr_matrix,
        params: Optional[BiophysicsParams] = None,
        batch_size: int = 1,
        no_refrac_indices: Optional[Sequence[int]] = None,
        seed: int = 42,
    ) -> None:
        if w_csr.shape[0] != w_csr.shape[1]:
            raise ValueError(f"Expected square adjacency matrix, got {w_csr.shape}")
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.params = params or BiophysicsParams()
        self.num_neurons = int(w_csr.shape[0])
        self.batch_size = int(batch_size)
        self.device = "cpu"
        self.backend = "scipy"
        self.rng = np.random.default_rng(seed)

        self.w_csr = w_csr.astype(np.float32, copy=False)
        # CSC enables O(nnz_active) column scatter when <5% of neurons spike
        self.w_csc = self.w_csr.tocsc()

        dt = self.params.dt
        self.syn_decay = np.float32(1.0 - dt / self.params.tau_syn)
        self.mem_factor = np.float32(dt / self.params.tau_mem)
        self.prob_scale = np.float32(dt / 1000.0)
        self.w_scale = np.float32(self.params.w_scale)
        self.poisson_voltage_scale = np.float32(self.params.w_scale * self.params.scale_poisson)

        self.delay_steps = max(1, int(round(self.params.t_delay / dt))) + 1
        base_refrac = int(round(self.params.t_refrac / dt))

        self.refrac_steps = np.full(self.num_neurons, base_refrac, dtype=np.float32)
        if no_refrac_indices is not None and len(no_refrac_indices) > 0:
            self.refrac_steps[np.asarray(no_refrac_indices, dtype=np.int64)] = 0.0

        self.reset()

    def reset(self) -> None:
        """Reset membrane potentials, synaptic conductances, delay ring, and spikes."""
        shape = (self.batch_size, self.num_neurons)
        self.v = np.full(shape, self.params.v_0, dtype=np.float32)
        self.conductance = np.zeros(shape, dtype=np.float32)
        self.spikes = np.zeros(shape, dtype=np.float32)
        self.refrac = np.broadcast_to(self.refrac_steps, shape).copy()
        self.delay_buffer = np.zeros(
            (self.delay_steps, self.batch_size, self.num_neurons),
            dtype=np.float32,
        )
        self._delay_head = 0
        self._recurrent_scratch = np.zeros(shape, dtype=np.float32)

    def _compute_recurrent_input(self) -> np.ndarray:
        """Compute ``w_scale * (W @ prev_spikes)`` with sparse-activity fast path."""
        out = self._recurrent_scratch
        out.fill(0.0)

        if self.batch_size == 1:
            spk_idx = np.flatnonzero(self.spikes[0])
            n_active = len(spk_idx)
            if n_active == 0:
                return out
            # Use CSC column scatter when spiking activity is sparse (< 4% of neurons)
            if n_active < max(512, self.num_neurons // 25):
                indptr = self.w_csc.indptr
                indices = self.w_csc.indices
                data = self.w_csc.data
                row_out = out[0]
                for pre in spk_idx:
                    start = indptr[pre]
                    end = indptr[pre + 1]
                    if end > start:
                        np.add.at(row_out, indices[start:end], data[start:end])
                row_out *= self.w_scale
                return out
            out[0] = self.w_csr.dot(self.spikes[0]) * self.w_scale
            return out

        out[:] = (self.w_csr @ self.spikes.T).T * self.w_scale
        return out

    def _coerce_input(self, x: Optional[ArrayLike]) -> Optional[np.ndarray]:
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            arr = x.detach().cpu().numpy().astype(np.float32, copy=False)
        else:
            arr = np.asarray(x, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[None, :]
        return arr

    def step(
        self,
        external_input: Optional[ArrayLike] = None,
        *,
        rates_hz: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        """Advance the whole-brain simulation by one timestep ``dt``.

        Parameters
        ----------
        external_input:
            Optional direct membrane stimulation in mV, shape ``(N,)`` or ``(B, N)``.
        rates_hz:
            Optional Poisson firing rates in Hz, shape ``(N,)`` or ``(B, N)``.

        Returns
        -------
        np.ndarray
            Binary float32 spike tensor of shape ``(N,)`` if ``batch_size == 1``,
            else ``(B, N)``.
        """
        voltage_stim = np.zeros((self.batch_size, self.num_neurons), dtype=np.float32)
        ext_arr = self._coerce_input(external_input)
        if ext_arr is not None:
            voltage_stim += ext_arr

        rates_arr = self._coerce_input(rates_hz)
        if rates_arr is not None:
            probs = rates_arr * self.prob_scale
            poisson_spikes = (self.rng.random(probs.shape, dtype=np.float32) < probs).astype(
                np.float32
            )
            voltage_stim += poisson_spikes * self.poisson_voltage_scale

        recurrent_input = self._compute_recurrent_input()

        # Refractory counter update
        spiked_prev = self.spikes > 0.0
        self.refrac = np.where(spiked_prev, 0.0, self.refrac + 1.0)
        not_refrac = (self.refrac >= self.refrac_steps[None, :]).astype(np.float32)

        # Alpha-synapse update with zero-copy ring buffer delay
        # Read delayed slot before overwriting it with current recurrent_input
        delayed_input = self.delay_buffer[self._delay_head]
        conductance_new = self.conductance * self.syn_decay + delayed_input * not_refrac
        self.delay_buffer[self._delay_head] = recurrent_input
        self._delay_head = (self._delay_head + 1) % self.delay_steps

        # LIF voltage integration using current conductance (matches AlphaLIF)
        v_drive = self.v + voltage_stim
        v_next = v_drive + self.mem_factor * (self.conductance - (v_drive - self.params.v_rest))
        spikes_new = (v_next > self.params.v_threshold).astype(np.float32)

        spiked_now = spikes_new > 0.0
        self.v = np.where(spiked_now, self.params.v_reset, v_next)
        self.conductance = np.where(spiked_now, 0.0, conductance_new)
        self.spikes = spikes_new

        return self.spikes[0] if self.batch_size == 1 else self.spikes


class TorchLIFEngine:
    """PyTorch sparse CSR LIF simulator supporting CUDA GPU and CPU execution."""

    def __init__(
        self,
        w_csr: torch.Tensor,
        params: Optional[BiophysicsParams] = None,
        batch_size: int = 1,
        device: Optional[str] = None,
        no_refrac_indices: Optional[Sequence[int]] = None,
        compile_step: bool = False,
    ) -> None:
        if batch_size < 1:
            raise ValueError(f"batch_size must be >= 1, got {batch_size}")

        self.params = params or BiophysicsParams()
        self.num_neurons = int(w_csr.shape[0])
        self.batch_size = int(batch_size)
        if device is None:
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        self.backend = f"torch_{self.device.type}"

        self.w_csr = w_csr.to(device=self.device, dtype=torch.float32)

        dt = self.params.dt
        self.syn_decay = float(1.0 - dt / self.params.tau_syn)
        self.mem_factor = float(dt / self.params.tau_mem)
        self.prob_scale = float(dt / 1000.0)
        self.w_scale = float(self.params.w_scale)
        self.poisson_voltage_scale = float(self.params.w_scale * self.params.scale_poisson)

        self.delay_steps = max(1, int(round(self.params.t_delay / dt))) + 1
        base_refrac = float(int(round(self.params.t_refrac / dt)))

        self.refrac_steps = torch.full(
            (1, self.num_neurons),
            base_refrac,
            dtype=torch.float32,
            device=self.device,
        )
        if no_refrac_indices is not None and len(no_refrac_indices) > 0:
            idx_t = torch.as_tensor(no_refrac_indices, dtype=torch.long, device=self.device)
            self.refrac_steps[:, idx_t] = 0.0

        raw_kernel = _compile_membrane_step()
        self._compiled = False
        if compile_step and hasattr(torch, "compile"):
            try:
                self._membrane_kernel = torch.compile(raw_kernel, mode="reduce-overhead")
                self._compiled = True
            except Exception:
                self._membrane_kernel = raw_kernel
        else:
            self._membrane_kernel = raw_kernel

        self.reset()

    def reset(self) -> None:
        """Reset all GPU/CPU state tensors."""
        shape = (self.batch_size, self.num_neurons)
        self.v = torch.full(shape, self.params.v_0, dtype=torch.float32, device=self.device)
        self.conductance = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.spikes = torch.zeros(shape, dtype=torch.float32, device=self.device)
        self.refrac = self.refrac_steps.repeat(self.batch_size, 1)
        self.delay_buffer = torch.zeros(
            (self.delay_steps, self.batch_size, self.num_neurons),
            dtype=torch.float32,
            device=self.device,
        )
        self._delay_head = 0
        self._zero_stim = torch.zeros(shape, dtype=torch.float32, device=self.device)

    def _coerce_input(self, x: Optional[ArrayLike]) -> Optional[torch.Tensor]:
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            t = x.to(device=self.device, dtype=torch.float32)
        else:
            t = torch.as_tensor(x, dtype=torch.float32, device=self.device)
        if t.ndim == 1:
            t = t.unsqueeze(0)
        return t

    @torch.inference_mode()
    def step(
        self,
        external_input: Optional[ArrayLike] = None,
        *,
        rates_hz: Optional[ArrayLike] = None,
    ) -> torch.Tensor:
        """Advance the whole-brain simulation by one timestep ``dt``.

        Returns
        -------
        torch.Tensor
            Binary float32 spike tensor on ``self.device`` of shape ``(N,)`` if
            ``batch_size == 1``, else ``(B, N)``.
        """
        ext_t = self._coerce_input(external_input)
        rates_t = self._coerce_input(rates_hz)

        if ext_t is None and rates_t is None:
            voltage_stim = self._zero_stim
        else:
            voltage_stim = torch.zeros(
                (self.batch_size, self.num_neurons),
                dtype=torch.float32,
                device=self.device,
            )
            if ext_t is not None:
                voltage_stim.add_(ext_t)
            if rates_t is not None:
                poisson_spikes = torch.bernoulli(rates_t * self.prob_scale)
                voltage_stim.add_(poisson_spikes, alpha=self.poisson_voltage_scale)

        # Sparse CSR x dense (N, B) matmul -> (B, N)
        weighted = torch.sparse.mm(self.w_csr, self.spikes.transpose(0, 1)).transpose(0, 1)
        recurrent_input = weighted * self.w_scale

        delayed_input = self.delay_buffer[self._delay_head].clone()
        self.delay_buffer[self._delay_head].copy_(recurrent_input)
        self._delay_head = (self._delay_head + 1) % self.delay_steps

        self.v, self.conductance, self.spikes, self.refrac = self._membrane_kernel(
            self.v,
            self.conductance,
            self.refrac,
            self.refrac_steps,
            self.spikes,
            delayed_input,
            voltage_stim,
            self.syn_decay,
            self.mem_factor,
            self.params.v_rest,
            self.params.v_reset,
            self.params.v_threshold,
        )

        return self.spikes[0] if self.batch_size == 1 else self.spikes


class LIFEngine:
    """Unified factory wrapper providing identical API over SciPy and PyTorch backends."""

    def __init__(
        self,
        connectome: ConnectomeData,
        backend: str = "auto",
        params: Optional[BiophysicsParams] = None,
        batch_size: int = 1,
        no_refrac_indices: Optional[Sequence[int]] = None,
        compile_step: bool = False,
        seed: int = 42,
    ) -> None:
        if backend == "auto":
            backend = "cuda" if torch.cuda.is_available() else "scipy"

        self.backend_name = backend
        if backend in ("scipy", "numpy"):
            self._impl: Union[SciPyLIFEngine, TorchLIFEngine] = SciPyLIFEngine(
                w_csr=connectome.w_csr_scipy,
                params=params,
                batch_size=batch_size,
                no_refrac_indices=no_refrac_indices,
                seed=seed,
            )
        elif backend in ("cuda", "torch", "torch_cpu", "cpu"):
            target_dev = "cuda" if backend == "cuda" else "cpu"
            if target_dev == "cuda" and not torch.cuda.is_available():
                raise RuntimeError("CUDA requested for TorchLIFEngine, but torch.cuda.is_available() is False.")
            self._impl = TorchLIFEngine(
                w_csr=connectome.w_csr_torch,
                params=params,
                batch_size=batch_size,
                device=target_dev,
                no_refrac_indices=no_refrac_indices,
                compile_step=compile_step,
            )
        else:
            raise ValueError(
                f"Unknown backend '{backend}'. Expected one of: auto, scipy, cuda, torch, cpu."
            )

    @property
    def num_neurons(self) -> int:
        return self._impl.num_neurons

    @property
    def device(self) -> str:
        return str(self._impl.device)

    def reset(self) -> None:
        self._impl.reset()

    def step(
        self,
        external_input: Optional[ArrayLike] = None,
        *,
        rates_hz: Optional[ArrayLike] = None,
    ) -> ArrayLike:
        return self._impl.step(external_input, rates_hz=rates_hz)

    def step_numpy(
        self,
        external_input: Optional[ArrayLike] = None,
        *,
        rates_hz: Optional[ArrayLike] = None,
    ) -> np.ndarray:
        """Step the engine and always return a CPU float32 NumPy spike array."""
        spikes = self._impl.step(external_input, rates_hz=rates_hz)
        if isinstance(spikes, torch.Tensor):
            return spikes.detach().cpu().numpy()
        return spikes
