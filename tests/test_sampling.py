"""Every registered process and sampler, driven by the exact denoiser of a known data distribution."""

from __future__ import annotations

import torch

from poseydon.core.batch import Cond
from poseydon.models.base import Denoiser, Prediction
from poseydon.process.base import PROCESSES, Process
from poseydon.process.gaussian import GaussianDiffusion
from poseydon.sampling.base import SAMPLERS
from poseydon.sampling.diffusion import DDIM

MEAN, STD = 1.5, 0.5
SHAPE = (1024, 4, 8)
PROCESS_VARIANTS = [{"type": name} for name in PROCESSES.names()] + [
    {"type": "gaussian", "schedule": schedule, "parameterization": parameterization}
    for schedule in ("linear", "cosine") for parameterization in ("x0", "eps", "v")]
SAMPLER_VARIANTS = [{"type": name} for name in SAMPLERS.names()] + [
    {"type": "ddim", "eta": 1.0}, {"type": "ddim", "steps": 20}, {"type": "ddim", "steps": 20, "eta": 1.0}]
# A finite step built on E[z0 | z_t] only shrinks a Gaussian's spread (Cauchy-Schwarz), most at few large steps:
# 21% measured for 20 DDIM steps with eta 1 on the linear schedule, 7% for DDPM's 100 on it. It never widens it.
SPREAD = (0.7 * STD, STD + 0.02)


class Exact(Denoiser):
    """The best any network can do on data drawn from N(MEAN, STD^2): E[target | z_t], in closed form.

    Signal and noise scales are read back through `corrupt`, so a process needs only to be linear in both."""

    def __init__(self, process: Process) -> None:
        super().__init__()
        self.process = process

    def forward(self, z_t, t, cond, masks=None):
        signal = self.process.corrupt(torch.ones_like(z_t), t, torch.zeros_like(z_t))
        sigma = self.process.corrupt(torch.zeros_like(z_t), t, torch.ones_like(z_t))
        z0 = MEAN + signal * STD**2 / (signal**2 * STD**2 + sigma**2) * (z_t - signal * MEAN)
        return Prediction(self.process.target(z0, (z_t - signal * z0) / sigma, t))


def test_samplers_draw_the_data_distribution():
    """Each process inverts its own target, and each sampler that accepts it lands on the data's moments.

    A wrong schedule, `to_z0`, posterior or step shows up as a shifted mean or a wrong spread; DDIM's
    `invert` then has to carry data to unit noise and `sample` back to the same clips."""
    cond, generator = Cond({}), torch.Generator().manual_seed(0)
    for entry in PROCESS_VARIANTS:
        process = PROCESSES.build(entry)
        z0 = MEAN + STD * torch.randn(SHAPE, generator=generator)
        noise, t = torch.randn(SHAPE, generator=generator), process.sample_t(SHAPE[0])
        z_t = process.corrupt(z0, t, noise)
        # eps divides by the signal scale, about 0.003 at the last cosine step: float32 is good to ~1e-4 there.
        assert torch.allclose(process.to_z0(process.target(z0, noise, t), z_t, t), z0, atol=1e-3), f"{entry}: to_z0 does not invert target"

        model, matched = Exact(process), 0
        for sampler_entry in SAMPLER_VARIANTS:
            sampler = SAMPLERS.build(sampler_entry)
            try:
                out = sampler.sample(model, process, SHAPE, cond, generator=generator)
            except TypeError:
                continue
            matched += 1
            assert abs(out.mean() - MEAN) < 0.02 and SPREAD[0] < out.std() < SPREAD[1], (
                f"{entry} under {sampler_entry}: mean {out.mean():.3f}, std {out.std():.3f}, not {MEAN}, {STD}")
        assert matched, f"{entry}: no registered sampler accepts it"

        if isinstance(process, GaussianDiffusion):
            ddim = DDIM()
            z_T = ddim.invert(model, process, z0, cond)
            assert abs(z_T.mean()) < 0.05 and abs(z_T.std() - 1) < 0.05, f"{entry}: inverted to mean {z_T.mean():.3f}, std {z_T.std():.3f}"
            back = ddim.sample(model, process, SHAPE, cond, start=z_T)
            assert (back - z0).abs().mean() < 0.05, f"{entry}: DDIM invert then sample moves a clip by {(back - z0).abs().mean():.3f}"
