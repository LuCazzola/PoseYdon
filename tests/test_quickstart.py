"""The quickstart on the synthetic corpus, for every registered model: train a few
steps, generate, and bring the result back onto the source rig as a file.

A model's own output has nothing to be compared with, so real clips go down the
same way back first, as if a model had generated them: normalized, denormalized,
rebuilt, exported with no clip of their own to borrow a facing from.
"""

from __future__ import annotations

import ast
import copy
import dataclasses
import importlib.util
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import tomllib
import zipfile
from functools import partial
from importlib.metadata import PackageNotFoundError, distribution
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import synthetic
import torch
import yaml
from lightning.pytorch.loggers import WandbLogger
from scipy.spatial.transform import Rotation

from poseydon.api import _load_weights
from poseydon.build.clips import CLIP_OPS
from poseydon.build.corpus import cache_dir, rig_cache
from poseydon.build.index import CorpusIndex
from poseydon.build.prepare import PREPARE as PREPARE_STAGES
from poseydon.build.prepare import chain_from, similarity
from poseydon.cli import main
from poseydon.conditioners.skeleton import JOINT_NAME_CACHE, JointNames
from poseydon.config import SampleConfig, TrainConfig, load, load_data, to_dict
from poseydon.core.batch import Masks
from poseydon.core.registry import entry_of
from poseydon.data.collate import collate
from poseydon.data.dataset import MotionDataset
from poseydon.export.rig import RigRecord
from poseydon.features import reconstruct
from poseydon.io.bvh import BVH
from poseydon.models import MODELS, Denoiser, LatentDenoiser, Prediction
from poseydon.models.base import CLEAN_MOTION
from poseydon.ops import Blend
from poseydon.ops.retarget_run import _whole_clip, decode_positions, find_clip, find_clip_of_rig
from poseydon.sampling.base import SAMPLERS, Control
from poseydon.sampling.diffusion import DDIM, DDPM
from poseydon.training.build import build_dataset, build_logger, build_model, build_process
from poseydon.training.recipe import check_recipe, read_recipe

# A conditioner's own argument, matched by the model's, so one left at its default breaks the run.
RUN = ["--data", synthetic.NAME, "--conditioners", "[{type: topology, max_path: 3}, tpose, norm_stats]"]
MAX_PATH = ["--model.max_path", "3"]
FRAMES = 16
KEEP = 4
HELD = 4e-2
TOL = 1e-5
# `poseydon sample` and `poseydon retarget` against `MotionPipeline.generate`, `inbetween`, `blend` and `retarget`:
# joint positions, as a fraction of the clip's extent.
SAME = 1e-5
# Frames `MotionPipeline.inbetween` holds, under `fk`, against the clip given: the same unit, float32 rounding apart.
HELD_FK = 1e-6
MAIN = "import sys; from poseydon.cli import main; sys.exit(main(sys.argv[1:]))"
# The line `train` prints when a wandb key is set and `wandb` is missing.
UNLOGGED = "training unlogged: a wandb key is set, but wandb is not installed (pip install wandb)"
CANNOT_GENERATE = {
    "modiffae": ("clean_motion", "an autoencoder: it denoises around a clip's latent, and `generate` supplies none"),
}


def _export(anim_file: Path, rig: str, out: Path) -> BVH:
    """`poseydon export` onto the source rig, as a user runs it for a generated clip."""
    assert main(["export", str(anim_file), "--corpus", str(synthetic.ROOT), "--rig", rig,
                 "--out", str(out), "--representation", "source"]) == 0
    return BVH.read(out)


def _exported(model: str, operation: str, anim_file: Path, rig: str, frames: int, out: Path, capsys) -> None:
    """``anim_file``, an operation's output, through `poseydon export` onto ``rig``: the source rig's structure,
    ``frames`` finite frames, and no translation on a joint other than the root."""
    back = _export(anim_file, rig, out)
    source = BVH.read(synthetic.RAW / "source" / rig / "rest.bvh")
    what = f"{model} on {rig}, {operation}"
    assert back.names == source.names, f"{what}: joint names differ from the source rig"
    np.testing.assert_array_equal(back.parents, source.parents, f"{what}: hierarchy differs")
    assert back.channels == source.channels, f"{what}: CHANNELS layout differs"
    extent = np.ptp(source.to_animation().global_positions()[0], axis=0).max()
    np.testing.assert_allclose(back.offsets, source.offsets, rtol=0, atol=TOL * extent, err_msg=f"{what}: OFFSET block")
    assert back.rotations.shape[0] == frames, f"{what}: {back.rotations.shape[0]} frames, asked for {frames}"
    assert np.isfinite(back.rotations).all() and np.isfinite(back.translations).all(), f"{what}: not finite"
    assert np.ptp(back.translations[:, 1:], axis=0).max() <= TOL * extent, f"{what}: a non-root joint translates"
    with capsys.disabled():
        print(f"\n{what}: exported, {frames} frames")


def _blend(model: str, checkpoint: Path) -> None:
    """Two clips of each rig cross-faded through the trained model's semantic latent, as `Blend` takes them.
    A model with no `encode` has no such latent, and `Blend` must refuse it rather than sample unblended motion."""
    config = load(SampleConfig, "sample", [*RUN, "--model", model, *MAX_PATH, "--sampler.steps", "4"])
    dataset, process, sampler = build_dataset(config), build_process(config), SAMPLERS.build(config.sampler)
    for rig in synthetic.RIGS:
        a, b = (collate([_whole_clip(dataset, find_clip(dataset, rig.name, c.action))]) for c in synthetic.CLIPS[1:3])
        frames = min(a.n_frames, b.n_frames)
        net = build_model(config, feature_dim=a.spec.dim).eval()
        _load_weights(net, torch.load(checkpoint, map_location="cpu", weights_only=True))
        masks = Masks(frames=torch.ones(1, frames, dtype=torch.bool), joints=a.masks.joints)
        shape = (1, a.n_joints, a.spec.dim, frames)
        if not hasattr(net, "encode"):
            z = torch.zeros(frames, 1, 1, 1)
            with pytest.raises(TypeError, match="has no `encode`"):
                Blend(z, z, schedule="linear").run(net, process, sampler, shape, a.cond, masks=masks)
            continue
        with torch.no_grad():
            (z_a, _), (z_b, _) = (net.encode(x.x[..., :frames], x.cond, masks) for x in (a, b))
            out = Blend(z_a, z_b, schedule="linear").run(net, process, sampler, shape, a.cond, masks=masks)
        what = f"{model} on {rig.name}, {synthetic.CLIPS[1].action} blended into {synthetic.CLIPS[2].action}"
        assert out.shape == (1, a.n_joints, a.spec.dim, frames), f"{what}: came out {tuple(out.shape)}"
        assert torch.isfinite(out).all(), f"{what}: not finite"


@pytest.mark.parametrize("model", sorted(MODELS.names()))
def test_quickstart(model: str, tmp_path, request, monkeypatch, capsys):
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the quickstart runs on the synthetic corpus")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    dataset = build_dataset(load(SampleConfig, "sample", RUN))
    with pytest.raises(FileNotFoundError, match=re.escape(str(cache_dir(dataset.root) / "joint_names_t5.npz"))):
        build_dataset(load(SampleConfig, "sample", ["--data", synthetic.NAME]))[0]

    for rig in synthetic.RIGS:
        up = np.eye(3)[rig.up]
        held = set(RigRecord.load(synthetic.ROOT, rig.name).fixed)
        reference = dataset._anim(find_clip_of_rig(dataset, rig.name))
        for clip in synthetic.CLIPS[1:]:
            item = _whole_clip(dataset, find_clip(dataset, rig.name, clip.action))
            features = dataset._normalizer(rig.name, item.spec).denormalize(item.features.astype("float64"))
            _, anim = reconstruct("fk", features, item.spec, reference)
            anim.save(tmp_path / "real.anim.npz")
            back = _export(tmp_path / "real.anim.npz", rig.name, tmp_path / "real.bvh")
            source = BVH.read(synthetic.RAW / "source" / rig.name / f"{clip.action}.bvh")
            what = f"{rig.name}/{clip.action}, real motion sent back as if generated"
            assert back.names == source.names and back.channels == source.channels, f"{what}: structure differs"
            np.testing.assert_array_equal(back.parents, source.parents, f"{what}: hierarchy differs")
            assert back.fps == pytest.approx(source.fps), f"{what}: frame time differs"
            lost = source.rotations.shape[0] - back.rotations.shape[0]
            assert 0 <= lost <= 1, f"{what}: {lost} frames short of the source (a velocity costs one)"
            keep = [j for j, name in enumerate(source.names) if name not in held]
            got = back.to_animation().global_positions()[:, keep]
            # A generated clip has no record of a clip's own joint translation, so a stretched joint is held at its offset.
            rigid = source.to_animation()
            for j in [rigid.names.index(joint.name) for joint in rig.joints if joint.stretch]:
                rigid.translations[:, j] = rigid.offsets[j]
            want = rigid.global_positions()[: len(got), keep]
            extent = np.ptp(want[0], axis=0).max()
            np.testing.assert_allclose(back.offsets, source.offsets, rtol=0, atol=TOL * extent, err_msg=f"{what}: OFFSET block")
            scale, rotation, shift = similarity(got.reshape(-1, 3), want.reshape(-1, 3))
            miss = np.abs(scale * got @ rotation.T + shift - want).max() / extent
            assert miss <= TOL, f"{what}: joints {miss:.2e} of extent off the source after one rigid fit"
            assert abs(scale - 1.0) <= TOL, f"{what}: came back at {scale:.6f} times the source's size"
            assert np.abs(rotation @ up - up).max() <= TOL, f"{what}: tilted off the source's up axis"
            assert abs(shift @ up) <= TOL * extent, f"{what}: {shift @ up:.2e} off the source's height"

    # Without the FBX SDK, an FBX export ends in one line that names both ways to install it.
    if importlib.util.find_spec("fbx") is None:
        corpus = tmp_path / "fbx_corpus"
        shutil.copytree(synthetic.ROOT, corpus)
        rest = rig_cache(corpus, rig.name) / "rest.fbx"
        rest.parent.mkdir(parents=True, exist_ok=True)
        rest.write_bytes(b"")
        capsys.readouterr()
        code = main(["export", str(tmp_path / "real.anim.npz"), "--corpus", str(corpus), "--rig", rig.name,
                     "--out", str(tmp_path / "real.fbx"), "--format", "fbx", "--representation", "source"])
        err = capsys.readouterr().err
        assert code == 2 and len(err.strip().splitlines()) == 1, f"FBX export without the SDK: exit {code}, {err[-500:]}"
        for route in ("Autodesk FBX SDK", "pip install", "uv sync --group fbx"):
            assert route in err, f"FBX export without the SDK does not say {route!r}: {err}"

    encodes = hasattr(MODELS.get(model), "encode")
    (giver, action), target = (synthetic.RIGS[0].name, synthetic.CLIPS[1].action), synthetic.RIGS[1].name
    written = f"{giver}_{action}__to__{target}.npz"
    pair = f"[{{content: {{rig: {giver}, action: {action}}}, target: {target}}}]"
    validation = ["--validation.pairs", pair, "--validation.guidance_scales", "[1.0]"] if encodes else ["--validation", "null"]
    with monkeypatch.context() as hidden:
        hidden.setenv("WANDB_API_KEY", "x")
        hidden.setitem(sys.modules, "wandb", None)
        capsys.readouterr()
        assert main(["train", *RUN, "--model", model, *MAX_PATH, "--trainer", "debug", *validation,
                     "--out", str(tmp_path / "runs"), "--quiet"]) == 0
        err = capsys.readouterr().err
        assert UNLOGGED in err, f"{model}: train with a wandb key and no wandb did not say it runs unlogged: {err[-500:]}"
    checkpoint = next((tmp_path / "runs").glob("*/checkpoints/last.ckpt"))
    try:
        distribution("wandb")
        installed = True
    except PackageNotFoundError:
        installed = False
    monkeypatch.setenv("WANDB_API_KEY", "x")
    capsys.readouterr()
    logger = build_logger(load(TrainConfig, "train", [*RUN, "--model", model, *MAX_PATH]), tmp_path / "wandb")
    if installed:
        assert isinstance(logger, WandbLogger), f"{model}: a key with wandb installed gave {type(logger).__name__}, not a WandbLogger"
    else:
        assert logger is None, f"{model}: a key with wandb not installed gave {type(logger).__name__}, not None"
        err = capsys.readouterr().err
        assert UNLOGGED in err, f"{model}: a key with wandb not installed did not say it runs unlogged: {err[-500:]}"
    _blend(model, checkpoint)
    recorded = read_recipe(checkpoint.parents[1])["reconstruct"]
    if encodes:
        # Validation, `retarget` and `sample` read the recipe's reconstruction; an explicit `--reconstruct` wins.
        watched = np.load(checkpoint.parents[1] / "retargets" / "step-0" / "g1" / written)
        assert str(watched["reconstruct"]) == recorded, f"{model}: validation reconstructs differently from its recipe"
        for chosen in ([], ["--reconstruct.type", "fk"]):
            out = tmp_path / "retarget" / "-".join(chosen)
            assert main(["retarget", *RUN, "--model", model, *MAX_PATH, "--checkpoint", str(checkpoint),
                         "--content", f"{giver}/{action}", "--target", target, "--out", str(out), *chosen]) == 0
            used = str(np.load(out / written)["reconstruct"])
            assert used == (chosen[-1] if chosen else recorded), f"{model}: retarget {chosen} reconstructed with {used}"
        # The default run's clip, on the target rig, as long as the content clip: the raw clip less the frame a velocity costs.
        default = tmp_path / "retarget" / "-".join([])
        _exported(model, "retarget", default / written.replace(".npz", ".anim.npz"), target, synthetic.CLIPS[1].frames - 1,
                  tmp_path / "retargeted.bvh", capsys)
        # Blend named in the config: a clip of each rig cross-faded, sampled on the last rig.
        mix = f"{{type: blend, reference: {giver}/{action}, target: {target}/{synthetic.CLIPS[3].action}, schedule: linear}}"
        blended = tmp_path / "blend"
        assert main(["sample", *RUN, "--model", model, *MAX_PATH, "--checkpoint", str(checkpoint), "--operation", mix,
                     "--skeleton", synthetic.RIGS[-1].name, "--sampler.steps", "4", "--n_frames", str(FRAMES),
                     "--n_samples", "2", "--out", str(blended)]) == 0
        for i in range(2):
            got = np.load(blended / f"{synthetic.RIGS[-1].name}__sample_{i:03d}.positions.npy")
            assert got.shape[0] == FRAMES and np.isfinite(got).all(), f"{model}: blend sample {i} is {got.shape}"
        _exported(model, "blend", blended / f"{synthetic.RIGS[-1].name}__sample_000.anim.npz", synthetic.RIGS[-1].name,
                  FRAMES, tmp_path / "blended.bvh", capsys)
    # In-betweening named in the config: the clip's first and last KEEP frames held, the rest generated, on a
    # strided ladder whose last step is not t=0. Root-relative, since the root path runs through the generated
    # middle; holding nothing measures 0.19 here.
    rig, clip, held = synthetic.RIGS[0].name, synthetic.CLIPS[1].action, tmp_path / "inbetween"
    inbetween = ["sample", *RUN, "--model", model, *MAX_PATH, "--checkpoint", str(checkpoint), "--operation",
                 f"{{type: inbetween, clip: {rig}/{clip}, head: {KEEP}, tail: {KEEP}}}", "--sampler.steps", "4",
                 "--n_frames", str(FRAMES), "--n_samples", "1", "--out", str(held)]
    assert main(inbetween) == 0
    item = _whole_clip(dataset, find_clip(dataset, rig, clip))
    features = dataset._normalizer(rig, item.spec).denormalize(item.features[:FRAMES].astype("float64"))
    want, _ = reconstruct(recorded, features, item.spec, dataset._anim(find_clip_of_rig(dataset, rig)))
    got = np.load(held / f"{rig}__sample_000.positions.npy")
    pose = [*range(KEEP), *range(FRAMES - KEEP, FRAMES)]
    off = np.abs((got - got[:, :1]) - (want - want[:, :1]))[pose].max() / np.ptp(want[0], axis=0).max()
    assert off <= HELD, f"{model} on {rig}, in-betweened: its held frames are {off:.2e} of extent off {rig}/{clip}"
    _exported(model, "inbetween", held / f"{rig}__sample_000.anim.npz", rig, FRAMES, tmp_path / "inbetweened.bvh", capsys)
    for rig in synthetic.RIGS:
        sample = ["sample", *RUN, "--model", model, *MAX_PATH, "--checkpoint", str(checkpoint), "--skeleton", rig.name,
                  "--sampler.steps", "4", "--n_frames", str(FRAMES), "--n_samples", "1", "--out", str(tmp_path / "samples")]
        if model in CANNOT_GENERATE:
            missing, reason = CANNOT_GENERATE[model]
            with pytest.raises(KeyError, match=missing):
                main(sample)
            pytest.xfail(reason)
        capsys.readouterr()
        assert main(sample) == 0
        assert f"reconstruct={recorded}" in capsys.readouterr().out, f"{model}: sample reconstructs differently from its recipe"
        _exported(model, "generate", tmp_path / "samples" / f"{rig.name}__sample_000.anim.npz", rig.name, FRAMES,
                  tmp_path / "generated.bvh", capsys)


WHEEL_RIG = synthetic.RIGS[0].name
PREPARE = ["prepare", "--data", synthetic.NAME]
ANYTOP = ["--model", "anytop"]
MODIFFAE = ["--model", "modiffae"]
DATA = load_data(synthetic.NAME)
USER_PREPARE = [*PREPARE, "--custom_imports", "mine",
                f"--data.prepare={json.dumps([*map(entry_of, DATA.prepare), {'type': 'mine_stage'}])}",
                f"--data.clips={json.dumps([*map(entry_of, DATA.clips), {'type': 'mine_filter'}])}"]
# A model of the user's own, in `mine.py` beside the run: the wheel knows it only through `--custom_imports`.
# It notes the command that ran it, so the test sees it both trained and sampled.
MINE = ["--custom_imports", "mine", "--model.type", "mine"]
USER_MODEL = """
import sys
import dataclasses
from typing import ClassVar
from poseydon.build.clips import CLIP_OPS, ClipOp
from poseydon.build.prepare import PrepareStage
from poseydon.models import MODELS, AnyTop

@MODELS.register("mine")
class Mine(AnyTop):
    def forward(self, *args, **kwargs):
        with open("mine.calls", "a") as calls:
            calls.write(sys.argv[1] + "\\n")
        return super().forward(*args, **kwargs)

def note(what):
    with open(what + ".calls", "a") as calls:
        calls.write(sys.argv[1] + "\\n")

@dataclasses.dataclass(frozen=True)
class MineStage(PrepareStage):
    name: ClassVar[str] = "mine_stage"

    def apply(self, anim, params):
        note("mine_stage")
        return anim

    def invert(self, anim, params):
        return anim

@CLIP_OPS.register("mine_filter")
class MineFilter(ClipOp):
    name = "mine_filter"

    def windows(self, anim, clip_id):
        note("mine_filter")
        return [(0, anim.n_frames, 1)]
"""


def _train(model: list[str]) -> list[str]:
    return [*RUN, *model, *MAX_PATH, "--trainer", "debug", "--validation", "null"]


def _sample(model: list[str]) -> list[str]:
    return [*RUN, *model, *MAX_PATH, "--skeleton", WHEEL_RIG, "--sampler.steps", "4", "--n_frames", str(FRAMES),
            "--n_samples", "1"]


def _quickstart(model: list[str], prepare: list[str] = PREPARE, imports: list[str] | None = None) -> list[list[str]]:
    return [
        prepare,
        ["train", *_train(model), "--out", "runs", "--quiet"],
        ["sample", *_sample(model), "--checkpoint", "runs/*/checkpoints/last.ckpt", "--out", "samples"],
        ["export", f"samples/{WHEEL_RIG}__sample_000.anim.npz", "--corpus", str(synthetic.ROOT), "--rig", WHEEL_RIG,
         "--out", "generated.bvh", "--representation", "source", *(imports or [])],
    ]


TRAIN, SAMPLE, QUICKSTART = _train(ANYTOP), _sample(ANYTOP), _quickstart(ANYTOP)
USER_LIST = ["list", "--custom_imports", "mine"]
USER_QUICKSTART = [f"open('mine.py', 'w').write({USER_MODEL!r})", *_quickstart(MINE, USER_PREPARE, ["--custom_imports", "mine"]),
                   USER_LIST]
# The same four steps as Python, the way the user guide's quickstart writes them.
PYTHON_QUICKSTART = f"""
from poseydon.api import export, prepare, sample, train
from poseydon.config import CorpusConfig, SampleConfig, TrainConfig, load
prepare(load(CorpusConfig, "build", {PREPARE[1:]!r}))
run = train(load(TrainConfig, "train", {TRAIN!r}), out="runs", progress_bar=False)
clip, = sample(load(SampleConfig, "sample", {SAMPLE!r}), checkpoint=run / "checkpoints" / "last.ckpt", out="samples")
export(clip, corpus={str(synthetic.ROOT)!r}, rig={WHEEL_RIG!r}, out="generated.bvh", representation="source")
"""


def _ended(run: subprocess.CompletedProcess[str]) -> str:
    """How a failed subprocess ended: the end of its stderr, or, killed by a signal, its return code, the end of its
    stderr and the Python stack `PYTHONFAULTHANDLER` left there, without the long module list that follows it."""
    if run.returncode >= 0:
        return run.stderr[-500:]
    before, fatal, stack = run.stderr.partition("Fatal Python error")
    shown = before[-500:] + fatal + stack.split("\nExtension modules:")[0]
    return f"return code {run.returncode} ({signal.strsignal(-run.returncode)})\n{shown}"


# Off in `gate`: it installs torch and the CUDA wheels. Meant for the nightly run (milestone 2).
DECLARED_DEPS = os.environ.get("POSEYDON_WHEEL_DECLARED_DEPS") == "1"
@pytest.mark.parametrize(("commands", "missing", "declared"), [
    pytest.param([["list", "models"]], None, False, id="list"),
    pytest.param([["train", "--print-config"]], None, False, id="train"),
    pytest.param([PREPARE], None, False, id="prepare"),
    pytest.param(QUICKSTART, None, False, id="quickstart"),
    pytest.param([PYTHON_QUICKSTART], None, False, id="quickstart-python"),
    pytest.param(USER_QUICKSTART, None, False, id="quickstart-user-model"),
    *([pytest.param(QUICKSTART, None, True, id="quickstart-declared-deps"),
       pytest.param(QUICKSTART, None, "link", id="quickstart-link-declared-deps")] if DECLARED_DEPS else []),
])
def test_wheel_outside_the_checkout(commands: list[list[str] | str], missing: str | None, declared: bool | str,
                                    tmp_path, monkeypatch):
    """The wheel's own files, run from an empty folder with the checkout out of reach.
    Its dependencies are this environment's (`PYTHONPATH`), so the wheel's declared ones are not checked,
    unless `declared`: then it installs them alone, at the versions of `uv.lock`.
    With `declared` as "link", poseydon itself comes from the readme's repository link at the tested commit (`HEAD`),
    not from the built wheel.
    The user case registers a model, a prepare stage and a clip op of the user's own, and `poseydon list` names them.
    `missing` is a file a command still looks for in the working folder: an expected failure.
    `prepare` builds the synthetic corpus from its raw files alone, written there first.
    An argument holding `*` is a path globbed in that folder when its command runs; a string step is Python.
    The built wheel must also carry the metadata a package index shows (readme, licence, project links, absolute image and link URLs)."""
    python, empty = tmp_path / "venv" / "bin" / "python", tmp_path / "empty"
    empty.mkdir()
    prepares = any(isinstance(c, list) and c[:1] == ["prepare"] for c in commands) or PYTHON_QUICKSTART in commands
    if prepares:
        with monkeypatch.context() as here:
            here.chdir(empty)
            synthetic.write_raw()
    for step in (["uv", "build", "--wheel", "-o", str(tmp_path / "dist")],
                 ["uv", "venv", str(tmp_path / "venv"), "--python", sys.executable]):
        subprocess.run(step, check=True, capture_output=True)
    wheel = next((tmp_path / "dist").glob("*.whl"))
    with zipfile.ZipFile(wheel) as built:
        names = built.namelist()
        metadata = built.read(next(n for n in names if n.endswith(".dist-info/METADATA"))).decode()
    lines = metadata.splitlines()
    for found, what in [
        ("Description-Content-Type: text/markdown" in lines, "Markdown content type"),
        (Path("README.md").read_text(encoding="utf-8") in metadata, "readme text"),
        ("License-Expression: Apache-2.0" in lines, "Apache-2.0 licence"),
        (any(n.endswith(".dist-info/licenses/LICENSE") for n in names), "LICENSE file"),
        ("Project-URL: Repository, https://github.com/LuCazzola/PoseYdon" in lines, "Repository link"),
        ("Project-URL: Documentation, https://lucazzola-docs.github.io/PoseYdon/" in lines, "Documentation link"),
        (all(src.startswith("https://") for src in re.findall(r'src="([^"]*)"', metadata)), "image src that is an absolute https:// URL"),
        (all(to.startswith("https://") for to in re.findall(r"\]\(([^)]*)\)", metadata)), "Markdown links that are all absolute https:// URLs"),
    ]:
        assert found, f"the wheel's METADATA has no {what}, so a package index shows none"
    if declared:
        uv = tomllib.loads(Path("pyproject.toml").read_text())["tool"]["uv"]
        torch_index = next(i["url"] for i in uv["index"] if i["name"] == uv["sources"]["torch"]["index"])
        source, hint = str(wheel), ""
        if declared == "link":
            link = re.search(r'pip install "(git\+https://[^"]+)"', Path("README.md").read_text(encoding="utf-8"))
            assert link, 'README.md shows no `pip install "git+https://..."` command'
            commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
            source = f"{link[1]}@{commit}"
            hint = f"\nThe case installs commit {commit} from {link[1]}: if it is not on GitHub, push it first."
        locked = tmp_path / "locked.txt"
        # PyPI ranks first, so only the lock's `+cu130` torch comes from the torch index: that index
        # sends `cuda-toolkit` to a host outside the network's reach.
        for step in (["uv", "export", "--frozen", "--no-dev", "--no-default-groups", "--no-hashes",
                      "--no-emit-project", "-o", str(locked)],
                     ["uv", "pip", "install", "--python", str(python), source, "-c", str(locked),
                      "--default-index", torch_index, "--index", "https://pypi.org/simple",
                      "--index-strategy", "unsafe-best-match"]):
            done = subprocess.run(step, capture_output=True, text=True, check=False)
            assert done.returncode == 0, f"`{' '.join(step[:3])}` for the wheel's declared dependencies: {done.stderr[-500:]}{hint}"
        # A wandb key reaches the run, and `wandb` is not a declared dependency, so `train` must run unlogged.
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "WANDB_API_KEY")}
        env |= {"WANDB_MODE": "disabled", "WANDB_API_KEY": "x", "HOME": str(tmp_path)}
    else:
        subprocess.run(["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)], check=True,
                       capture_output=True)
        env = {**os.environ, "PYTHONPATH": str(Path(np.__file__).parents[1]), "WANDB_MODE": "disabled"}
    env["PYTHONFAULTHANDLER"] = "1"  # a subprocess killed by a signal leaves its Python stack in stderr
    probe = subprocess.run([python, "-c", "import poseydon; print(poseydon.__file__)"], cwd=empty, env=env,
                           capture_output=True, text=True, check=False)
    assert probe.returncode == 0, f"`import poseydon` from the wheel: {_ended(probe)}"
    where = probe.stdout
    assert str(tmp_path) in where, f"poseydon was imported from {where.strip()}, not from the wheel"
    if declared == "link":
        site = Path(where.strip()).parents[1]
        assert site.is_relative_to(tmp_path / "venv"), f"poseydon was imported from {where.strip()}, not from the new environment"
        direct = next(site.glob("poseydon-*.dist-info/direct_url.json"))
        installed = json.loads(direct.read_text(encoding="utf-8"))["vcs_info"]["commit_id"]
        assert installed == commit, f"the link installed commit {installed}, not the tested {commit}"
    listed = ""
    for command in commands:
        if isinstance(command, str):
            argv, what = [python, "-c", command], "the quickstart's Python from the wheel"
        else:
            command = [str(next(empty.glob(a), a)) if "*" in a else a for a in command]
            argv, what = [python, "-c", MAIN, *command], f"`poseydon {' '.join(command)}` from the wheel"
        run = subprocess.run(argv, cwd=empty, env=env, capture_output=True, text=True, check=False)
        if missing:
            assert run.returncode != 0 and missing in run.stderr, f"{what} no longer fails on {missing}: {run.stderr[-500:]}"
            pytest.xfail(f"{what} reads {missing} from the working folder, and the wheel carries none")
        assert run.returncode == 0, f"{what}: {_ended(run)}"
        if declared and isinstance(command, list) and command[0] == "train":
            assert UNLOGGED in run.stderr, f"{what}: a wandb key with no wandb did not say it trains unlogged: {run.stderr[-500:]}"
        if command == USER_LIST:
            listed = run.stdout
    if commands == USER_QUICKSTART:
        ran = set((empty / "mine.calls").read_text().split()) if (empty / "mine.calls").is_file() else set()
        assert ran == {"train", "sample"}, f"the user's own model ran under {sorted(ran)}, not under train and sample"
        for what, kind, registry in (("mine_stage", "prepare", PREPARE_STAGES), ("mine_filter", "clips", CLIP_OPS)):
            noted = set((empty / f"{what}.calls").read_text().split()) if (empty / f"{what}.calls").is_file() else set()
            assert "prepare" in noted, f"the user's {kind} `{what}` did not run under prepare"
            block = ("\n" + listed).split(f"\n{kind}:\n", 1)[-1].split(":\n", 1)[0]
            names = [f"  {name}\n" for name in [*registry.names(), what]]
            assert all(n in block for n in names), f"`poseydon list --custom_imports mine` does not print {what} beside the library's {kind}"
        models = ("\n" + listed).split("\nmodels:\n", 1)[-1].split(":\n", 1)[0]
        assert "  mine\n" in models, "`poseydon list --custom_imports mine` does not print the user's model"
    if commands in (QUICKSTART, [PYTHON_QUICKSTART], USER_QUICKSTART):
        back = BVH.read(empty / "generated.bvh")
        source = BVH.read(empty / synthetic.RAW / "source" / WHEEL_RIG / "rest.bvh")
        what = f"the quickstart from the wheel on {WHEEL_RIG}"
        assert back.names == source.names, f"{what}: joint names differ from the source rig"
        np.testing.assert_array_equal(back.parents, source.parents, f"{what}: hierarchy differs")
        assert back.rotations.shape[0] == FRAMES, f"{what}: {back.rotations.shape[0]} frames, asked for {FRAMES}"
    if prepares:
        index = CorpusIndex.load(empty / synthetic.ROOT / "index.jsonl")
        want = {(rig.name, clip.action) for rig in synthetic.RIGS for clip in synthetic.CLIPS[1:]}
        assert {(r.skeleton, r.action) for r in index.records} == want, f"{what}: the index holds other clips"
        assert all((empty / synthetic.ROOT / r.path).is_file() for r in index.records), f"{what}: an indexed clip has no file"


_GLB_BUILT: dict = {}
RUN_GLB = ["--data", "synthetic_glb", "--conditioners", "[{type: topology, max_path: 3}, tpose, norm_stats]"]


@pytest.mark.parametrize("model", sorted(MODELS.names()))
def test_generated_glb(model: str, tmp_path, request, monkeypatch):
    """A clip of every operation the model runs, on a GLB rig of `synthetic_glb`: generate and in-between, and retarget
    and blend for a model with `encode`. Each one is written by `poseydon export --format glb` onto the rig's rest asset:
    read back, it has the source GLB's node names and parents and the frames asked. The motion verifier judges each file
    with the clip it was written from. It fits one similarity first, so it does not see a clip that is turned or lifted
    as a whole."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the generated GLB runs on the synthetic corpus")
    monkeypatch.setenv("WANDB_MODE", "disabled")
    import synthetic_glb  # noqa: PLC0415 - the GLB corpus is built by this test, so it is imported where it is used
    from poseydon.core.animation import Animation  # noqa: PLC0415 - only this test reads a clip's frame rate
    from poseydon.io.gltf import GLB  # noqa: PLC0415 - only this test reads a GLB back
    from scripts.verify_motion import file_case, judge  # noqa: PLC0415 - only this test runs the motion verifier
    from tools.verify.report import Status  # noqa: PLC0415 - only this test reads a verdict

    if not _GLB_BUILT:
        synthetic_glb.build()
        _GLB_BUILT["done"] = True
    glb = RUN_GLB
    assert main(["train", *glb, "--model", model, *MAX_PATH, "--trainer", "debug", "--validation", "null",
                 "--out", str(tmp_path / "runs"), "--quiet"]) == 0
    ckpt = next((tmp_path / "runs").glob("*/checkpoints/last.ckpt"))

    def sample(operation: str, rig: str, *args: str) -> Path:
        assert main(["sample", *glb, "--model", model, *MAX_PATH, "--checkpoint", str(ckpt), *args,
                     "--sampler.steps", "4", "--n_frames", str(FRAMES), "--n_samples", "1",
                     "--out", str(tmp_path / operation)]) == 0
        return tmp_path / operation / f"{rig}__sample_000.anim.npz"

    made = []
    if model not in CANNOT_GENERATE:
        made.append(("generate", sample("generate", "Critter", "--skeleton", "Critter"), "Critter", FRAMES))
    made.append(("inbetween", sample("inbetween", "Critter", "--operation",
                                     f"{{type: inbetween, clip: Critter/Carried, head: {KEEP}, tail: {KEEP}}}"),
                 "Critter", FRAMES))
    if model in CANNOT_GENERATE or hasattr(MODELS.get(model), "encode"):
        assert main(["retarget", *glb, "--model", model, *MAX_PATH, "--checkpoint", str(ckpt),
                     "--content", "Critter/Carried", "--target", "Mite", "--out", str(tmp_path / "retarget")]) == 0
        content = next(r for r in CorpusIndex.load(synthetic_glb.ROOT / "index.jsonl").records
                       if (r.skeleton, r.action) == ("Critter", "Carried"))
        # a retarget is one frame shorter than its content clip, as in the BVH one
        made.append(("retarget", tmp_path / "retarget" / "Critter_Carried__to__Mite.anim.npz", "Mite", content.n_frames - 1))
        made.append(("blend", sample("blend", "Mite", "--operation",
                                     "{type: blend, reference: Critter/Carried, target: Mite/Walk, schedule: linear}",
                                     "--skeleton", "Mite"), "Mite", FRAMES))
    for operation, file, rig, frames in made:
        out = tmp_path / f"{operation}.glb"
        assert main(["export", str(file), "--corpus", str(synthetic_glb.ROOT), "--rig", rig, "--out", str(out),
                     "--format", "glb", "--representation", "source"]) == 0
        back = GLB.read(out, animation=(0,), fps=Animation.load(file).fps)
        source = GLB.read(synthetic_glb.RAW / "source" / "glb" / f"{rig}.glb", None)
        what = f"{model} on {rig}, {operation}"
        assert back.names == source.names, f"{what}: node names differ from the source GLB"
        np.testing.assert_array_equal(back.parents, source.parents, f"{what}: hierarchy differs")
        assert len(back.frames()) == frames, f"{what}: {len(back.frames())} frames, asked for {frames}"
        report = judge(file_case(out, None, tmp_path / "verify", synthetic_glb.NAME, rig, file), sheets=False)
        assert report.verdict is Status.PASS, f"{what}: {report.summary()}"
        passed = {c.id for c in report.checks if c.status is Status.PASS}
        assert {"C1", "C2a", "C5-stability"} <= passed, f"{what}: {report.summary()}"


def _shifted(anim, by, joint: int = 0):
    """A copy of ``anim`` whose ``joint`` moves by ``by`` (one offset, or one per frame) in its parent's space."""
    translations = anim.translations.copy()
    translations[:, joint] += by
    return dataclasses.replace(anim, translations=translations)


def _longer_neck(anim, bone):
    head = anim.names.index("Head")
    return _shifted(anim, anim.translations[:, head], head)


def _noisy(anim, bone):
    noise = np.random.default_rng(0).normal(scale=0.1 * bone, size=anim.translations.shape)
    return dataclasses.replace(anim, translations=anim.translations + noise)


def _held(anim, bone):
    first = np.zeros(anim.n_frames, dtype=int)
    return dataclasses.replace(anim, rotations=anim.rotations[first], translations=anim.translations[first])


# Judge -> (the break it must find, the other judges that fail on that break too). Joint 0 is the root.
BREAKS = {
    "foot_skate": (lambda anim, bone: _shifted(anim, np.outer(0.03 * np.arange(anim.n_frames), [1, 0, 0])), set()),
    "bone_length_drift": (_longer_neck, set()),
    "ground_penetration": (lambda anim, bone: _shifted(anim, [0, -bone, 0]), set()),
    "jitter": (_noisy, {"bone_length_drift", "foot_skate", "ground_penetration"}),
    "frozen_motion": (_held, set()),
    "root_teleport": (lambda anim, bone: _shifted(
        anim, np.outer(np.arange(anim.n_frames) >= anim.n_frames // 2, [3 * bone, 0, 0])), {"foot_skate"}),
}


def _footless(rigs: Path, *names: str) -> Path:
    """A copy of the synthetic rigs at ``rigs``, in which the manifest of each rig in ``names`` names no feet."""
    import yaml  # noqa: PLC0415 - only the judge tests edit a manifest

    shutil.copytree(synthetic.ROOT / "rigs", rigs)
    for name in names:
        manifest = rigs / name / "manifest.yaml"
        content = yaml.safe_load(manifest.read_text())
        del content["foot_joints"]
        manifest.write_text(yaml.safe_dump(content, sort_keys=False))
    return rigs


@pytest.mark.parametrize("judge", BREAKS)
def test_judges(judge: str, tmp_path, request, capsys):
    """`poseydon judge` passes a clean clip on every judge and fails it once broken: on ``judge``, and on no judge that
    `BREAKS` does not name for that break. `poseydon.api.judge` gives what the command prints."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the judges are tried on the synthetic corpus")
    from poseydon import Rig, api  # noqa: PLC0415 - imported here, so a missing name fails these tests alone
    from poseydon.core.animation import Animation  # noqa: PLC0415 - only the judge tests edit a prepared clip
    from poseydon.judge import JUDGES  # noqa: PLC0415 - imported here, so a missing module fails these tests alone

    assert set(BREAKS) == set(JUDGES.names()), "every judge has its break in BREAKS"
    clean = synthetic.ROOT / "clips" / "Biped" / "idle.npz"
    offsets = Rig.load(synthetic.ROOT, "Biped").template.offsets
    lengths = np.linalg.norm(offsets[1:], axis=-1)
    edit, others = BREAKS[judge]
    broken = tmp_path / "Biped__broken.anim.npz"
    edit(Animation.load(clean), lengths[lengths > 1e-8].mean()).save(broken)

    def verdicts(clip: Path, code: int) -> list[dict]:
        capsys.readouterr()
        assert main(["judge", str(clip), "--corpus", str(synthetic.ROOT)]) == code, capsys.readouterr()
        printed = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
        assert [v["judge"] for v in printed] == JUDGES.names(), f"{clip}: one line per judge"
        assert all(set(v) == {"clip", "judge", "value", "threshold", "pass"} for v in printed), printed
        assert printed == api.judge([clip], synthetic.ROOT), f"{clip}: the API and the command disagree"
        return printed

    assert all(v["pass"] is True for v in verdicts(clean, 0))
    printed = verdicts(broken, 1)
    failed = {v["judge"] for v in printed if not v["pass"]}
    assert judge in failed, f"{judge} passes its own break: {printed}"
    assert failed <= {judge} | others, f"{judge}'s break also fails {sorted(failed - {judge} - others)}: {printed}"

    if judge != "foot_skate":
        return
    footless = _footless(tmp_path / "rigs", "Biped")
    rest = [name for name in JUDGES.names() if name != "foot_skate"]
    reason = "the rig names no feet"

    def unjudged(clips: list, code: int) -> tuple[list[dict], list[str]]:
        capsys.readouterr()
        argv = ["judge", *map(str, clips), "--corpus", str(synthetic.ROOT), "--rigs-dir", str(footless)]
        assert main(argv) == code, capsys.readouterr()
        said = capsys.readouterr()
        return [json.loads(line) for line in said.out.splitlines()], said.err.splitlines()

    printed, lines = unjudged([broken, clean], 0)
    assert [(v["clip"], v["judge"]) for v in printed] == [(str(c), j) for c in (broken, clean) for j in rest], printed
    assert all(set(v) == {"clip", "judge", "value", "threshold", "pass"} for v in printed), printed
    assert f"foot_skate: 0 clips, 0 passed, 0 failed, 2 not judged: {reason}" in lines, lines
    assert "jitter: 2 clips, 2 passed, 0 failed" in lines, lines
    records = []
    assert api.judge([broken, clean], synthetic.ROOT, rigs_dir=footless, not_judged=records) == printed
    assert records == [{"clip": str(c), "judge": "foot_skate", "reason": reason} for c in (broken, clean)], records

    quad = synthetic.ROOT / "clips" / "Quad" / f"{synthetic.CLIPS[0].action}.npz"
    # The first clip holds the rest pose, so `frozen_motion` fails it.
    printed, lines = unjudged([clean, quad], 1)
    assert [v["clip"] for v in printed if v["judge"] == "foot_skate"] == [str(quad)], printed
    assert [v["judge"] for v in printed if not v["pass"]] == ["frozen_motion"], printed
    assert f"foot_skate: 1 clips, 1 passed, 0 failed, 1 not judged: {reason}" in lines, lines

    bone = lengths[lengths > 1e-8].mean()
    sunk = tmp_path / "Biped__sunk.anim.npz"
    BREAKS["ground_penetration"][0](Animation.load(clean), bone).save(sunk)
    printed, _ = unjudged([sunk], 1)
    assert [v["judge"] for v in printed if not v["pass"]] == ["ground_penetration"], printed

    nan = tmp_path / "Biped__nan.anim.npz"
    _shifted(Animation.load(clean), [np.nan, 0, 0]).save(nan)
    printed, _ = unjudged([nan], 1)
    assert [v["judge"] for v in printed] == rest, printed
    assert all(v["value"] is None and v["pass"] is False for v in printed), printed


def test_thresholds_come_from_the_corpus(tmp_path, request, capsys):
    """`poseydon judge --calibrate` writes a threshold per judge that the corpus's own clips pass at its percentile, and
    `--thresholds` judges with it."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the judges are tried on the synthetic corpus")
    import yaml  # noqa: PLC0415 - only this test reads a thresholds file
    from poseydon import api  # noqa: PLC0415 - only the judge tests call the API in this process
    from poseydon.judge import JUDGES  # noqa: PLC0415 - imported here, so a missing module fails these tests alone

    root, file = str(synthetic.ROOT), tmp_path / "out" / "thresholds.yaml"
    corpus = ["--corpus", root]
    assert main(["judge", "--calibrate", *corpus, "--out", str(file)]) == 0, capsys.readouterr()
    written = yaml.safe_load(file.read_text())
    entries = written["judges"]
    assert written["percentile"] == 99, written
    assert list(entries) == JUDGES.names(), "one entry per judge"
    for name, entry in entries.items():
        assert isinstance(entry["unit"], str) and entry["unit"] and entry["clips"] == 8, f"{name}: {entry}"
    assert "not_calibrated" not in written, written

    def verdicts(clips: list, code: int, *more: str) -> list[dict]:
        capsys.readouterr()
        assert main(["judge", *map(str, clips), *corpus, *more]) == code, capsys.readouterr()
        return [json.loads(line) for line in capsys.readouterr().out.splitlines()]

    clips = [synthetic.ROOT / r.path for r in CorpusIndex.load(synthetic.ROOT / "index.jsonl").records]
    printed = verdicts(clips, 0, "--thresholds", str(file))
    for name, entry in entries.items():
        mine = [v for v in printed if v["judge"] == name]
        assert len(mine) == len(clips) == 8 and all(v["threshold"] == entry["threshold"] for v in mine), f"{name}: {mine}"
        assert sum(v["pass"] for v in mine) / len(mine) >= written["percentile"] / 100, f"{name}: {mine}"
        if name == "bone_length_drift":
            assert entry["source"] == "default" and entry["threshold"] == 0.01, f"{name}: {entry}"
        else:
            extreme = (min if name == "frozen_motion" else max)(v["value"] for v in mine)
            assert entry["source"] == "corpus", f"{name}: {entry}"
            assert entry["threshold"] == pytest.approx(extreme, rel=1e-3), f"{name}: looser or tighter than the corpus"

    clip = synthetic.ROOT / "clips" / "Biped" / "idle.npz"
    calibrated = verdicts([clip], 0, "--thresholds", str(file))
    strict = tmp_path / "strict.yaml"
    strict.write_text(yaml.safe_dump({"judges": {"jitter": {"threshold": 0.0}}}))
    failed = [v["judge"] for v in verdicts([clip], 1, "--thresholds", str(strict)) if not v["pass"]]
    assert failed == ["jitter"], f"only jitter's threshold changed: {failed}"
    assert api.judge(clip, root, thresholds=api.calibrate(root)) == calibrated, "the API and the command disagree"

    def calibration(rigs: Path) -> tuple[dict, str]:
        capsys.readouterr()
        out = rigs.with_suffix(".yaml")
        assert main(["judge", "--calibrate", *corpus, "--rigs-dir", str(rigs), "--out", str(out)]) == 0, (
            capsys.readouterr())
        return yaml.safe_load(out.read_text()), capsys.readouterr().err

    footless = _footless(tmp_path / "none", "Biped", "Quad")
    written, said = calibration(footless)
    rest = [name for name in JUDGES.names() if name != "foot_skate"]
    assert list(written["judges"]) == rest, written
    assert written["not_calibrated"] == {"foot_skate": "the rig names no feet"}, written
    assert "foot_skate: not calibrated: the rig names no feet" in said.splitlines(), said
    printed = verdicts([clip], 0, "--thresholds", str(footless.with_suffix(".yaml")), "--rigs-dir", str(footless))
    assert [v["judge"] for v in printed] == rest, printed

    written, _ = calibration(_footless(tmp_path / "half", "Biped"))
    quads = sum(r.skeleton == "Quad" for r in CorpusIndex.load(synthetic.ROOT / "index.jsonl").records)
    assert written["judges"]["foot_skate"]["clips"] == quads, written
    assert "not_calibrated" not in written, written

    unknown = tmp_path / "unknown.yaml"
    unknown.write_text(yaml.safe_dump({"judges": {"no_such_judge": {"threshold": 1.0}}}))
    for argv, said in (([str(clip), "--thresholds", str(unknown)], "no_such_judge"),
                       (["--calibrate", str(clip)], "--calibrate"), ([], "no clip")):
        capsys.readouterr()
        assert main(["judge", *argv, *corpus]) == 2, f"{said}: not refused"
        refused = capsys.readouterr()
        assert said in refused.err and not refused.out, f"{said}: {refused}"


def test_judge_reads_what_sample_and_export_write(tmp_path, request, capsys):
    """A generated clip gets the same verdicts from its `.anim.npz` and from its two BVH exports, whichever space they
    stand in, and values within 1e-6. A clip that is not finite fails every judge; a file that cannot be judged ends in
    exit code 2 and a line that says why."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the judges are tried on the synthetic corpus")
    from poseydon import api  # noqa: PLC0415 - only the judge tests call the API in this process
    from poseydon.core.animation import Animation  # noqa: PLC0415 - only the judge tests edit a prepared clip

    corpus = ["--corpus", str(synthetic.ROOT)]
    for rig in synthetic.RIGS:
        assert main(["sample", *RUN, "--model", "anytop", *MAX_PATH, "--skeleton", rig.name, "--sampler.steps", "4",
                     "--n_frames", str(FRAMES), "--n_samples", "1", "--out", str(tmp_path / "samples")]) == 0
        clip = tmp_path / "samples" / f"{rig.name}__sample_000.anim.npz"
        want = api.judge([clip], synthetic.ROOT)
        for space in ("source", "prepared"):
            out = tmp_path / f"{space}.bvh"
            assert main(["export", str(clip), *corpus, "--rig", rig.name, "--out", str(out), "--representation", space]) == 0
            got = api.judge([out], synthetic.ROOT, rig=rig.name)
            what = f"{rig.name}, its {space} export"
            for key in ("judge", "threshold", "pass"):
                assert [v[key] for v in got] == [v[key] for v in want], f"{what}: {key} differs from the .anim.npz"
            np.testing.assert_allclose([v["value"] for v in got], [v["value"] for v in want], rtol=1e-6, atol=1e-6,
                                       err_msg=what)

    nameless, text, other = tmp_path / "clip.anim.npz", tmp_path / "Biped__text.npz", tmp_path / "Biped__clip.fbx"
    shutil.copy(clip, nameless)
    text.write_text("no motion here")
    other.write_text("no motion here")
    for file, said in ((nameless, "--rig"), (text, str(text)), (other, str(other))):
        capsys.readouterr()
        assert main(["judge", str(file), *corpus]) == 2, f"{file.name} was judged"
        printed = capsys.readouterr()
        assert said in printed.err and not printed.out, f"{file.name}: {printed}"

    lost = Animation.load(synthetic.ROOT / "clips" / "Biped" / "idle.npz")
    lost.translations[3, 0] = np.nan
    lost.save(tmp_path / "Biped__lost.anim.npz")
    verdicts = api.judge(tmp_path / "Biped__lost.anim.npz", synthetic.ROOT)
    assert len(verdicts) == len(BREAKS) and all(v["value"] is None and v["pass"] is False for v in verdicts), verdicts

    lost.translations[3, 0] = 1e200
    lost.save(tmp_path / "Biped__far.anim.npz")
    far = {v["judge"]: v for v in api.judge(tmp_path / "Biped__far.anim.npz", synthetic.ROOT)}
    assert all(far[k]["value"] is None and far[k]["pass"] is False for k in ("frozen_motion", "root_teleport")), far


def test_rig_matches_the_dataset(request):
    """A `Rig` made from the raw files and one loaded from the prepared corpus give the features `MotionDataset` gives.

    A clip that a loaded `Rig` prepared also goes back onto the source rig.
    """
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the Rig is compared with the dataset on the synthetic corpus")
    import synthetic_glb  # noqa: PLC0415 - the GLB corpus is built by this test, so it is imported where it is used
    from poseydon import Rig  # noqa: PLC0415 - imported here, so a missing `Rig` fails these tests alone
    from poseydon.build.sources import SOURCES  # noqa: PLC0415 - only this test reads a raw GLB clip
    from poseydon.core.skeleton import SkeletonManifest  # noqa: PLC0415 - only this test loads a manifest itself

    dataset = build_dataset(load(SampleConfig, "sample", RUN))
    for rig in synthetic.RIGS:
        source = synthetic.RAW / "source" / rig.name
        manifest = synthetic.ROOT / "rigs" / rig.name / "manifest.yaml"
        made = Rig.from_files(source / "rest.bvh", sorted(source.glob("*.bvh")), manifest)
        loaded = Rig.load(synthetic.ROOT, rig.name)
        for clip in synthetic.CLIPS[1:]:
            want = _whole_clip(dataset, find_clip(dataset, rig.name, clip.action)).features
            raw = BVH.read(source / f"{clip.action}.bvh").to_animation()
            for how, one in (("made from files", made), ("loaded from the corpus", loaded)):
                got = one.features(one.prepare(raw))
                what = f"{rig.name}/{clip.action}, the Rig {how}"
                assert got.shape == want.shape, f"{what}: {got.shape}, the dataset gives {want.shape}"
                np.testing.assert_allclose(got, want, rtol=0, atol=1e-6, err_msg=what)

    if not _GLB_BUILT:
        synthetic_glb.build()
        _GLB_BUILT["done"] = True
    dataset = build_dataset(load(SampleConfig, "sample", RUN_GLB))
    data = load_data("synthetic_glb")
    compared: dict[str, int] = {}
    for record in dataset.records:
        manifest = SkeletonManifest.load(synthetic_glb.ROOT / "rigs" / record.skeleton / "manifest.yaml")
        raw = SOURCES.build(data.source).clip(data, manifest, record.action).anim
        rig = Rig.load(synthetic_glb.ROOT, record.skeleton, contact=dataset.contact)
        window = rig.record.clip_params[record.action]["frames"]["window"]
        if tuple(int(v) for v in window) != (0, raw.n_frames, 1):
            continue   # a `clips:` op cut it, and `Rig` does not run those
        want = _whole_clip(dataset, record).features
        prepared = rig.prepare(raw)
        got = rig.features(prepared)
        what = f"{record.skeleton}/{record.action} on synthetic_glb, the Rig loaded from the corpus"
        assert got.shape == want.shape, f"{what}: {got.shape}, the dataset gives {want.shape}"
        np.testing.assert_allclose(got, want, rtol=0, atol=1e-5, err_msg=what)
        names = rig.restore(prepared.anim).names
        assert names == raw.names, f"{what}, the way back without `like`: joints {names}, the source has {raw.names}"
        back = rig.restore(prepared.anim, like=prepared)
        assert back.names == raw.names, f"{what}, the way back: joints {back.names}, the source has {raw.names}"
        np.testing.assert_array_equal(back.parents, raw.parents, err_msg=f"{what}, the way back: parents")
        assert back.n_frames == raw.n_frames, f"{what}, the way back: {back.n_frames} frames of {raw.n_frames}"
        # A joint `prune_unskinned` removed comes back from the clip's record; `test_roundtrip.py` judges it (`_pruned_off`).
        kept = [j for j, name in enumerate(raw.names) if name not in synthetic_glb.REMOVED]
        place = raw.global_positions()
        extent = np.ptp(place[0], axis=0).max()
        np.testing.assert_allclose(back.global_positions()[:, kept], place[:, kept], rtol=0, atol=TOL * extent,
                                   err_msg=f"{what}, the way back: joint positions")
        compared[record.skeleton] = compared.get(record.skeleton, 0) + 1
    expected = {rig.name for rig in synthetic_glb.RIGS if rig.expect == "kept"}
    assert set(compared) == expected, f"clips of {sorted(compared)} were compared, expected {sorted(expected)}"

    source = synthetic.RAW / "source" / synthetic.RIGS[0].name
    manifest = synthetic.ROOT / "rigs" / synthetic.RIGS[0].name / "manifest.yaml"
    with pytest.raises(ValueError, match="statistics"):
        Rig.from_files(source / "rest.bvh", [], manifest)


def test_corpus_dataset_matches_build_dataset(request):
    """`MotionDataset.from_corpus` gives the items `build_dataset` gives for the same seed."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("`from_corpus` is compared with the config path on the synthetic corpus")
    plain = MotionDataset.from_corpus(synthetic.ROOT)
    # 40 is the default window.
    built = build_dataset(load(TrainConfig, "train", ["--data", synthetic.NAME, "--conditioners",
                                                     "[topology, tpose, norm_stats]", "--augmentations", "[]",
                                                     "--data.loader.window.length", "40"]), split="train")
    assert len(plain) == len(built) > 0
    for i in range(len(built)):
        got, want = plain[i], built[i]
        np.testing.assert_array_equal(got.features, want.features, err_msg=f"item {i}: features")
        for name in ("spec", "start", "source_length", "rig"):
            assert getattr(got, name) == getattr(want, name), f"item {i}: {name}"
        assert got.cond.keys() == want.cond.keys(), f"item {i}: cond keys"
        for key, value in want.cond.items():
            pairs = value if isinstance(value, dict) else {key: value}
            mine = got.cond[key] if isinstance(value, dict) else {key: got.cond[key]}
            assert mine.keys() == pairs.keys(), f"item {i}: cond[{key}] keys"
            for part, tensor in pairs.items():
                assert torch.equal(mine[part], tensor), f"item {i}: cond[{key}][{part}]"

    first, second = (rig.name for rig in synthetic.RIGS)
    one = MotionDataset.from_corpus(synthetic.ROOT, index=CorpusIndex.load(synthetic.ROOT / "index.jsonl").without(skeletons=[second]))
    assert {one[i].rig for i in range(len(one))} == {first}


def test_a_rig_without_a_training_clip_is_refused(request, tmp_path):
    """A rig whose clips all have one frame gets no statistics: stage 2 refuses it, and `Rig.load` says why.

    A velocity needs two frames, so `rest` alone gives no feature frame. A corpus built before stage 2 refused such a
    rig still holds its statistics, and `Rig.load` refuses those too.
    """
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the rig without a training clip is built on the synthetic corpus")
    import dataclasses  # noqa: PLC0415 - only this test replaces a saved statistic with NaN
    from poseydon import Rig  # noqa: PLC0415 - imported here, so a missing `Rig` fails these tests alone
    from poseydon.build.pipeline import BuildConfig, build_all  # noqa: PLC0415 - only this test runs stage 2 on a copy
    from poseydon.config import CorpusConfig  # noqa: PLC0415 - only this test builds a config for a copy of the corpus
    from poseydon.data.normalize import Normalizer  # noqa: PLC0415 - only this test edits a saved statistic

    empty, usual = synthetic.RIGS[0].name, synthetic.RIGS[1].name
    corpus = tmp_path / "corpus"
    shutil.copytree(synthetic.ROOT, corpus)
    for path in (corpus / "clips" / empty).iterdir():
        if path.stem != "rest":
            path.unlink()
    config = load(CorpusConfig, "build", ["--data", synthetic.NAME, f"--data.paths.root={corpus}",
                  f"--data.paths.rigs={corpus / 'rigs'}", f"--data.paths.index={corpus / 'index.jsonl'}"])
    result = build_all(BuildConfig.from_config(config))

    assert len(result.failures) == 1, f"stage 2 failures: {result.failures}"
    assert empty in result.failures[0] and "no training clip" in result.failures[0], result.failures[0]
    assert not (corpus / "rigs" / empty / "stats.npz").exists(), "a statistics file an earlier build left is still there"

    rig = Rig.load(corpus, usual)
    features = rig.features(rig.prepare(BVH.read(synthetic.RAW / "source" / usual / "walk.bvh").to_animation()))
    assert len(features) > 0, f"{usual}: no feature frame"
    assert np.isfinite(features).all(), f"{usual}: features are not finite"
    with pytest.raises(FileNotFoundError, match=f"{empty}: no statistics"):
        Rig.load(corpus, empty)

    stored = Normalizer.load(synthetic.ROOT / "rigs" / empty / "stats.npz")
    stale = dataclasses.replace(stored, mean=np.full_like(stored.mean, np.nan), std=np.full_like(stored.std, np.nan))
    stale.save(corpus / "rigs" / empty / "stats.npz")
    with pytest.raises(ValueError, match=f"{empty}.*no training clip"):
        Rig.load(corpus, empty)


# Run after the block that holds `MotionPipeline`, to check its results and save them outside the empty folder.
CHECK_PIPELINE = """
import numpy
from poseydon.core.animation import Animation
assert isinstance(motion, Animation) and isinstance(clip, Animation)
motion.save({motion!r})
clip.save({clip!r})
numpy.savez({template!r}, names=rig.template.names, parents=rig.template.parents)
"""
# The same after the block that in-betweens, blends and retargets.
CHECK_OPERATIONS = """
import numpy
from poseydon.core.animation import Animation
assert all(isinstance(motion, Animation) for motion in (between, blended, retargeted, clip))
between.save({between!r})
blended.save({blended!r})
retargeted.save({retargeted!r})
clip.save({clip!r})
numpy.savez({template!r}, names=rig.template.names, parents=rig.template.parents,
            second_names=second.template.names, second_parents=second.template.parents)
"""


def _trained(model: list[str], tmp_path_factory, request) -> Path:
    """The last checkpoint of a short run of ``model`` on the synthetic corpus, in `<run>/checkpoints/`."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        synthetic.build()
    folder = tmp_path_factory.mktemp(f"{model[-1]}_run")
    with pytest.MonkeyPatch.context() as env:
        env.setenv("WANDB_MODE", "disabled")
        env.delenv("WANDB_API_KEY", raising=False)
        assert main(["train", *_train(model), "--out", str(folder), "--quiet"]) == 0
    return next(folder.glob("*/checkpoints/last.ckpt"))


@pytest.fixture(scope="module")
def anytop_run(tmp_path_factory, request):
    return _trained(ANYTOP, tmp_path_factory, request)


@pytest.fixture(scope="module")
def modiffae_run(tmp_path_factory, request):
    return _trained(MODIFFAE, tmp_path_factory, request)


def _raw(rig: str) -> tuple[Path, list[Path], Path]:
    """One rig's rest pose, clips and manifest: what `Rig.from_files` takes."""
    source = synthetic.RAW / "source" / rig
    return source / "rest.bvh", sorted(source.glob("*.bvh")), synthetic.ROOT / "rigs" / rig / "manifest.yaml"


def test_pipeline_matches_sample(anytop_run, tmp_path, request, capsys):
    """`MotionPipeline.generate` gives the clip `poseydon sample` writes for one checkpoint, rig and seed."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the pipeline is compared with `sample` on the synthetic corpus")
    from poseydon import MotionPipeline, Rig  # noqa: PLC0415 - so a missing `MotionPipeline` fails its tests alone
    from poseydon.core.animation import Animation  # noqa: PLC0415 - only the pipeline's tests read a saved clip

    recorded = read_recipe(anytop_run.parents[1])["data"]["prepare"]
    assert recorded == [entry_of(e) for e in DATA.prepare], "the recipe does not record the prepare chain"
    dataset = build_dataset(load(SampleConfig, "sample", RUN))
    for rig in (r.name for r in synthetic.RIGS):
        assert main(["sample", *RUN, *ANYTOP, *MAX_PATH, "--checkpoint", str(anytop_run), "--skeleton", rig,
                     "--sampler.steps", "4", "--n_frames", str(FRAMES), "--n_samples", "1", "--seed", "3",
                     "--out", str(tmp_path)]) == 0
        want = Animation.load(tmp_path / f"{rig}__sample_000.anim.npz")
        place = want.global_positions()
        extent = np.ptp(place[0], axis=0).max()
        pipe = MotionPipeline.from_checkpoint(anytop_run)
        pipe.sampler = DDIM(steps=4)
        for how, one in (("loaded from the corpus", Rig.load(synthetic.ROOT, rig)), ("made by the pipeline", pipe.rig(*_raw(rig)))):
            what = f"{rig}, the rig {how}"
            np.testing.assert_allclose(one.rest_frame(), dataset._rest_frame_of(rig), rtol=0, atol=1e-6, err_msg=what)
            state = torch.random.get_rng_state()
            got = pipe.generate(one, frames=FRAMES, seed=3)
            assert torch.equal(torch.random.get_rng_state(), state), f"{what}: `generate` changed torch's random state"
            assert got.names == want.names, f"{what}: joint names differ"
            np.testing.assert_array_equal(got.parents, want.parents, f"{what}: hierarchy differs")
            assert got.fps == want.fps, f"{what}: {got.fps} fps, `sample` wrote {want.fps}"
            miss = np.abs(got.global_positions() - place).max() / extent
            other = np.abs(pipe.generate(one, frames=FRAMES, seed=4).global_positions() - place).max() / extent
            with capsys.disabled():
                print(f"\n{what}: {miss:.2e} of extent off `sample` at its seed, {other:.2e} at another seed")
            assert miss <= SAME, f"{what}: {miss:.2e} of extent off `sample`"
            assert other > 100 * SAME, f"{what}: another seed gives the same clip, {other:.2e} of extent off"


def _refused(key: str, name: str, make) -> None:
    """``make`` raises a `ManifestError` that names the character and the key."""
    from poseydon.core.skeleton import ManifestError  # noqa: PLC0415 - only the manifest's tests read this error

    with pytest.raises(ManifestError) as error:
        make()
    assert name in str(error.value) and key in str(error.value), f"`{key}` of {name}: {error.value}"


def test_a_manifest_from_python(anytop_run, tmp_path, request):
    """A mapping and a `SkeletonManifest` give the rig and the clip the manifest file gives, bit for bit."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the manifest made in Python is compared with the file on the synthetic corpus")
    from poseydon import MotionPipeline, Rig  # noqa: PLC0415 - so a missing `MotionPipeline` fails its tests alone
    from poseydon.build.authority import ArtifactUnavailableError  # noqa: PLC0415 - only this test asks for an asset
    from poseydon.build.prepare import PutOnGround  # noqa: PLC0415 - only this test fits one stage by itself
    from poseydon.core.authority import (  # noqa: PLC0415 - only this test makes a wrong manifest
        AuthorityPolicy,
        SourceArtifacts,
    )
    from poseydon.core.skeleton import (  # noqa: PLC0415 - only this test makes a manifest by hand
        ContactParams,
        FacingPair,
        ManifestError,
        SkeletonManifest,
        resolve,
    )

    pipe = MotionPipeline.from_checkpoint(anytop_run)
    pipe.sampler = DDIM(steps=4)
    for made in synthetic.RIGS:
        name, mapping = made.name, made.manifest
        before = copy.deepcopy(mapping)
        rest, clips, file = _raw(name)
        obj = SkeletonManifest(
            name=mapping["skeleton"], facing=tuple(FacingPair(**pair) for pair in mapping["facing"].values()),
            rest_pose=mapping["rest_pose"], up_axis=mapping.get("up_axis", "+Y"),
            foot_joints=mapping["foot_joints"], promote_root=mapping.get("promote_root"), ground=mapping["ground"],
            tags=mapping["tags"])

        want = Rig.from_files(rest, clips, file)
        want_clip = pipe.generate(pipe.rig(rest, clips, file), frames=FRAMES, seed=3)
        for how, form in (("a mapping", mapping), ("a `SkeletonManifest`", obj)):
            what = f"{name} from {how}"
            got = Rig.from_files(rest, clips, form)
            assert dataclasses.replace(got.manifest, source=None) == dataclasses.replace(want.manifest, source=None), what
            for path in (p for p in clips if p.stem != "rest"):
                clip = BVH.read(path).to_animation()
                a, b = got.prepare(clip), want.prepare(clip)
                assert a.anim.names == b.anim.names, what
                for field in ("rotations", "translations", "offsets", "parents"):
                    np.testing.assert_array_equal(getattr(a.anim, field), getattr(b.anim, field), f"{what}: {field}")
                np.testing.assert_array_equal(got.features(a), want.features(b), f"{what}: features of {path.stem}")
            np.testing.assert_array_equal(got.normalizer.mean, want.normalizer.mean, f"{what}: mean")
            np.testing.assert_array_equal(got.normalizer.std, want.normalizer.std, f"{what}: std")
            assert got.record.params.keys() == want.record.params.keys(), what
            for stage, params in want.record.params.items():
                assert got.record.params[stage].keys() == params.keys(), f"{what}: {stage}"
                for key, value in params.items():
                    # `assert_equal`, because the CHANNELS layout is a tuple of tuples of unequal lengths.
                    np.testing.assert_equal(got.record.params[stage][key], value, f"{what}: {stage}.{key}")
            clip = pipe.generate(pipe.rig(rest, clips, form), frames=FRAMES, seed=3)
            np.testing.assert_array_equal(clip.rotations, want_clip.rotations, f"{what}: generated rotations")
            np.testing.assert_array_equal(clip.translations, want_clip.translations, f"{what}: generated translations")
        assert mapping == before, f"{name}: the mapping was changed"

        for key, in_mapping, field, in_object, says in (
            ("facing", {"hips": {"right": 3, "left": "Spine"}}, "facing", (FacingPair(3, "Spine"),), name),
            ("foot_joints", [0], "foot_joints", (0,), name),
            ("promote_root", 0, "promote_root", 0, name),
            ("fps", "abc", "fps", "abc", name),
            ("foot_joints", "LFoot", "foot_joints", "LFoot", name),
            ("skeleton", "a__b", "name", "a__b", "a__b"),
            ("ground", "moon", "ground", "moon", name),
            ("up_axis", "W", "up_axis", "W", name),
        ):
            _refused(key, says, partial(SkeletonManifest.load, {**mapping, key: in_mapping}))
            _refused(key, says, partial(dataclasses.replace, obj, **{field: in_object}))
        for key, value in (("skeleton", None), ("skeleton", ""), ("contact", 0.3), ("foot_joints", 0), ("tags", "biped"),
                           ("fps", True), ("fps", float("nan")), ("authority", {})):
            extra = {"artifacts": {}} if key == "authority" else {}
            with pytest.raises(ManifestError):
                SkeletonManifest.load({**mapping, key: value, **extra})
        _refused("skeleton", "a manifest given as a mapping",
                 partial(SkeletonManifest.load, {**mapping, "skeleton": ""}))

        assert SkeletonManifest.load({**mapping, "up_axis": "z"}).up_axis == "+Z"
        assert dataclasses.replace(obj, up_axis="z").up_axis == "+Z"
        assert SkeletonManifest.load({**mapping, "facing": None}).facing == ()
        assert dataclasses.replace(obj, facing=None).facing == ()
        for key, value in (("contact", {"max_height": 0.05, "max_speed": 0.01}), ("facing", (("RArm", "LArm"),)),
                           ("artifacts", {"bvh": "rest.bvh"}), ("authority", AuthorityPolicy(motion="fbx"))):
            _refused(key, name, partial(dataclasses.replace, obj, **{key: value}))
        _refused("ground", name, partial(SkeletonManifest.load, {**mapping, "grond": "mesh"}))
        _refused("base", name, partial(SkeletonManifest.load, {**mapping, "base": "other.yaml"}))

        given = {"max_height": 0.05, "max_speed": 0.01}
        own = ContactParams(0.2, 0.3)
        for form, keeps in (
            (mapping, ContactParams(**given)), (obj, ContactParams(**given)),
            ({**mapping, "contact": dataclasses.asdict(own)}, own), (dataclasses.replace(obj, contact=own), own),
        ):
            assert Rig.from_files(rest, clips, form, contact=given).manifest.contact == keeps, name

        with pytest.warns(UserWarning, match="made in Python"):
            meshed = Rig.from_files(rest, clips, {**mapping, "ground": "mesh"})
        assert meshed.record.corpus is None
        with pytest.raises(ArtifactUnavailableError, match="made in Python"):
            _ = meshed.record.asset
        rest_anim = BVH.read(rest).to_animation()
        with pytest.warns(UserWarning, match=f"cache/rigs/{name}/"):
            PutOnGround(mode="mesh", mesh_root=tmp_path).fit(rest_anim, resolve(meshed.manifest, rest_anim.names))

    # `to_mapping`, written as YAML, is read back as the same manifest.
    tracked = [SkeletonManifest.load(path) for path in Path("data/truebones/rigs").glob("*/manifest.yaml")]
    assert len(tracked) == 73
    pair = (FacingPair(right="RArm", left="LArm"),)
    by_hand = (
        SkeletonManifest(name="Plant", facing=()),
        SkeletonManifest(
            name="Full", facing=pair, contact=ContactParams(0.2, 0.3), rest_pose="rest.bvh", up_axis="-Z",
            extra_yaw_deg=90, foot_joints=("LFoot",), fps=24, promote_root="Hips", ground="mesh", tags=("biped",),
            authority=AuthorityPolicy(motion="fbx", surface="fbx"),
            artifacts=SourceArtifacts(bvh="a.bvh", fbx="a.fbx", textures="textures")),
        SkeletonManifest(name="Own", facing=pair, rest_pose="rest.bvh",
                         artifacts=SourceArtifacts(bvh="rest.bvh", fbx="x.fbx")),
        SkeletonManifest(name="Retain", facing=pair, rest_pose="rest.bvh",
                         authority=AuthorityPolicy(auxiliary_joints="retain"),
                         artifacts=SourceArtifacts(bvh="rest.bvh")),
        SkeletonManifest(
            name=np.str_("12"), facing=(FacingPair(right="yes", left=np.str_("12")),), foot_joints=(np.str_("yes"), "12"),
            promote_root=np.str_("yes"), ground=np.str_("joints")),
    )
    for manifest in (*tracked, *by_hand):
        back = SkeletonManifest.load(yaml.safe_load(yaml.safe_dump(manifest.to_mapping())))
        assert back == dataclasses.replace(manifest, source=None), manifest.name
    _refused("extra_yaw_deg", "Plant", SkeletonManifest(name="Plant", facing=(), extra_yaw_deg=90).to_mapping)

    name, mapping = synthetic.RIGS[0].name, synthetic.RIGS[0].manifest
    state = torch.load(anytop_run, map_location="cpu", weights_only=True)
    state["hyper_parameters"]["recipe"]["conditioners"].append("joint_names")
    torch.save(state, tmp_path / "named.ckpt")
    rest, clips, _ = _raw(name)
    named = MotionPipeline.from_checkpoint(tmp_path / "named.ckpt")
    rig = named.rig(rest, clips, mapping)
    with pytest.raises(FileNotFoundError, match="joint_names=") as missing:
        named.generate(rig, frames=FRAMES)
    assert rig.template.names[0] in str(missing.value), str(missing.value)

    wrong = tmp_path / "manifest.yaml"
    wrong.write_text(yaml.safe_dump({**mapping, "ground": "moon"}))
    _refused("ground", str(wrong.resolve()), partial(SkeletonManifest.load, wrong))


def test_judge_takes_a_checkpoint(anytop_run, modiffae_run, tmp_path, request, capsys):
    """`poseydon judge --checkpoint` generates clips from the newest checkpoint of a folder, judges them and counts the
    verdicts per judge. A model that diverged fails every judge; what cannot be sampled ends in exit code 2."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("a checkpoint is judged on the synthetic corpus")
    from poseydon import api  # noqa: PLC0415 - only the judge tests call the API in this process
    from poseydon.core.animation import Animation  # noqa: PLC0415 - only these tests read a saved clip
    from poseydon.judge import JUDGES  # noqa: PLC0415 - imported here, so a missing module fails these tests alone

    root, rigs = str(synthetic.ROOT), [r.name for r in synthetic.RIGS]
    old, new = (tmp_path / "runs" / run / "checkpoints" / "last.ckpt" for run in ("old", "new"))
    for checkpoint, seconds in ((old, 1_000), (new, 2_000)):
        checkpoint.parent.mkdir(parents=True)
        shutil.copy(anytop_run, checkpoint)
        os.utime(checkpoint, (seconds, seconds))
    strict = tmp_path / "strict.yaml"
    strict.write_text(json.dumps({"judges": {"jitter": {"threshold": 0.0}}}))
    out, clip = tmp_path / "judged", synthetic.ROOT / "clips" / rigs[0] / "idle.npz"

    def judge(code: int | tuple[int, ...], *argv) -> tuple[str, str]:
        capsys.readouterr()
        got = main(["judge", *map(str, argv), "--corpus", root])
        printed = capsys.readouterr()
        assert got in (code if isinstance(code, tuple) else (code,)), f"{argv}: exit code {got}: {printed}"
        return printed.out, printed.err

    def counted(text: str) -> dict[str, tuple[int, int, int]]:
        found = re.findall(r"^(\w+): (\d+) clips, (\d+) passed, (\d+) failed$", text, flags=re.MULTILINE)
        assert [name for name, *_ in found] == JUDGES.names(), f"one count line per judge: {text}"
        return {name: tuple(map(int, numbers)) for name, *numbers in found}

    whole = ["--checkpoint", tmp_path / "runs", "--n-samples", 2, "--thresholds", strict, "--out", out]
    stdout, stderr = judge(1, *whole)
    assert not stdout and f"checkpoint: {new}\n" in stderr, (stdout, stderr)
    verdicts = [json.loads(line) for line in (out / "verdicts.jsonl").read_text().splitlines()]
    assert len(verdicts) == 2 * len(rigs) * len(JUDGES.names())
    assert len({(v["clip"], v["judge"]) for v in verdicts}) == len(verdicts), "each clip and judge once"
    clips = list(dict.fromkeys(v["clip"] for v in verdicts))
    assert sorted(clips) == sorted(str(out / f"{rig}__sample_{i:03d}.anim.npz") for rig in rigs for i in (0, 1)), clips
    for v in verdicts:
        want = 0.0 if v["judge"] == "jitter" else JUDGES.build(v["judge"]).threshold
        assert v["threshold"] == want, v
    for rig in rigs:
        one, two = (Animation.load(out / f"{rig}__sample_{i:03d}.anim.npz").global_positions() for i in (0, 1))
        assert not np.array_equal(one, two), f"{rig}: two seeds give one clip"

    counts = counted(stderr)
    assert counts == counted((out / "counts.txt").read_text())
    assert f"checkpoint: {new}\n" in (out / "counts.txt").read_text()
    for name, (total, passed, failed) in counts.items():
        mine = [v["pass"] for v in verdicts if v["judge"] == name]
        assert (total, passed, failed) == (len(mine), mine.count(True), mine.count(False)), name
        assert passed + failed == total, name
    assert counts["jitter"][1] == 0, counts
    assert api.judge(clips, root, thresholds=strict) == verdicts, "`judge` on the written clips disagrees"

    os.utime(old, (3_000, 3_000))
    stdout, stderr = judge((0, 1), "--checkpoint", tmp_path / "runs", "--rig", rigs[0], "--n-samples", 1)
    assert f"checkpoint: {old}\n" in stderr, stderr
    assert [json.loads(line)["clip"] for line in stdout.splitlines()] == [f"{rigs[0]}__sample_000"] * len(JUDGES.names())

    empty = tmp_path / "empty"
    empty.mkdir()
    stdout, stderr = judge(0, "--checkpoint", empty)
    assert not stdout and f"no checkpoint under {empty}" in stderr, (stdout, stderr)

    stdout, stderr = judge(2, "--checkpoint", modiffae_run)
    assert not stdout and "cannot generate" in stderr and "latent" in stderr, (stdout, stderr)

    for argv, said in (
        (["--checkpoint", old, clip], "--checkpoint"),
        (["--checkpoint", old, "--calibrate"], "--checkpoint"),
        (["--checkpoint", old, "--representation", "source"], "--representation"),
        (["--n-samples", 1, clip], "--n-samples"),
        (["--n-samples", 0, clip], "--n-samples"),
        (["--rig", rigs[0], "--rig", rigs[1], clip], "--rig"),
        (["--checkpoint", tmp_path / "nowhere"], str(tmp_path / "nowhere")),
        (whole, str(out)),
    ):
        stdout, stderr = judge(2, *argv)
        assert not stdout and said in stderr and len(stderr.splitlines()) == 1, f"{argv}: {stdout}{stderr}"

    state = torch.load(anytop_run, map_location="cpu", weights_only=True)
    state["state_dict"] = {key: torch.full_like(value, float("nan")) if value.is_floating_point() else value
                           for key, value in state["state_dict"].items()}
    torch.save(state, tmp_path / "diverged.ckpt")
    stdout, stderr = judge(1, "--checkpoint", tmp_path / "diverged.ckpt", "--rig", rigs[0], "--n-samples", 1)
    printed = [json.loads(line) for line in stdout.splitlines()]
    assert [v["judge"] for v in printed] == JUDGES.names(), printed
    assert all(v["value"] is None and v["pass"] is False for v in printed), printed
    assert set(counted(stderr).values()) == {(1, 0, 1)}, stderr

    text = tmp_path / "text.ckpt"
    text.write_text("not a checkpoint\n")
    stdout, stderr = judge(2, "--checkpoint", text)
    lines = stderr.splitlines()
    assert not stdout and len(lines) == 2 and lines[0] == f"checkpoint: {text}" and str(text) in lines[1], stderr

    footless = _footless(tmp_path / "rigs", rigs[0])
    for checkpoint, code, judged in ((old, (0, 1), None), (tmp_path / "diverged.ckpt", 1, False)):
        stdout, stderr = judge(code, "--checkpoint", checkpoint, "--n-samples", 1, "--rigs-dir", footless)
        printed = [json.loads(line) for line in stdout.splitlines()]
        assert [v["clip"] for v in printed if v["judge"] == "foot_skate"] == [f"{rigs[1]}__sample_000"], printed
        per_rig = [sum(v["clip"] == f"{rig}__sample_000" for v in printed) for rig in rigs]
        assert per_rig == [len(JUDGES.names()) - 1, len(JUDGES.names())], printed
        line = next(line for line in stderr.splitlines() if line.startswith("foot_skate: "))
        assert line.endswith(", 1 not judged: the rig names no feet"), stderr
        if judged is False:
            assert all(v["value"] is None and v["pass"] is False for v in printed), printed

    stdout, stderr = judge(0, clip)
    assert [json.loads(line)["judge"] for line in stdout.splitlines()] == JUDGES.names(), stdout
    assert set(counted(stderr).values()) == {(1, 1, 0)}, stderr


def test_pipeline_operations_match_commands(anytop_run, modiffae_run, tmp_path, request, capsys):
    """`MotionPipeline.inbetween`, `blend` and `retarget` give the clips `poseydon sample` and `poseydon retarget` write,
    and an in-betweened clip holds the frames it was given."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the pipeline is compared with the commands on the synthetic corpus")
    from poseydon import MotionPipeline, Rig  # noqa: PLC0415 - so a missing `MotionPipeline` fails its tests alone
    from poseydon.core.animation import Animation  # noqa: PLC0415 - only the pipeline's tests read a saved clip

    one, two = (r.name for r in synthetic.RIGS)
    frames = {clip.action: clip.frames for clip in synthetic.CLIPS}
    rigs = {name: Rig.load(synthetic.ROOT, name) for name in (one, two)}

    def clip(name: str, action: str):
        return rigs[name].prepare(BVH.read(synthetic.RAW / "source" / name / f"{action}.bvh").to_animation())

    walk, hop = clip(one, "walk"), clip(two, "hop")
    anytop, modiffae = MotionPipeline.from_checkpoint(anytop_run), MotionPipeline.from_checkpoint(modiffae_run)

    def sample(model: list[str], checkpoint: Path, operation: str, out: Path, *extra: str) -> None:
        assert main(["sample", *RUN, *model, *MAX_PATH, "--checkpoint", str(checkpoint), "--operation", operation,
                     "--sampler.steps", "4", "--n_samples", "1", "--seed", "3", "--out", str(out), *extra]) == 0

    held = f"{{type: inbetween, clip: {one}/walk, head: {KEEP}, tail: {KEEP}}}"
    sample(ANYTOP, anytop_run, held, tmp_path / "inbetween", "--n_frames", str(frames["walk"] - 1))
    sample(MODIFFAE, modiffae_run, held, tmp_path / "latent", "--n_frames", str(frames["walk"] - 1))
    mix = f"{{type: blend, reference: {one}/walk, target: {two}/hop, schedule: linear}}"
    sample(MODIFFAE, modiffae_run, mix, tmp_path / "blend", "--skeleton", two, "--n_frames", str(frames["hop"] - 1))
    assert main(["retarget", *RUN, *MODIFFAE, *MAX_PATH, "--checkpoint", str(modiffae_run), "--content", f"{one}/walk",
                 "--target", two, "--device", "cpu", "--seed", "3", "--out", str(tmp_path / "retarget")]) == 0

    anytop.sampler, modiffae.sampler = DDIM(steps=4), DDIM(steps=4)

    def inbetween(seed: int, **kw):
        return anytop.inbetween(rigs[one], walk, head=KEEP, tail=KEEP, seed=seed, **kw)

    def latent(seed: int, **kw):
        return modiffae.inbetween(rigs[one], walk, head=KEEP, tail=KEEP, seed=seed, **kw)

    def blend(seed: int, **kw):
        return modiffae.blend(rigs[two], walk, hop, reference_rig=rigs[one], schedule="linear", seed=seed, **kw)

    def retarget(seed: int, **kw):
        modiffae.sampler = DDPM()
        try:
            return modiffae.retarget(rigs[two], walk, rigs[one], seed=seed, **kw)
        finally:
            modiffae.sampler = DDIM(steps=4)

    cases = (
        ("inbetween", inbetween, tmp_path / "inbetween" / f"{one}__sample_000.anim.npz", frames["walk"]),
        ("inbetween, modiffae", latent, tmp_path / "latent" / f"{one}__sample_000.anim.npz", frames["walk"]),
        ("blend", blend, tmp_path / "blend" / f"{two}__sample_000.anim.npz", frames["hop"]),
        ("retarget", retarget, tmp_path / "retarget" / f"{one}_walk__to__{two}.anim.npz", frames["walk"]),
    )
    for what, method, written, length in cases:
        want = Animation.load(written)
        place = want.global_positions()
        extent = np.ptp(place[0], axis=0).max()
        state = torch.random.get_rng_state()
        got = method(3, keep_last=False)
        assert torch.equal(torch.random.get_rng_state(), state), f"{what}: it changed torch's random state"
        assert got.names == want.names, f"{what}: joint names differ"
        np.testing.assert_array_equal(got.parents, want.parents, f"{what}: hierarchy differs")
        assert got.fps == want.fps, f"{what}: {got.fps} fps, the command wrote {want.fps}"
        assert got.n_frames == want.n_frames == length - 1, f"{what}: {got.n_frames} frames, {want.n_frames} written"
        miss = np.abs(got.global_positions() - place).max() / extent
        other = np.abs(method(4, keep_last=False).global_positions() - place).max() / extent
        with capsys.disabled():
            print(f"\n{what}: {miss:.2e} of extent off the command at its seed, {other:.2e} at another seed")
        assert miss <= SAME, f"{what}: {miss:.2e} of extent off the command"
        assert other > 100 * SAME, f"{what}: another seed gives the same clip, {other:.2e} of extent off"
        assert method(3).n_frames == length, f"{what}: not the input clip's frame count"

    def off(got) -> tuple[np.ndarray, np.ndarray]:
        """Per frame, how far ``got`` is from `walk`, as a fraction of extent: in place, and each side's root XZ taken off."""
        mine = got.global_positions()
        theirs = walk.anim.global_positions()[:, [walk.anim.names.index(n) for n in got.names]]
        extent = np.ptp(theirs[0], axis=0).max()
        rootless = [p - p[:, :1] * [1, 0, 1] for p in (mine, theirs)]
        return (np.abs(mine - theirs).max(axis=(1, 2)) / extent,
                np.abs(rootless[0] - rootless[1]).max(axis=(1, 2)) / extent)

    recorded = anytop.reconstruct
    for how, limit in (("fk", HELD_FK), (recorded, HELD)):
        anytop.reconstruct = how
        placed, posed = off(inbetween(3))
        head, tail, middle = placed[:KEEP].max(), posed[-KEEP:].max(), posed[KEEP:-KEEP].max()
        with capsys.disabled():
            print(f"\ninbetween, {how}: head {head:.2e}, tail {tail:.2e}, middle {middle:.2e} of extent off the clip")
        assert head <= limit, f"{how}: the head is {head:.2e} of extent off the clip"
        assert tail <= limit, f"{how}: the tail is {tail:.2e} of extent off the clip"
        if how == "fk":
            assert middle > HELD, f"the middle is {middle:.2e} of extent off the clip: it was copied, not generated"

    # The encoder of an in-between reads the held frames only: a clip that differs in its middle gives the same result.
    # A feature frame reads the next frame for its velocity, so the frames beside the held ones stay.
    middle_frames = slice(KEEP + 1, walk.anim.n_frames - KEEP - 1)
    rotations = walk.anim.rotations.copy()
    turned = rotations[middle_frames, 1:]
    turn = Rotation.from_euler("x", 40, degrees=True)
    rotations[middle_frames, 1:] = (Rotation.from_quat(turned.reshape(-1, 4)) * turn).as_quat().reshape(turned.shape)
    other = dataclasses.replace(walk, anim=dataclasses.replace(walk.anim, rotations=rotations))
    read, changed = (rigs[one].features(c, keep_last=True) for c in (walk, other))
    for part in (slice(None, KEEP), slice(-KEEP, None)):
        np.testing.assert_array_equal(changed[part], read[part], "the change reaches the held frames")
    assert not np.array_equal(changed[KEEP:-KEEP], read[KEEP:-KEEP]), "the change does not reach the middle"
    want, got = latent(3), modiffae.inbetween(rigs[one], other, head=KEEP, tail=KEEP, seed=3)
    for part in ("rotations", "translations"):
        np.testing.assert_array_equal(
            getattr(got, part), getattr(want, part), "the encoder read the frames to generate")

    # What the training metrics call. A direct call with a method that yields no rotations says so.
    dataset = build_dataset(load(SampleConfig, "sample", RUN))
    content = collate([_whole_clip(dataset, find_clip(dataset, one, "walk"))])
    with pytest.raises(NotImplementedError, match="`positions` does not produce rotations"):
        decode_positions(
            modiffae.model, modiffae.process, modiffae.sampler, dataset, content, two, reconstruct="positions",
        )


def test_commands_run_through_the_pipeline(anytop_run, tmp_path, request, capsys):
    """`MotionPipeline.from_config` samples as `poseydon sample` does: untrained without a checkpoint, several samples at
    once, without rotations, refusing a checkpoint of another recipe, and holding the chain a checkpoint recorded."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the commands are compared with the pipeline on the synthetic corpus")
    from poseydon import MotionPipeline, Rig  # noqa: PLC0415 - so a missing `MotionPipeline` fails its tests alone
    from poseydon.core.animation import Animation  # noqa: PLC0415 - only the pipeline's tests read a saved clip

    rig = synthetic.RIGS[1].name
    asked = [*RUN, *ANYTOP, *MAX_PATH, "--skeleton", rig, "--sampler.steps", "4", "--n_frames", str(FRAMES), "--seed", "3"]
    trained = ["--checkpoint", str(anytop_run)]

    # No checkpoint, three samples: every file is there, and no two clips are the same.
    out = tmp_path / "three"
    capsys.readouterr()
    assert main(["sample", *asked, "--n_samples", "3", "--out", str(out)]) == 0
    assert "untrained model" in capsys.readouterr().err
    stems = [f"{rig}__sample_{i:03d}" for i in range(3)]
    kinds = (".anim.npz", ".bvh", ".positions.npy")
    assert sorted(p.name for p in out.iterdir()) == sorted(stem + kind for stem in stems for kind in kinds)
    places = []
    for stem in stems:
        clip = Animation.load(out / f"{stem}.anim.npz")
        places.append(clip.global_positions())
        written = (places[-1], BVH.read(out / f"{stem}.bvh").to_animation().global_positions(),
                   np.load(out / f"{stem}.positions.npy"))
        for kind, place in zip(kinds, written, strict=True):
            assert len(place) == FRAMES, f"{stem}{kind}: {len(place)} frames, {FRAMES} asked"
            assert np.isfinite(place).all(), f"{stem}{kind}: not finite"
    extent = np.ptp(places[0][0], axis=0).max()
    for a, b in ((0, 1), (0, 2), (1, 2)):
        apart = np.abs(places[a] - places[b]).max() / extent
        assert apart > 100 * SAME, f"samples {a} and {b} are the same clip, {apart:.2e} of extent apart"

    # No checkpoint, one sample: the pipeline of the same config holds the same untrained weights and draws the same noise.
    assert main(["sample", *asked, "--n_samples", "1", "--out", str(tmp_path / "one")]) == 0
    place = Animation.load(tmp_path / "one" / f"{rig}__sample_000.anim.npz").global_positions()
    config = load(SampleConfig, "sample", [*asked, "--n_samples", "1"])
    loaded, untrained = Rig.load(synthetic.ROOT, rig), MotionPipeline.from_config(config)
    got = untrained.generate(loaded, frames=FRAMES, seed=3)
    miss = np.abs(got.global_positions() - place).max() / np.ptp(place[0], axis=0).max()
    with capsys.disabled():
        print(f"\nuntrained {rig}: {miss:.2e} of extent off `sample`")
    assert miss <= SAME, f"untrained: {miss:.2e} of extent off `sample`"
    torch.manual_seed(3)
    fresh = build_model(config, feature_dim=loaded.normalizer.spec.dim)
    held = untrained.model.state_dict()
    for name, weight in fresh.state_dict().items():
        assert torch.equal(weight, held[name]), f"untrained weight {name} is not the one the config's seed gives"

    # A reconstruction without rotations writes positions, and no clip.
    out = tmp_path / "positions"
    assert main(["sample", *asked, *trained, "--n_samples", "1", "--reconstruct.type", "positions", "--out", str(out)]) == 0
    assert [p.name for p in out.iterdir()] == [f"{rig}__sample_000.positions.npy"]

    # A checkpoint trained under another recipe is refused by both, with nothing written.
    out = tmp_path / "refused"
    other = [*asked, "--process.num_steps", "7"]
    capsys.readouterr()
    assert main(["sample", *other, *trained, "--out", str(out)]) == 1
    with pytest.raises(ValueError) as refusal:
        MotionPipeline.from_config(load(SampleConfig, "sample", other), anytop_run)
    for text in (capsys.readouterr().err, str(refusal.value)):
        assert "trained under a different configuration" in text and "process.num_steps" in text, text
    assert not list(out.rglob("*")), "a refused checkpoint left files"

    # The chain the checkpoint recorded counts, not the config's.
    shorter = dataclasses.replace(config, data=dataclasses.replace(config.data, prepare=config.data.prepare[:-1]))
    pipe = MotionPipeline.from_config(shorter, anytop_run)
    assert pipe.prepare == MotionPipeline.from_checkpoint(anytop_run).prepare


def test_pipeline_operations_refuse(anytop_run, modiffae_run, request):
    """What `inbetween`, `blend` and `retarget` refuse, and that a model of the user's own with an `encode` runs."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the pipeline is probed on the synthetic corpus")
    from poseydon import MotionPipeline, Rig  # noqa: PLC0415 - so a missing `MotionPipeline` fails its tests alone

    name = synthetic.RIGS[0].name
    raw = BVH.read(synthetic.RAW / "source" / name / "walk.bvh").to_animation()
    rig, other = Rig.load(synthetic.ROOT, name), Rig.from_files(*_raw(name))
    good, bad = rig.prepare(raw), other.prepare(raw)
    anytop, modiffae = MotionPipeline.from_checkpoint(anytop_run), MotionPipeline.from_checkpoint(modiffae_run)
    anytop.sampler, modiffae.sampler = DDIM(steps=4), DDIM(steps=4)

    with pytest.raises(TypeError, match="no `encode`"):
        anytop.blend(rig, good, good)
    with pytest.raises(TypeError, match="no `encode`"):
        anytop.retarget(rig, good, rig)

    class NoEncode(Denoiser):
        requires = (CLEAN_MOTION,)

        def forward(self, z_t, t, cond, masks=None):
            return Prediction(out=z_t)

    trained, modiffae.model = modiffae.model, NoEncode().eval()
    with pytest.raises(TypeError, match="no `encode`"):
        modiffae.inbetween(rig, good, head=KEEP, tail=KEEP)
    modiffae.model = trained

    for refused in (
        lambda: anytop.inbetween(rig, bad, head=KEEP, tail=KEEP),
        lambda: anytop.inbetween(other, good, head=KEEP, tail=KEEP),
        lambda: modiffae.blend(rig, bad, good),
        lambda: modiffae.blend(rig, good, bad),
        lambda: modiffae.blend(other, good, good, reference_rig=rig, target_rig=rig),
        lambda: modiffae.blend(rig, good, good, reference_rig=other),
        lambda: modiffae.blend(rig, good, good, target_rig=other),
        lambda: modiffae.retarget(rig, bad, rig),
        lambda: modiffae.retarget(other, good, rig),
        lambda: modiffae.retarget(rig, good, other),
    ):
        with pytest.raises(ValueError, match="`prepare` differs"):
            refused()

    for head, tail in ((-1, KEEP), (KEEP, -1), (KEEP, good.anim.n_frames - KEEP)):
        with pytest.raises(ValueError, match="frames"):
            anytop.inbetween(rig, good, head=head, tail=tail)
    with pytest.raises(ValueError, match="keep_last"):
        anytop.inbetween(rig, rig.rest, head=0, tail=0, keep_last=False)
    with pytest.raises(ValueError, match="keep_last"):
        modiffae.retarget(rig, rig.rest, rig, keep_last=False)

    class Own(LatentDenoiser):
        def encode(self, x0, cond):
            return x0.mean(dim=(1, 2)).T[:, :, None, None]

        def decode(self, z0, cond):
            return z0

        def forward(self, z_t, t, cond, masks=None):
            return Prediction(out=0.5 * z_t + cond["z_sem"].permute(1, 2, 3, 0))

    class Ten(Own):
        def encode(self, x0, cond):
            return 10 * super().encode(x0, cond)

    class Masked(Own):
        def encode(self, x0, cond, masks=None):
            return super().encode(x0, cond) * (1 if masks is None else 10)

    class Dict(Own):
        def encode(self, x0, cond):
            return {"latent": super().encode(x0, cond)}

    read = []

    class Reads(Own):
        requires = (CLEAN_MOTION,)
        scale = 1

        def encode(self, x0, cond, masks=None):
            read.append((x0, cond["temporal_valid"], masks))
            # A frame to generate is all zeros, so its mean is 0 at any scale: the 1 lets the scale reach it.
            return self.scale * (1 + super().encode(x0, cond))

    class TenReads(Reads):
        scale = 10

    turn = rig.prepare(BVH.read(synthetic.RAW / "source" / name / "turn.bvh").to_animation())

    def run(model, method: str, *clips, **kw) -> np.ndarray:
        modiffae.model = model().eval()
        got = getattr(modiffae, method)(rig, *clips, **kw)
        place = got.global_positions()
        assert got.n_frames == good.anim.n_frames and np.isfinite(place).all(), f"{model.__name__}.{method}"
        return place

    def off(mine: np.ndarray, theirs: np.ndarray) -> float:
        return np.abs(mine - theirs).max() / np.ptp(theirs[0], axis=0).max()

    mixed, pinned = run(Own, "blend", good, turn), run(Own, "retarget", good, rig)
    assert off(mixed, run(Own, "blend", good, good)) > 100 * SAME, "blend ignores the target clip"
    assert off(run(Ten, "retarget", good, rig), pinned) > 100 * SAME, "retarget ignores the latent"
    assert off(run(Masked, "blend", good, turn), mixed) > 100 * SAME, "blend gives no masks to an `encode` naming them"
    np.testing.assert_array_equal(run(Masked, "retarget", good, rig), pinned)

    for method, clips in (("blend", (good, good)), ("retarget", (good, rig))):
        with pytest.raises(TypeError, match=r"Dict\.encode returned dict"):
            run(Dict, method, *clips)

    # What the encoder of an in-between gets: the held frames, zeros elsewhere, and a mask that hides the rest.
    ends = {"head": KEEP, "tail": KEEP + 1}
    between = run(Reads, "inbetween", good, **ends)
    x0, visible, masks = read[-1]
    assert masks is not None and masks.frames.all(), "the encoder gets no masks, or padded frames"
    clip = torch.from_numpy(np.array(rig.features(good, keep_last=True).transpose(1, 2, 0)[None], dtype=np.float32))
    frames = clip.shape[-1]
    held = [frame < KEEP or frame >= frames - (KEEP + 1) for frame in range(frames)]
    for frame in range(frames):
        want = clip[..., frame] if held[frame] else torch.zeros_like(clip[..., frame])
        assert torch.equal(x0[..., frame], want), f"feature frame {frame}, held: {held[frame]}"
    expected = torch.zeros(frames + 1, frames + 1, dtype=torch.bool)
    for row in range(frames + 1):
        for column in range(frames + 1):
            expected[row, column] = column == 0 or (row > 0 and held[column - 1])
    assert torch.equal(visible[0], expected), "the encoder attends to frames to generate"
    assert off(run(TenReads, "inbetween", good, **ends), between) > 100 * SAME, "inbetween ignores the latent"


def test_pipeline_takes_own_parts(anytop_run, modiffae_run, request):
    """A control given to a method runs at every step, and a model put into the pipeline is judged by each method."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the pipeline is probed on the synthetic corpus")
    from poseydon import MotionPipeline, Rig  # noqa: PLC0415 - so a missing `MotionPipeline` fails its tests alone

    one, two = (Rig.load(synthetic.ROOT, r.name) for r in synthetic.RIGS)

    def clip(rig, action: str):
        return rig.prepare(BVH.read(synthetic.RAW / "source" / rig.record.rig / f"{action}.bvh").to_animation())

    walk, hop = clip(one, "walk"), clip(two, "hop")
    anytop, modiffae = MotionPipeline.from_checkpoint(anytop_run), MotionPipeline.from_checkpoint(modiffae_run)
    for pipe in (anytop, modiffae):
        pipe.sampler, pipe.reconstruct = DDIM(steps=4), "fk"

    class Still(Control):
        """Holds the clip at the mean pose, and notes whether the latent was pinned when it saw the conditioning."""

        def __init__(self):
            self.saw = []

        def before_step(self, z_t, t, cond):
            self.saw.append("z_sem" in cond)
            return z_t, cond

        def after_step(self, z_t, t, cond):
            return torch.zeros_like(z_t)

    def moves(got) -> float:
        return np.ptp(got.rotations, axis=0).max()

    cases = (
        ("generate", lambda **kw: anytop.generate(one, frames=FRAMES, seed=3, **kw), False),
        ("inbetween", lambda **kw: anytop.inbetween(one, walk, head=KEEP, tail=KEEP, seed=3, **kw), False),
        ("inbetween, modiffae",
         lambda **kw: modiffae.inbetween(one, walk, head=KEEP, tail=KEEP, seed=3, **kw), True),
        ("blend", lambda **kw: modiffae.blend(two, walk, hop, reference_rig=one, seed=3, **kw), True),
        ("retarget", lambda **kw: modiffae.retarget(two, walk, one, seed=3, **kw), True),
    )
    for name, method, pins in cases:
        control = Still()
        got = method(controls=[control])
        assert control.saw == [pins] * 4, f"{name}: the control saw a pinned latent at {control.saw}"
        assert moves(got) <= 1e-6, f"{name}: the control did not have the last word, the pose moves by {moves(got):.2e}"
        free = moves(method())
        assert free > 1e-3, f"{name}: with no control the pose moves by {free:.2e} only"

    swapped, plain = modiffae.model, anytop.model
    anytop.model = swapped
    with pytest.raises(ValueError, match="MoDiffAE cannot generate"):
        anytop.generate(one, frames=FRAMES)
    got = anytop.inbetween(one, walk, head=KEEP, tail=KEEP)
    assert got.n_frames == walk.anim.n_frames and np.isfinite(got.global_positions()).all()
    modiffae.model = plain
    with pytest.raises(TypeError, match="AnyTop has no `encode`"):
        modiffae.blend(two, walk, hop, reference_rig=one)
    with pytest.raises(TypeError, match="AnyTop has no `encode`"):
        modiffae.retarget(two, walk, one)

    class Texted(MODELS.get("anytop")):
        requires = ("topology", "tpose", "text")

    anytop.model = Texted(feature_dim=one.normalizer.spec.dim).eval()
    with pytest.raises(ValueError, match=r"Texted requires conditioner\(s\) text"):
        anytop.generate(one, frames=FRAMES)


def test_pipeline_refusals(anytop_run, tmp_path, request):
    """What a `MotionPipeline` refuses, and what it takes in place of what a checkpoint or a corpus lacks."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the pipeline is probed on the synthetic corpus")
    from poseydon import MotionPipeline, Rig  # noqa: PLC0415 - so a missing `MotionPipeline` fails its tests alone

    name = synthetic.RIGS[0].name
    chain = [entry_of(e) for e in DATA.prepare]

    def edited(file: str, change) -> Path:
        """A copy of the checkpoint with its recipe changed, in a folder with no `recipe.yaml`."""
        state = torch.load(anytop_run, map_location="cpu", weights_only=True)
        change(state["hyper_parameters"])
        torch.save(state, tmp_path / file)
        return tmp_path / file

    pipe = MotionPipeline.from_checkpoint(anytop_run)
    pipe.sampler = DDIM(steps=4)
    rig = Rig.load(synthetic.ROOT, name)
    want = pipe.generate(rig, frames=FRAMES, seed=3).global_positions()

    old = edited("old.ckpt", lambda saved: saved["recipe"]["data"].pop("prepare"))
    with pytest.raises(ValueError, match="prepare="):
        MotionPipeline.from_checkpoint(old)
    passed = MotionPipeline.from_checkpoint(old, prepare=chain)
    passed.sampler = DDIM(steps=4)
    np.testing.assert_array_equal(passed.generate(rig, frames=FRAMES, seed=3).global_positions(), want)
    with pytest.raises(ValueError, match="records another"):
        MotionPipeline.from_checkpoint(anytop_run, prepare=["up_axis"])
    with pytest.raises(ValueError, match="`prepare` differs"):
        pipe.generate(Rig.from_files(*_raw(name)), frames=FRAMES)

    named = edited("named.ckpt", lambda saved: saved["recipe"]["conditioners"].append("joint_names"))
    with pytest.raises(FileNotFoundError) as missing:
        MotionPipeline.from_checkpoint(named).generate(rig, frames=FRAMES)
    for joint in rig.template.names:
        assert joint in str(missing.value), f"the error does not name the joint {joint}: {missing.value}"
    table = tmp_path / "names.npz"
    np.savez(table, names=np.array(rig.template.names), embeddings=np.random.default_rng(0).random((len(rig.template.names), 768)))
    with_names = MotionPipeline.from_checkpoint(named, joint_names=table)
    with_names.sampler = DDIM(steps=4)
    assert with_names.generate(rig, frames=FRAMES).n_frames == FRAMES

    with pytest.raises(ValueError, match="frames"):
        pipe.generate(rig, frames=0)
    with pytest.raises(ValueError, match="joint names"):
        MotionPipeline.from_checkpoint(anytop_run, joint_names=table)
    with pytest.raises(ValueError, match="`reduce` differs"):
        pipe.generate(Rig.from_files(*_raw(name), prepare=pipe.prepare, reduce=[]), frames=FRAMES)
    with pytest.raises(ValueError, match="`features` differs"):
        pipe.generate(Rig.from_files(*_raw(name), prepare=pipe.prepare, blocks=pipe.blocks[::-1]), frames=FRAMES)

    def drop(saved: dict) -> None:
        del saved["recipe"]

    with pytest.raises(ValueError, match="no recipe"):
        MotionPipeline.from_checkpoint(edited("bare.ckpt", drop))
    nope = edited("nope.ckpt", lambda saved: saved["recipe"].update(model={"type": "nope"}))
    with pytest.raises(ValueError, match="does not decode"):
        MotionPipeline.from_checkpoint(nope)
    pipe.reconstruct = "positions"
    with pytest.raises(ValueError, match="positions"):
        pipe.generate(rig, frames=FRAMES)
    autoencoder = MODELS.get("modiffae")
    pipe.model = autoencoder(feature_dim=rig.normalizer.spec.dim)
    with pytest.raises(ValueError, match=autoencoder.__name__):
        pipe.generate(rig, frames=FRAMES)

    # One `JointNames` used on rigs of two corpora reads each corpus's own file.
    shared = JointNames()
    for number, value in (("one", 1.0), ("two", 2.0)):
        file = cache_dir(tmp_path / number) / JOINT_NAME_CACHE
        file.parent.mkdir(parents=True)
        np.savez(file, names=np.array(rig.template.names), embeddings=np.full((len(rig.template.names), 4), value))
        row = shared.extract(SimpleNamespace(root=tmp_path / number, anim=rig.template))
        assert torch.all(row == value), f"corpus {number} got the embeddings of another corpus"


# A model, a loss and a clip op of the user's own, none registered: the module `mine_parts` of the test below.
MINE_PARTS = """
from poseydon.build.clips import ClipOp
from poseydon.build.prepare import EnforceRigid
from poseydon.features.reduce import DropStill
from poseydon.losses.base import LossTerm, element_mask, masked_mean
from poseydon.models import AnyTop

seen = []

class MyModel(AnyTop):
    def __init__(self, feature_dim, layers: int = 1, max_path: int = 3):
        super().__init__(feature_dim, d_model=32, n_layers=layers, n_heads=2, ff_size=64, max_path=max_path)

class MyLoss(LossTerm):
    def __call__(self, x0_hat, x0, batch, aux):
        return masked_mean((x0_hat - x0).abs(), element_mask(batch))

class MyOp(ClipOp):
    def __init__(self, unwanted: str, note: str = "seen"):
        self.unwanted, self.note = unwanted, note

    def windows(self, anim, clip_id):
        seen.append((self.note, clip_id))
        return "unwanted" if clip_id == self.unwanted else [(0, anim.n_frames, 1)]

class MyStage(EnforceRigid):
    '''No `name` of its own.'''

class MyRule(DropStill):
    '''No `name` of its own.'''
"""
# Reads the checkpoint of `MyModel` in a process that did not import its module.
READ_UNIMPORTED = """
import sys
from poseydon.models import MODELS
try:
    MODELS.get("poseydon:MotionPipeline")
except LookupError:
    pass
else:
    sys.exit("a pipeline passed for a model")
assert "poseydon.pipeline" not in sys.modules, "the lookup imported poseydon.pipeline"
from poseydon import MotionPipeline
try:
    MotionPipeline.from_checkpoint(sys.argv[1])
except Exception as error:
    print(error)
else:
    sys.exit("the checkpoint loaded without its module")
assert "mine_parts" not in sys.modules, "the library imported the user's module"
"""
READ_IMPORTED = """
import sys
import mine_parts
from poseydon import MotionPipeline
assert type(MotionPipeline.from_checkpoint(sys.argv[1]).model) is mine_parts.MyModel
"""


def _same_files(got: Path, want: Path, pattern: str = "**/*") -> None:
    """``got`` and ``want`` hold the same files: arrays and manifests by value, every other file byte for byte."""
    from poseydon.core.skeleton import SkeletonManifest  # noqa: PLC0415 - only the preparations' tests read one

    files, wanted = ({p.relative_to(f) for p in f.glob(pattern) if p.is_file()} for f in (got, want))
    assert files and files == wanted, f"{got} and {want} hold other files: {sorted(files ^ wanted)}"
    for name in sorted(files):
        a, b = got / name, want / name
        if name.suffix == ".npz":
            with np.load(a, allow_pickle=True) as x, np.load(b, allow_pickle=True) as y:
                assert sorted(x.files) == sorted(y.files), f"{name}: other keys"
                for key in x.files:
                    assert (x[key].shape, x[key].dtype) == (y[key].shape, y[key].dtype), f"{name}: {key}"
                    np.testing.assert_equal(x[key], y[key], f"{name}: {key}")
        elif name.name == "manifest.yaml":
            x, y = (dataclasses.replace(SkeletonManifest.load(p), source=None) for p in (a, b))
            assert x == y, f"{name}: another manifest"
        else:
            assert a.read_bytes() == b.read_bytes(), f"{name}: other bytes"


def test_training_from_python(tmp_path, request, monkeypatch):
    """A training and a preparation made of Python objects: the same run as from YAML, with classes of the user's own
    that are not registered, and a wrong thing in a slot refused before a file is written."""
    if request.config.getoption("--dataset") != synthetic.NAME:
        pytest.skip("the training runs on the synthetic corpus")
    from poseydon import MotionPipeline, Rig, api, configure  # noqa: PLC0415 - so a missing `configure` fails its test alone
    from poseydon import config as schema  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.augment.base import AUGMENTATIONS  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.augment.topology import DropEndEffector  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.build.corpus import CORPORA  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.build.prepare import EnforceRigid  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.build.sources import BvhFiles  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.conditioners.skeleton import Topology  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.data.normalize import BlockPolicy  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.losses import SimpleLoss  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.models import AnyTop  # noqa: PLC0415 - only this test makes a config in Python
    from poseydon.training.build import build_datamodule  # noqa: PLC0415 - only this test makes a config in Python

    monkeypatch.setenv("WANDB_MODE", "disabled")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    read = load(TrainConfig, "train", _train(ANYTOP))
    made = TrainConfig(
        data=schema.DataConfig(
            paths=schema.Paths(raw="data/_raw/synthetic", root="data/synthetic", rigs="data/synthetic/rigs",
                               index="data/synthetic/index.jsonl"),
            source=configure(BvhFiles, fps=30),
            prepare=["up_axis", "rest_relative", {"type": "promote_root"}, configure(EnforceRigid, joint_translation="drop"),
                     {"type": "face_rest_axis", "axis": "+Z"}, {"type": "face_axis", "axis": "+Z"}, "centre_xz",
                     {"type": "scale", "target": 0.20921428571428569}, {"type": "ground", "mode": "mesh"}],
            reduce=("drop_still", {"type": "drop_end_sites", "tolerance": 1e-8}, "fold_into_root"),
            labels=schema.Labels(joint_names={"type": "humanize", "lowercase": True, "expand_sides": True},
                                 contact=schema.Contact(max_height=0.3, max_speed=0.044721359549995794)),
            corpus="per_rig_directory",
            loader=schema.Loader(batch_size=4, num_workers=0, window={"type": "random_crop", "length": 16}),
        ),
        features=schema.FeaturesConfig(
            blocks=["ric_pos", "rot6d_joint", "heading", "local_vel", "foot_contact"],
            normalize=[*(BlockPolicy(name, center=True, scale="channel")
                         for name in ("ric_pos", "rot6d_joint", "rot6d_bone", "heading", "local_vel")),
                       BlockPolicy("foot_contact", center=False, scale="none")],
        ),
        model=configure(AnyTop, d_model=256, n_layers=8, name_embedding_dim=768, max_path=3),
        process="gaussian",
        conditioners=[configure(Topology, max_path=3), "tpose", "norm_stats"],
        augmentations=[configure(DropEndEffector, p=1 / 3), {"type": "duplicate_joint", "p": 1 / 3}],
        losses={SimpleLoss: 1, "geodesic": 1.0},
        optimizer=schema.Optimizer(learning_rate=1e-4),
        trainer=schema.Trainer(max_steps=5, accelerator="cpu", log_every_n_steps=1),
    )
    assert to_dict(made) == to_dict(read), "the config made in Python is not the one read from YAML"
    assert AUGMENTATIONS.build(configure(DropEndEffector, p=0.3)).rate == (0.1, 0.2, 0.3)
    runs = [api.train(config, out=tmp_path / name, progress_bar=False) for name, config in (("yaml", read), ("python", made))]
    recipes = [read_recipe(run) for run in runs]
    assert recipes[0] == recipes[1], "the two runs record different recipes"
    states = [torch.load(run / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=True)["state_dict"] for run in runs]
    assert states[0].keys() == states[1].keys()
    assert all(torch.equal(tensor, states[1][key]) for key, tensor in states[0].items()), "the two runs' weights differ"

    # A whole dataset from Python objects, with no manifest file: the corpus and the run of the YAML files.
    from poseydon.core.authority import SourceArtifacts  # noqa: PLC0415 - only this test makes a wrong manifest
    from poseydon.core.skeleton import (  # noqa: PLC0415 - only this test makes a manifest by hand
        ContactParams,
        FacingPair,
        ManifestError,
        SkeletonManifest,
    )

    def paths(root: Path, rigs: Path | None = None) -> dict[str, str]:
        return {"root": str(root), "rigs": str(rigs or root / "rigs"), "index": str(root / "index.jsonl")}

    def at(root: Path, rigs: Path | None = None) -> list[str]:
        return [part for key, value in paths(root, rigs).items() for part in (f"--data.paths.{key}", value)]

    def in_python(root: Path, rigs: Path | None = None):
        return schema.CorpusConfig(features=made.features, data=schema.DataConfig(
            paths=schema.Paths(raw="data/_raw/synthetic", **paths(root, rigs)), source=made.data.source,
            prepare=made.data.prepare, reduce=made.data.reduce, labels=made.data.labels))

    def files_of(root: Path) -> dict[Path, bytes]:
        return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}

    biped = synthetic.RIGS[0].manifest
    quad = SkeletonManifest(
        name="Quad", rest_pose="rest.bvh", up_axis="+Z", ground="joints", tags=("quadruped",),
        facing=(FacingPair(right="RHindLeg", left="LHindLeg"), FacingPair(right="RFrontLeg", left="LFrontLeg")),
        foot_joints=("LFrontFoot", "RFrontFoot", "LHindFoot", "RHindFoot"))
    from_yaml, from_python = (tmp_path / side / "corpus" for side in ("yaml", "python"))
    for rig in synthetic.RIGS:
        (from_yaml / "rigs" / rig.name).mkdir(parents=True)
        shutil.copy(synthetic.ROOT / "rigs" / rig.name / "manifest.yaml", from_yaml / "rigs" / rig.name)
    yaml_config = load(schema.CorpusConfig, "build", ["--data", synthetic.NAME, *at(from_yaml)])
    python_config = in_python(from_python)
    assert not list(from_python.rglob("manifest.yaml"))
    for result, built in (api.prepare(yaml_config), api.prepare(python_config, manifests=[biped, quad])):
        assert result.clips == 10 and not built.failures, (result.warnings, built.failures)
    _same_files(from_python, from_yaml)
    # The files of the YAML corpus name the facing pairs, so a rewrite of the same manifests would show.
    written = [from_yaml / "rigs" / rig.name / "manifest.yaml" for rig in synthetic.RIGS]
    before = [path.read_bytes() for path in written]
    api.prepare(yaml_config, manifests=[biped, quad])
    assert [path.read_bytes() for path in written] == before, "a manifest that says the same was rewritten"

    # Clips held out from Python: the files of label files edited by hand, and a key of the user's own stays.
    for root in (from_yaml, from_python):
        with (root / "clips" / "Quad" / "turn.yaml").open("a") as labels:
            labels.write("text: a slow turn\n")
    for label, split in (("Quad/turn", "test"), ("Biped/hop", "held out")):
        path = from_yaml / "clips" / f"{label}.yaml"
        labels = path.read_text()
        assert "split: train" in labels, labels
        path.write_text(labels.replace("split: train", f"split: {split}"))
    api.prepare(yaml_config)
    held = {"Quad__turn": "test", "Biped__hop": "held out"}
    api.prepare(python_config, splits=held)
    _same_files(from_python, from_yaml)
    rows = [json.loads(line) for line in (from_python / "index.jsonl").read_text().splitlines()]
    assert {row["clip_id"]: row["split"] for row in rows} == {
        "Biped__walk": "train", "Biped__turn": "train", "Biped__hop": "held out", "Biped__idle": "train",
        "Quad__walk": "train", "Quad__turn": "test", "Quad__hop": "train", "Quad__idle": "train"}
    turn = from_python / "clips" / "Quad" / "turn.yaml"
    assert yaml.safe_load(turn.read_text()) == {"action": "turn", "split": "test", "text": "a slow turn"}

    with_loader = dataclasses.replace(python_config.data, loader=made.data.loader)
    trainings = (
        ("yaml2", load(TrainConfig, "train", [*_train(ANYTOP), *at(from_yaml), "--trainer.max_steps", "2"])),
        ("python2", dataclasses.replace(made, data=with_loader, trainer=dataclasses.replace(made.trainer, max_steps=2))),
    )
    for _, config in trainings:
        records = build_datamodule(config).train_dataset.records
        assert sorted(record.clip_id for record in records) == [
            "Biped__idle", "Biped__turn", "Biped__walk", "Quad__hop", "Quad__idle", "Quad__walk"]
    runs = [api.train(config, out=tmp_path / name, progress_bar=False) for name, config in trainings]
    recipes = [read_recipe(run) for run in runs]
    assert [recipe["data"]["paths"].pop("root") for recipe in recipes] == [str(from_yaml), str(from_python)]
    assert recipes[0] == recipes[1], "the two corpora give different recipes"
    states = [torch.load(run / "checkpoints" / "last.ckpt", map_location="cpu", weights_only=True)["state_dict"]
              for run in runs]
    assert all(torch.equal(tensor, states[1][key]) for key, tensor in states[0].items()), "the two runs' weights differ"

    # A file that says something else stays, and nothing is written, also not the new character given before it.
    other = {**synthetic.RIGS[1].manifest, "skeleton": "Other"}
    new, kept = from_python / "rigs" / "Other", from_python / "rigs" / "Quad" / "manifest.yaml"
    text = kept.read_bytes()
    for field, value in (("foot_joints", quad.foot_joints[:2]), ("up_axis", "+Y"), ("contact", ContactParams(0.2, 0.3)),
                         ("artifacts", SourceArtifacts(bvh="rest.bvh", fbx="x.fbx"))):
        with pytest.raises(FileExistsError) as error:
            api.prepare(python_config, manifests=[other, dataclasses.replace(quad, **{field: value})])
        assert all(part in str(error.value) for part in ("Quad", str(kept), field)), str(error.value)
        assert kept.read_bytes() == text and not new.exists(), field

    # A refused `splits=` leaves the label files; what can be known before stage 1 writes no manifest either.
    before = files_of(from_python)
    for splits, kind, says, rigs, given in (
        (["Quad__turn"], TypeError, ("mapping",), None, [other]),
        ({"Quad__walk": None}, TypeError, ("Quad__walk",), None, [other]),
        ({"Quad__walk": ""}, TypeError, ("Quad__walk",), None, [other]),
        ({"Quad__walk": "test", "Nobody__walk": "test", "turn": "test"}, ValueError, ("Nobody__walk", "'turn'"),
         None, [other]),
        ({"Quad__walk": "test"}, ValueError, ("Quad__walk",), ["Biped"], [other]),
        ({"Quad__walk": "test", "Quad__trun": "test"}, ValueError, ("Quad__trun", "Quad__turn"), None, None),
        ({"Quad__walk": "test", "Quad__turn": "val"}, FileExistsError, ("Quad__turn", str(turn), "'test'", "'val'"),
         None, [other]),
    ):
        with pytest.raises(kind) as error:
            api.prepare(python_config, rigs=rigs, manifests=given, splits=splits)
        assert all(part in str(error.value) for part in says), str(error.value)
        assert files_of(from_python) == before and not new.exists(), f"{splits}: a refused call changed files"
    # A file that holds the given split is not written again, so its comment stays.
    turn.write_text("# checked by hand\n" + turn.read_text())
    before = files_of(from_python)
    api.prepare(python_config, splits=held)
    assert files_of(from_python) == before, "the same splits again changed files"
    for refused, kind, says, rigs in (
        (other, TypeError, "list", None),
        ([other, other], ManifestError, "Other", None),
        ([other, {**other, "skeleton": "../x"}], ManifestError, r"\.\./x", None),
        ([other], FileNotFoundError, "Nobody", ["Nobody"]),
    ):
        with pytest.raises(kind, match=says):
            api.prepare(python_config, rigs=rigs, manifests=refused)
        assert not new.exists(), f"{kind.__name__}: a refused call wrote a manifest"

    one = tmp_path / "one" / "corpus"
    result, built = api.prepare(in_python(one), rigs=["Quad"], manifests=[biped, quad])
    assert result.rigs == ["Quad"] and result.clips == 5 and not built.failures
    assert sorted(p.parent.name for p in one.glob("rigs/*/manifest.yaml")) == ["Biped", "Quad"]
    two = tmp_path / "two" / "corpus"
    api.prepare(in_python(two), manifests=[quad], splits={"Quad__turn": "test"})
    assert (two / "clips" / "Quad" / "turn.yaml").read_bytes() == b"action: turn\nsplit: test\n"
    rows = [json.loads(line) for line in (two / "index.jsonl").read_text().splitlines()]
    assert {row["clip_id"]: row["split"] for row in rows} == {
        "Quad__walk": "train", "Quad__turn": "test", "Quad__hop": "train", "Quad__idle": "train"}

    # No character is an error, which names the folder.
    with pytest.raises(FileNotFoundError):
        api.prepare(python_config, rigs=[])
    empty, never = tmp_path / "empty_rigs", tmp_path / "never" / "corpus"
    empty.mkdir()
    with pytest.raises(FileNotFoundError, match=re.escape(str(empty))):
        api.prepare(in_python(never, empty))
    before = files_of(from_python)
    with pytest.raises(FileNotFoundError, match="Nobody"):
        api.prepare(python_config, rigs=["Nobody"])
    assert files_of(from_python) == before, "a refused call changed the corpus"
    with pytest.raises(SystemExit) as ended:
        main(["prepare", "--data", synthetic.NAME, *at(never, empty)])
    assert str(empty) in str(ended.value.code), ended.value.code
    script = subprocess.run([sys.executable, synthetic.STAGES[0], "--data", synthetic.NAME, *at(never, empty)],
                            capture_output=True, text=True, check=False)
    assert script.returncode != 0 and str(empty) in script.stderr and "Traceback" not in script.stderr, _ended(script)
    assert not never.exists()

    # Every character fails, the rigs stand outside a root that no file has made: the warnings come back (#378).
    failed = in_python(tmp_path / "failed" / "corpus", tmp_path / "failed" / "rigs")
    failed.data.clips = [{"type": "max_length", "frames": 300}]
    result, built = api.prepare(failed, manifests=[{"skeleton": "Nobody", "facing": None}])
    assert result.clips == 0 and len([w for w in result.warnings if w.startswith("Nobody: ")]) == 1, result.warnings
    assert not built.failures
    assert json.loads((tmp_path / "failed" / "corpus" / "dropped.json").read_text()) == {}

    with pytest.raises(ValueError, match="loader"):
        api.train(dataclasses.replace(made, data=python_config.data), out=tmp_path / "no_loader")
    assert not (tmp_path / "no_loader").exists()

    module = tmp_path / "module" / "mine_parts.py"
    module.parent.mkdir()
    module.write_text(MINE_PARTS)
    monkeypatch.syspath_prepend(module.parent)
    # Recorded as absent, so that the end of the test takes the module out again.
    monkeypatch.setitem(sys.modules, "mine_parts", None)
    del sys.modules["mine_parts"]
    mine = importlib.import_module("mine_parts")

    own = dataclasses.replace(made, model=configure(mine.MyModel, layers=2), losses={"simple": 1.0, mine.MyLoss: 0.5})
    run = api.train(own, out=tmp_path / "own", progress_bar=False)
    assert run.name == "MyModel-b4", f"the run's folder is {run.name}"
    checkpoint, recipe = run / "checkpoints" / "last.ckpt", read_recipe(run)
    assert recipe["model"] == {"type": "mine_parts:MyModel", "layers": 2, "max_path": 3}
    assert recipe["losses"] == {"simple": 1.0, "mine_parts:MyLoss": 0.5}
    with pytest.raises(ValueError, match=r"--model\.type mine_parts:MyModel --custom_imports mine_parts"):
        check_recipe(made, recipe)
    chain = [configure(EnforceRigid) if e.type == "enforce_rigid" else e for e in made.data.prepare]
    pipe = MotionPipeline.from_checkpoint(checkpoint, prepare=chain)
    assert type(pipe.model) is mine.MyModel
    assert chain_from(chain).entries == pipe.prepare
    pipe.sampler = DDIM(steps=4)
    motion = pipe.generate(Rig.load(synthetic.ROOT, WHEEL_RIG), frames=FRAMES)
    assert motion.n_frames == FRAMES and np.isfinite(motion.global_positions()).all()

    env = {**os.environ, "PYTHONPATH": str(module.parent)}
    for code, said in ((READ_UNIMPORTED, "import the module `mine_parts`"), (READ_IMPORTED, "")):
        ended = subprocess.run([sys.executable, "-c", code, str(checkpoint)], env=env, capture_output=True, text=True,
                               check=False)
        assert ended.returncode == 0, _ended(ended)
        assert said in ended.stdout, f"the error does not say {said!r}: {ended.stdout}"

    def corpus(name: str):
        """The synthetic corpus's build config, writing into a new folder ``name``, with manifests of its own."""
        rigs = tmp_path / f"{name}_rigs"
        for rig in synthetic.RIGS:
            (rigs / rig.name).mkdir(parents=True)
            shutil.copy(synthetic.ROOT / "rigs" / rig.name / "manifest.yaml", rigs / rig.name)
        root = tmp_path / name
        return root, load(schema.CorpusConfig, "build", [
            "--data", synthetic.NAME, "--data.paths.root", str(root), "--data.paths.rigs", str(rigs),
            "--data.paths.index", str(root / "index.jsonl")])

    root, build = corpus("prepared")
    dropped = f"{synthetic.RIGS[0].name}-hop"
    build.data.clips = [configure(mine.MyOp, unwanted=dropped)]
    build.data.clips.append(configure(mine.MyOp, unwanted="none", note="appended"))
    result, built = api.prepare(build)
    clips = {f"{rig.name}-{clip.action}" for rig in synthetic.RIGS for clip in synthetic.CLIPS}
    assert {clip for note, clip in mine.seen if note == "seen"} == clips
    assert {clip for note, clip in mine.seen if note == "appended"} == clips - {dropped}
    assert result.dropped == {dropped: "MyOp: unwanted"} and not built.failures
    assert {f"{p.parent.name}-{p.stem}" for p in root.glob("clips/*/*.bvh")} == clips - {dropped}
    with pytest.raises(ValueError, match=r"(?s)Biped__hop.*MyOp: unwanted"):
        api.prepare(build, splits={"Biped__hop": "test"})

    class Local(AnyTop):
        """Not at the top level of a module, so no other program finds it."""

    finished = AnyTop(feature_dim=8, d_model=8, n_layers=1, n_heads=1, ff_size=8)
    for slot, value, text in (
        ("model", finished, r"configure\(Class, \.\.\.\).*finished `AnyTop`"),
        ("model", AnyTop, r"configure\(AnyTop\)"),
        ("model", configure(AnyTop, no_such=1), "AnyTop.*no_such.*d_model"),
        ("model", configure(AnyTop, feature_dim=8), "feature_dim"),
        ("model", configure(AnyTop, d_model="big"), "big"),
        ("model", configure(AnyTop, d_model=torch.nn.Linear(1, 1)), "recipe records"),
        ("model", configure(BvhFiles), "must extend `Denoiser`"),
        ("model", configure(Denoiser), "abstract"),
        ("model", configure(Local), "top level of a module"),
        ("model", read.process, "process"),
        ("model", None, "model"),
        ("conditioners", ["tpose", Topology()], r"\[1\].*finished `Topology`"),
        ("conditioners", "tpose", "list"),
        ("losses", [("mine", 1.0, SimpleLoss())], "MyLoss: 0.5"),
        ("losses", {SimpleLoss(): 1.0}, "MyLoss: 0.5"),
        ("losses", {"simple": SimpleLoss()}, "MyLoss: 0.5"),
        ("losses", {"simple": 1.0, SimpleLoss: 0.5}, "simple"),
        ("losses", {AnyTop: 1.0}, "must extend `LossTerm`"),
    ):
        with pytest.raises(TypeError, match=rf"(?s)TrainConfig\.{slot}.*{text}"):
            setattr(made, slot, value)
        with pytest.raises(TypeError, match=rf"TrainConfig\.{slot}"):
            dataclasses.replace(made, **{slot: value})
    with pytest.raises(TypeError, match=r"DataConfig\.source.*finished `BvhFiles`"):
        made.data.source = BvhFiles(fps=30)
    with pytest.raises(TypeError, match=r"DataConfig\.prepare\[0\].*give the class a `name`"):
        made.data.prepare = [configure(mine.MyStage)]
    with pytest.raises(TypeError, match=r"DataConfig\.reduce\[0\].*give the class a `name`"):
        made.data.reduce = [configure(mine.MyRule)]
    with pytest.raises(TypeError, match="takes a class"):
        configure(finished)
    assert to_dict(made) == to_dict(read), "a refused value stayed in the config"

    root, build = corpus("refused")
    build.data.clips.append(mine.MyOp("none"))
    with pytest.raises(TypeError, match=r"DataConfig\.clips\[0\].*finished `MyOp`"):
        api.prepare(build)
    made.conditioners.append(Topology())
    with pytest.raises(TypeError, match=r"TrainConfig\.conditioners\[3\].*finished `Topology`"):
        api.train(made, out=tmp_path / "refused_runs")
    assert not root.exists() and not (tmp_path / "refused_runs").exists(), "a refused config wrote files"

    # A record is data from outside: it names a component, or nothing.
    for registry in (MODELS, CORPORA):
        with pytest.raises(LookupError):
            registry.get("subprocess:Popen")
    # A class defined again under its name, as a notebook cell run twice does.
    again = importlib.reload(mine)
    assert type(MODELS.build(configure(again.MyModel), feature_dim=8)) is again.MyModel


GUIDE = Path("docs/parallax/pages/user-guide/python.md")
GETTING_STARTED = Path("docs/parallax/pages/user-guide/getting-started.md")
SNIPPET_LINES = 15
# The test's own code around the training snippet: it keeps each total loss and the weights before the first step.
TRAINING_PROLOGUE = """
from poseydon.training.task import MotionTask

_forward, _totals, _first = MotionTask.forward, [], []

def _watched(self, batch):
    if not _first:
        _first.append((self, [p.detach().clone() for p in self.parameters()]))
    loss = _forward(self, batch)
    _totals.append(float(loss.detach()))
    return loss

MotionTask.forward = _watched
"""
TRAINING_EPILOGUE = """
import math
import sys

assert _totals, "the loop computed no loss"
assert all(math.isfinite(v) for v in _totals), f"a loss is not finite: {_totals}"
_task, _before = _first[0]
assert any(not torch.equal(p, q) for p, q in zip(_task.parameters(), _before)), "the loop changed no weight"
assert "lightning" not in sys.modules, "the snippet imported lightning"
assert "poseydon.config" not in sys.modules, "the snippet imported poseydon.config"
"""
# Appended to the module `mine` of the User Guide: each of the user's four parts records that it ran, and whether it
# ran in training or in sampling, which runs without gradients.
RECORD_PARTS = """
import torch

calls = set()

def _record(owner, method, part):
    run = getattr(owner, method)
    def recorded(self, *args, **kwargs):
        calls.add((part, "training" if torch.is_grad_enabled() else "sampling"))
        return run(self, *args, **kwargs)
    setattr(owner, method, recorded)

_record(MyModel, "forward", "model")
_record(MySampler, "sample", "sampler")
_record(MyControl, "after_step", "control")
_record(MyLoss, "__call__", "loss")
"""
CHECK_PARTS = """
import math

import mine
import numpy

assert mine.calls == {("model", "training"), ("loss", "training"), ("model", "sampling"), ("sampler", "sampling"),
                      ("control", "sampling")}, f"the parts of the user's own that ran: {sorted(mine.calls)}"
assert math.isfinite(float(loss)), f"the user's loss is {loss}"
assert motion.n_frames == 60 and numpy.isfinite(motion.rotations).all(), "the clip is not as asked"
"""
# Appended to the block of the User Guide that defines a character in Python: the rig is that of the manifest file.
CHECK_MANIFEST = """
import numpy as np
from poseydon.io.bvh import BVH

read = Rig.from_files(folder / "rest.bvh", sorted(folder.glob("*.bvh")), folder / "manifest.yaml")
walk = BVH.read(folder / "walk.bvh").to_animation()
np.testing.assert_array_equal(rig.normalizer.mean, read.normalizer.mean)
np.testing.assert_array_equal(rig.normalizer.std, read.normalizer.std)
np.testing.assert_array_equal(rig.rest_frame(), read.rest_frame())
np.testing.assert_array_equal(rig.features(rig.prepare(walk)), read.features(read.prepare(walk)))
"""

# Appended to the training from Python of the User Guide.
CHECK_CONFIGURED = """
from pathlib import Path
import numpy
from poseydon import MotionPipeline, Rig
from poseydon.io.bvh import BVH
from poseydon.sampling import DDIM

pipe = MotionPipeline.from_checkpoint(run / "checkpoints" / "last.ckpt")
pipe.sampler = DDIM(steps=4)
loaded, files = Rig.load("corpus", {rig!r}), Path("character")
motion = pipe.generate(loaded, frames=16)
assert motion.n_frames == 16 and numpy.isfinite(motion.global_positions()).all(), "the clip is not as asked"
made = pipe.rig(files / "rest.bvh", sorted(files.glob("*.bvh")), Path("corpus/rigs") / {rig!r} / "manifest.yaml")
for what in ("mean", "std"):
    numpy.testing.assert_allclose(getattr(made.normalizer, what), getattr(loaded.normalizer, what), rtol=0, atol=1e-6)
# The statistics leave out the foot contacts, so the thresholds show in the features only.
walk = BVH.read(files / "walk.bvh").to_animation()
features = [rig.features(rig.prepare(walk)) for rig in (made, loaded)]
numpy.testing.assert_allclose(*features, rtol=0, atol=1e-5)
"""


def test_guide_snippets(tmp_path, monkeypatch, anytop_run, modiffae_run):
    """Every Python block of the User Guide's page PoseYdon in Python, run from the built wheel in an empty folder."""
    import dataclasses  # noqa: PLC0415 - only this test edits a parsed BVH

    from poseydon.core.animation import Animation  # noqa: PLC0415 - only this test and the pipeline's read a clip

    page = GUIDE.read_text(encoding="utf-8")
    blocks = re.findall(r"^```python\n(.*?)^```$", page, re.MULTILINE | re.DOTALL)
    assert blocks, f"{GUIDE} has no Python block"
    importing = [block for block in blocks if "from mine import" in block]
    assert len(importing) == 1, f"{GUIDE}: {len(importing)} blocks import from `mine`, not one"
    using = importing[0]
    names = re.search(r"^from mine import (.+)$", using, re.MULTILINE)[1].split(", ")
    declaring = [block for block in blocks if all(f"class {name}(" in block for name in names)]
    assert len(declaring) == 1, f"{GUIDE}: {len(declaring)} blocks define all of {names}, not one"
    defining = declaring[0]
    for what, block in (("that defines the user's parts", defining), ("that uses them", using)):
        count = sum(1 for line in block.splitlines() if line.strip())
        assert count <= SNIPPET_LINES, f"the snippet {what} has {count} lines, {SNIPPET_LINES} at most"
        for barred in ("poseydon.config", "yaml", "register"):
            assert barred not in block, f"the snippet {what} holds `{barred}`"
        blocks.remove(block)
    generating = [block for block in blocks if "pipe.generate(" in block]
    assert len(generating) == 1, f"{GUIDE}: {len(generating)} blocks call `pipe.generate(`, not one"
    calls = ("pipe.inbetween(", "pipe.blend(", "pipe.retarget(")
    operating = [block for block in blocks if all(call in block for call in calls)]
    assert len(operating) == 1, f"{GUIDE}: {len(operating)} blocks call all of {calls}, not one"
    for block in (generating[0], operating[0]):
        assert "poseydon.config" not in block and "yaml" not in block.replace("manifest.yaml", "")
    asked = int(re.search(r"frames=(\d+)", generating[0])[1])
    defined = [block for block in blocks if '"skeleton": "' in block]
    assert len(defined) == 1, f"{GUIDE}: {len(defined)} blocks define a character in Python, not one"
    character = re.search(r'"skeleton": "(\w+)"', defined[0])[1]
    assert character in [r.name for r in synthetic.RIGS], f"{GUIDE}: `{character}` is no synthetic rig"
    for number, block in enumerate(blocks, 1):
        count = sum(1 for line in block.splitlines() if line.strip())
        assert count <= SNIPPET_LINES, f"snippet {number} has {count} lines, {SNIPPET_LINES} at most"
    loops = [number for number, block in enumerate(blocks, 1) if "optimizer.step()" in block]
    assert len(loops) == 1, f"{GUIDE}: {len(loops)} blocks that call `optimizer.step()`, not one"
    training = blocks[loops[0] - 1]
    assert "poseydon.config" not in training and "yaml" not in training, "the training snippet reads a config"
    # It runs on its own, at the end.
    blocks.remove(training)
    configured = [block for block in blocks if "api.train(" in block]
    assert len(configured) == 1, f"{GUIDE}: {len(configured)} blocks call `api.train(`, not one"
    assert "yaml" not in configured[0] and "load(" not in configured[0], "the training from Python reads a config file"
    # It runs once too, beside a corpus.
    blocks.remove(configured[0])
    prepared = [block for block in blocks if "api.prepare(" in block]
    assert len(prepared) == 1, f"{GUIDE}: {len(prepared)} blocks call `api.prepare(`, not one"
    assert "yaml" not in prepared[0] and "load(" not in prepared[0], "the preparation from Python reads a config file"
    # It runs once, beside the raw files alone.
    blocks.remove(prepared[0])

    python = tmp_path / "venv" / "bin" / "python"
    for step in (["uv", "build", "--wheel", "-o", str(tmp_path / "dist")],
                 ["uv", "venv", str(tmp_path / "venv"), "--python", sys.executable]):
        subprocess.run(step, check=True, capture_output=True)
    wheel = next((tmp_path / "dist").glob("*.whl"))
    subprocess.run(["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)], check=True,
                   capture_output=True)
    env = {**os.environ, "PYTHONPATH": str(Path(np.__file__).parents[1])}
    where = subprocess.run([python, "-c", "import poseydon; print(poseydon.__file__)"], cwd=tmp_path, env=env,
                           capture_output=True, text=True, check=True).stdout
    assert str(tmp_path) in where, f"poseydon was imported from {where.strip()}, not from the wheel"
    for lazy in ('import sys, poseydon; assert "torch" not in sys.modules',
                 'import sys; from poseydon import MotionPipeline; assert "lightning" not in sys.modules'):
        probe = subprocess.run([python, "-c", lazy], cwd=tmp_path, env=env, capture_output=True, text=True, check=False)
        assert probe.returncode == 0, f"`{lazy}` from the wheel: {probe.stderr[-500:]}"

    scratch = tmp_path / "scratch"
    scratch.mkdir()
    with monkeypatch.context() as here:
        here.chdir(scratch)
        synthetic.write_raw()
    for rig in synthetic.RIGS:
        empty = tmp_path / rig.name
        folder = empty / "character"
        folder.mkdir(parents=True)
        for path in (scratch / synthetic.RAW / "source" / rig.name).glob("*.bvh"):
            shutil.copy(path, folder)
        shutil.copy(scratch / synthetic.ROOT / "rigs" / rig.name / "manifest.yaml", folder)
        # Every synthetic clip starts at the origin, so a restored clip that lost its start would not show.
        walk = BVH.read(folder / "walk.bvh")
        moved = walk.translations.copy()
        for axis in {0, 1, 2} - {rig.up}:
            moved[:, walk.names.index(rig.mover), axis] += 25.0
        dataclasses.replace(walk, translations=moved).write(folder / "walk.bvh")
        shutil.copy(anytop_run, empty / "model.ckpt")
        shutil.copy(modiffae_run, empty / "autoencoder.ckpt")
        second = next(r.name for r in synthetic.RIGS if r.name != rig.name)
        (empty / "other").mkdir()
        for path in (scratch / synthetic.RAW / "source" / second).glob("*.bvh"):
            shutil.copy(path, empty / "other")
        shutil.copy(scratch / synthetic.ROOT / "rigs" / second / "manifest.yaml", empty / "other")
        saved = {what: str(tmp_path / f"{rig.name}_{what}.{kind}")
                 for what, kind in (("motion", "anim.npz"), ("clip", "anim.npz"), ("template", "npz"))}
        operated = {what: str(tmp_path / f"{rig.name}_operated_{what}.{kind}")
                    for what, kind in (("between", "anim.npz"), ("blended", "anim.npz"), ("retargeted", "anim.npz"),
                                       ("clip", "anim.npz"), ("template", "npz"))}
        for number, block in enumerate(blocks, 1):
            code = block
            if block in defined:
                if rig.name != character:
                    continue
                code += CHECK_MANIFEST
            if block in generating:
                code += CHECK_PIPELINE.format(**saved)
            elif block in operating:
                code += CHECK_OPERATIONS.format(**operated)
            before = {p for p in empty.rglob("*") if p.is_file()}
            run = subprocess.run([python, "-c", code], cwd=empty, env=env, capture_output=True, text=True, check=False)
            assert run.returncode == 0, f"snippet {number} on {rig.name}: {run.stderr[-500:]}"
            if block in generating or block in operating:
                new = {p for p in empty.rglob("*") if p.is_file()} ^ before
                assert not new, f"snippet {number} on {rig.name} wrote or removed {sorted(new)}"

        rest = BVH.read(folder / "rest.bvh")
        with np.load(saved["template"]) as template:
            joints = {"motion": (tuple(template["names"]), template["parents"]), "clip": (rest.names, rest.parents)}
        second_block = blocks.index(generating[0]) + 1
        for what, (names, parents) in joints.items():
            got = Animation.load(saved[what])
            told = f"snippet {second_block} on {rig.name}, `{what}`"
            assert got.names == tuple(names), f"{told}: joint names differ"
            np.testing.assert_array_equal(got.parents, parents, f"{told}: hierarchy differs")
            assert got.n_frames == asked, f"{told}: {got.n_frames} frames, asked for {asked}"
            assert np.isfinite(got.rotations).all() and np.isfinite(got.translations).all(), f"{told}: not finite"

        lengths = {name: BVH.read(folder / f"{name}.bvh").rotations.shape[0] for name in ("walk", "turn")}
        far = BVH.read(empty / "other" / "rest.bvh")
        with np.load(operated["template"]) as template:
            mine = (tuple(template["names"]), template["parents"])
            theirs = (tuple(template["second_names"]), template["second_parents"])
        third = blocks.index(operating[0]) + 1
        for what, (names, parents), length in (
            ("between", mine, lengths["walk"]), ("blended", mine, min(lengths.values())),
            ("retargeted", theirs, lengths["walk"]), ("clip", (far.names, far.parents), lengths["walk"]),
        ):
            got = Animation.load(operated[what])
            told = f"snippet {third} on {rig.name}, `{what}`"
            assert got.names == tuple(names), f"{told}: joint names differ"
            np.testing.assert_array_equal(got.parents, parents, f"{told}: hierarchy differs")
            assert got.n_frames == length, f"{told}: {got.n_frames} frames, the input clip has {length}"
            assert np.isfinite(got.rotations).all() and np.isfinite(got.translations).all(), f"{told}: not finite"

        source, back = BVH.read(folder / "walk.bvh"), BVH.read(empty / "restored.bvh")
        what = f"snippet 1 on {rig.name}"
        assert back.names == source.names, f"{what}: joint names differ from the source clip"
        assert back.channels == source.channels, f"{what}: CHANNELS layout differs"
        np.testing.assert_array_equal(back.parents, source.parents, f"{what}: hierarchy differs")
        assert back.rotations.shape[0] == source.rotations.shape[0], f"{what}: {back.rotations.shape[0]} frames"
        # The constant locator above a promoted root is not restored by value (`RigRecord.fixed`).
        above, root = set(), rig.manifest.get("promote_root")
        joint = source.names.index(root) if root else 0
        while source.parents[joint] >= 0:
            joint = int(source.parents[joint])
            above.add(joint)
        keep = [j for j in range(len(source.names)) if j not in above]
        want = source.to_animation().global_positions()
        extent = np.ptp(want[0], axis=0).max()
        np.testing.assert_allclose(back.to_animation().global_positions()[:, keep], want[:, keep], rtol=0,
                                   atol=TOL * extent, err_msg=f"{what}: joint positions")

    # The training snippet reads a whole corpus, not one character, so it runs once. `conftest.py` builds the corpus
    # only for its own dataset, so the test builds it here.
    synthetic.build()
    empty = tmp_path / "training"
    shutil.copytree(synthetic.ROOT, empty / "corpus")
    code = TRAINING_PROLOGUE + training + TRAINING_EPILOGUE
    run = subprocess.run([python, "-c", code], cwd=empty, env=env, capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"snippet {loops[0]}: {run.stderr[-500:]}"

    # The dataset prepared from Python is the synthetic corpus, for the character the block names.
    quad = re.search(r'name="(\w+)"', prepared[0])[1]
    assert quad in [r.name for r in synthetic.RIGS], f"{GUIDE}: `{quad}` is no synthetic rig"
    fresh = tmp_path / "prepared"
    shutil.copytree(synthetic.RAW / "source" / quad, fresh / "raw" / "source" / quad)
    run = subprocess.run([python, "-c", prepared[0]], cwd=fresh, env=env, capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"the preparation from Python: {_ended(run)}"
    _same_files(fresh / "corpus" / "clips" / quad, synthetic.ROOT / "clips" / quad)
    for file in ("skeleton.npz", "preproc.npz", "stats.npz", "manifest.yaml"):
        _same_files(fresh / "corpus" / "rigs" / quad, synthetic.ROOT / "rigs" / quad, file)

    # The training from Python: `generate` refuses a corpus of another chain or other rules, and a rig made as the
    # checkpoint records has the statistics and the features of the corpus.
    alone = tmp_path / "configured"
    shutil.copytree(synthetic.ROOT, alone / "corpus")
    name = synthetic.RIGS[0].name
    shutil.copytree(synthetic.RAW / "source" / name, alone / "character")
    quiet = {key: value for key, value in env.items() if key != "WANDB_API_KEY"} | {"WANDB_MODE": "disabled"}
    run = subprocess.run([python, "-c", configured[0] + CHECK_CONFIGURED.format(rig=name)], cwd=alone, env=quiet,
                         capture_output=True, text=True, check=False)
    assert run.returncode == 0, f"the training from Python: {_ended(run)}"

    # The user's own parts: the block that defines them is the module `mine`, and the block that imports it runs once.
    own = tmp_path / "own"
    shutil.copytree(synthetic.ROOT, own / "corpus")
    shutil.copy(anytop_run, own / "model.ckpt")
    (own / "mine.py").write_text(defining + RECORD_PARTS, encoding="utf-8")
    run = subprocess.run([python, "-c", using + CHECK_PARTS], cwd=own, env=env, capture_output=True, text=True,
                         check=False)
    assert run.returncode == 0, f"the snippet that uses the user's parts: {run.stderr[-500:]}"


def test_getting_started(tmp_path):
    """Every command and Python block of the User Guide's page Getting started, run in the page's order from the built
    wheel in an empty folder. Only `pip install` is left out."""
    page = GETTING_STARTED.read_text(encoding="utf-8")
    blocks = re.findall(r"^```(bash|python)\n(.*?)^```$", page, re.MULTILINE | re.DOTALL)
    # Every other fence line opens a block, so that no command stands in a block this test skips.
    opening = re.findall(r"^[ \t]*(?:```|~~~).*$", page, re.MULTILINE)[::2]
    assert set(opening) <= {"```bash", "```python", "```parallax"}, f"{GETTING_STARTED} opens a block as {opening}"

    installs = [(number, line) for number, (language, text) in enumerate(blocks) if language == "bash"
                for line in text.splitlines() if line.startswith("pip install ")]
    assert len(installs) == 1, f"{GETTING_STARTED}: {len(installs)} `pip install` lines, not one"
    number, install = installs[0]
    assert number == 0, f"`{install}` is not in the first block"
    blocks[0] = ("bash", blocks[0][1].replace(f"{install}\n", "", 1))

    steps = []
    for language, text in blocks:
        if language == "python":
            steps.append("python")
            continue
        continued = False
        for line in filter(str.strip, text.splitlines()):
            if line.startswith("poseydon "):
                steps.append(line.split()[1])
            else:
                assert continued, f"`{line}` is neither a `poseydon` command nor the rest of one"
            continued = line.endswith("\\")
    assert steps == ["list", "python", "prepare", "train", "sample", "export"], steps

    script = next(text for language, text in blocks if language == "python")
    count = sum(1 for line in script.splitlines() if line.strip())
    assert count <= 25, f"the Python block has {count} lines, 25 at most"

    # What the page says, read before its blocks run.
    names = ast.literal_eval(re.search(r"^names = (\(.*\))$", script, re.MULTILINE)[1])
    frames = int(re.search(r"--n_frames (\d+)", page)[1])
    out = re.search(r"--out (\S+\.bvh)", page)[1]
    assert out in page.rsplit("\n```\n", 1)[1], f"the page does not name {out} after its last block"
    assert f"one clip of {frames} frames" in page, f"the prose does not ask for one clip of {frames} frames"

    python = tmp_path / "venv" / "bin" / "python"
    for step in (["uv", "build", "--wheel", "-o", str(tmp_path / "dist")],
                 ["uv", "venv", str(tmp_path / "venv"), "--python", sys.executable]):
        subprocess.run(step, check=True, capture_output=True)
    wheel = next((tmp_path / "dist").glob("*.whl"))
    subprocess.run(["uv", "pip", "install", "--python", str(python), "--no-deps", str(wheel)], check=True,
                   capture_output=True)
    empty = tmp_path / "empty"
    empty.mkdir()
    env = {**os.environ, "PYTHONPATH": str(Path(np.__file__).parents[1]), "WANDB_MODE": "disabled",
           "PYTHONFAULTHANDLER": "1", "PATH": f"{python.parent}{os.pathsep}{os.environ['PATH']}"}
    where = subprocess.run([python, "-c", "import poseydon; print(poseydon.__file__)"], cwd=empty, env=env,
                           capture_output=True, text=True, check=True).stdout
    assert str(tmp_path) in where, f"poseydon was imported from {where.strip()}, not from the wheel"
    command = shutil.which("poseydon", path=env["PATH"])
    assert command is not None and str(tmp_path) in command, f"the blocks would run {command}, not the wheel's"

    for language, text in blocks:
        run = subprocess.run([python, "-c", text] if language == "python" else ["bash", "-euo", "pipefail", "-c", text],
                             cwd=empty, env=env, capture_output=True, text=True, check=False)
        assert run.returncode == 0, f"`{text.splitlines()[0]}`: {_ended(run)}"
        # `sample` without a checkpoint runs an untrained model and exits 0, so the file must be there after `train`.
        if "poseydon train " in text:
            sampling = next(block for _, block in blocks if "poseydon sample " in block)
            checkpoint = re.search(r"--checkpoint (\S+)", sampling)
            assert checkpoint is not None, "the `sample` block gives no checkpoint"
            assert (empty / checkpoint[1]).is_file(), f"`train` did not write {checkpoint[1]}"

    back = BVH.read(empty / out)
    assert back.names == names
    assert back.rotations.shape[0] == frames
    assert np.isfinite(back.rotations).all() and np.isfinite(back.translations).all()
    rest = BVH.read(empty / "data/_raw/synthetic/source/Walker/rest.bvh")
    assert np.array_equal(back.parents, rest.parents)
    np.testing.assert_allclose(back.offsets, rest.offsets, rtol=0, atol=1e-4)
    assert back.channels == rest.channels
