"""Cache T5 embeddings of every joint name in the PoseYdon corpus.

The reference trains with `skip_t5: False` and `cond_mask_prob: 0.0`, so joint
name embeddings are on EVERY forward pass, never masked. `MoDiffAE` treats them
as optional conditioning and skips the term silently when absent, which is why
their absence never raised anything -- it just trained a different model.

Run once per corpus rebuild, for each corpus trained with `joint_names` (the
cache lands in that corpus's `cache_dir`). It needs `transformers` (the `text`
group), which training must never need:

    uv run --group text tools/build_joint_name_cache.py [--corpus data/truebones]

Names are taken POST-REDUCTION -- `skeleton.npz`'s `names` indexed by
`reduction_source_of` -- because that is the joint set the read path yields and
therefore the set the model is conditioned on. The encoding is
`poseydon.conditioners.text`, the reference's own rules ported; the rules that
name rigs come from `--rules` (`configs/text/t5_joint_names.yaml`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import yaml

from poseydon.build.corpus import cache_dir
from poseydon.conditioners.skeleton import JOINT_NAME_CACHE
from poseydon.conditioners.text import encode_joint_names


def reduced_names(rig: Path) -> list[str]:
    with np.load(rig / "skeleton.npz", allow_pickle=True) as data:
        full = [str(n) for n in data["names"]]
        return [full[int(i)] for i in data["reduction_source_of"]]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, default=Path("data/truebones"), help="a data config's paths.root")
    parser.add_argument("--rules", type=Path, default=Path("configs/text/t5_joint_names.yaml"),
                        help="the name clean-up: strip_prefixes, trim_tail")
    args = parser.parse_args()
    corpus, rules = args.corpus, yaml.safe_load(args.rules.read_text())
    rigs = sorted(p for p in (corpus / "rigs").iterdir() if p.is_dir())
    ordered = sorted({name for rig in rigs for name in reduced_names(rig)})
    print(f"{len(ordered)} unique joint names across {len(rigs)} rigs")

    array = encode_joint_names(ordered, rules["strip_prefixes"], rules["trim_tail"])
    print(f"embeddings: {array.shape} dtype={array.dtype}")

    out = cache_dir(corpus) / JOINT_NAME_CACHE
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, names=np.array(ordered), embeddings=array)
    print(f"wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
