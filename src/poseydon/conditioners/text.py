"""T5 embeddings of joint names, for the `joint_names` conditioner's cache.

Ported from the reference's `T5Conditioner` (`model/modules/conditioners.py`),
so a cache built here matches the one its checkpoints were trained with: the
same name clean-up, rule for rule, quirks included, and the same pooling, the
mean of T5's last hidden state over the name's tokens. The rules that name
rigs (the prefixes to strip, the tails to trim) are the caller's, read from a
config; the rest are the reference's own. Only the cache build needs
`transformers` (the `text` extra); training reads the cache.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence

import numpy as np

T5_MODEL = "t5-base"

_JAPANESE_WORDS = {
    "momo": "Thigh", "sippo": "Tail", "mune": "Chest", "hiza": "Knee", "hara": "Stomach",
    "ashi": "Leg", "hiji": "Elbow", "koshi": "Hips", "te": "Hand", "kubi": "Neck",
    "atama": "Head", "ago": "Jaw", "kata": "Shoulder",
}


def joint_name_text(name: str, prefixes: Sequence[str], tails: Mapping[str, int]) -> str:
    """What T5 reads for a raw joint name: `Bip01_R_Thigh` -> `Right Thigh`.

    The reference's rules, quirks kept so its checkpoints see the same text: a
    name starting with a key of ``tails`` first loses that many characters from
    its end, every matching one of ``prefixes`` is stripped in turn (not only
    the first), and any other one-letter part is dropped.
    """
    for prefix, count in tails.items():
        if name.startswith(prefix):
            name = name[:-count]
    for prefix in prefixes:
        if name.startswith(prefix):
            name = name[len(prefix):]

    words = []
    for part in re.split("(?=[A-Z]|_)", name):
        part = re.sub(r"[\d_]+", "", part)
        if part in ("L", "l"):
            words.append("Left")
        elif part in ("R", "r"):
            words.append("Right")
        elif len(part) <= 1:
            continue
        else:
            words.append(_JAPANESE_WORDS.get(part, "Tail" if part == "Tai" else part))
    return " ".join(words)


def encode_joint_names(
    names: Sequence[str], prefixes: Sequence[str], tails: Mapping[str, int], model: str = T5_MODEL
) -> np.ndarray:
    """``(N, D)`` float32 T5 embeddings, one per name, on the CPU.

    Each name is cleaned up by `joint_name_text` with ``prefixes`` and ``tails``.
    A name that cleans up to nothing embeds as zeros, as in the reference.
    """
    import torch
    from transformers import T5EncoderModel, T5Tokenizer

    texts = [joint_name_text(name, prefixes, tails) for name in names]
    tokenizer = T5Tokenizer.from_pretrained(model)
    encoder = T5EncoderModel.from_pretrained(model).eval()
    inputs = tokenizer(texts, return_tensors="pt", padding=True)
    mask = inputs["attention_mask"]
    mask[[i for i, text in enumerate(texts) if not text]] = 0
    with torch.no_grad():
        hidden = encoder(**inputs).last_hidden_state
    counts = mask.sum(dim=-1).clamp(min=1).unsqueeze(-1)
    return ((hidden * mask.unsqueeze(-1)).sum(dim=-2) / counts).numpy().astype("float32")
