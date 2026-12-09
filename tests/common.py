from __future__ import annotations

import pathlib
from functools import lru_cache

import numpy as np

from cs336_basics.config_schema import Config

FIXTURES_PATH = (pathlib.Path(__file__).resolve().parent) / "fixtures"


def make_tiny_cpu_trainer_config(tmp_path, batch_size: int, micro_batch_size: int, **trainer_overrides) -> Config:
    """Tiny CPU training config on random token files written to `tmp_path`."""
    rng = np.random.default_rng(0)
    for name in ("train", "val"):
        np.save(tmp_path / f"{name}.npy", rng.integers(0, 32, size=2000).astype(np.uint16))

    config = Config()
    config.data.train_path = str(tmp_path / "train.npy")
    config.data.validation_path = str(tmp_path / "val.npy")
    config.data.batch_size = batch_size
    config.data.val_batch_size = micro_batch_size
    config.data.max_batch_size_per_gpu = micro_batch_size
    config.model.vocab_size = 32
    config.model.num_layers = 1
    config.model.d_model = 16
    config.model.num_heads = 2
    config.model.d_ff = 32
    config.model.max_seq_len = 8
    config.trainer.tensorboard_log_dir = ""
    config.trainer.save_dir = str(tmp_path / "ckpt")
    config.trainer.max_steps = 20
    for key, value in trainer_overrides.items():
        setattr(config.trainer, key, value)
    return config


@lru_cache
def gpt2_bytes_to_unicode() -> dict[int, str]:
    """
    Returns a mapping between every possible byte (an integer from 0 to 255) to a
    printable unicode string character representation. This function is taken
    from the GPT-2 code.

    For example, `chr(0)` is `\x00`, which is an unprintable character:

    >>> chr(0)
    '\x00'
    >>> print(chr(0))

    As a result, this function returns a dictionary `d` where `d[0]` returns `Ā`.
    The bytes that are visually printable keep their original string representation [1].
    For example, `chr(33)` returns `!`, and so accordingly `d[33]` returns `!`.
    Note in particular that the space character `chr(32)` becomes `d[32]`, which
    returns 'Ġ'.

    For unprintable characters, the function shifts takes the integer representing
    the Unicode code point of that character (returned by the Python `ord`) function
    and shifts it by 256. For example, `ord(" ")` returns `32`, so the the space character
    ' ' is shifted to `256 + 32`. Since `chr(256 + 32)` returns `Ġ`, we use that as the
    string representation of the space.

    This function can simplify the BPE implementation and makes it slightly easier to
    manually inspect the generated merges after they're serialized to a file.
    """
    # These 188 integers can used as-is, since they are not whitespace or control characters.
    # See https://www.ssec.wisc.edu/~tomw/java/unicode.html.
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    # now get the representations of the other 68 integers that do need shifting
    # each will get mapped chr(256 + n), where n will grow from 0...67 in the loop
    # Get printable representations of the remaining integers 68 integers.
    n = 0
    for b in range(2**8):
        if b not in bs:
            # If this integer isn't in our list of visually-representable
            # charcters, then map it to the next nice character (offset by 256)
            bs.append(b)
            cs.append(2**8 + n)
            n += 1
    characters = [chr(n) for n in cs]
    d = dict(zip(bs, characters))
    return d
