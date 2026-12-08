import json

import numpy as np
import pytest
import torch

from cs336_basics.config_schema import Config
from cs336_basics.dataset import MemoryMappedSFTDataset, save_sft_dataset
from cs336_basics.llama2_tokenizer import load_tokenizer
from cs336_basics.prepare_sft_qa import (
    SplitWriter,
    build_example,
    format_prompt,
    normalize_question,
    parse_conversation,
    process,
)
from cs336_basics.trainer import Trainer

BOS, EOS = 1, 2


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("where was the movie shawshank redemption filmed", "Where was the movie shawshank redemption filmed?"),
        ("  who painted the Mona Lisa?  ", "Who painted the Mona Lisa?"),
        ("name the largest planet.", "Name the largest planet."),
        ("   ", ""),
    ],
)
def test_normalize_question(raw, expected):
    assert normalize_question(raw) == expected


def test_parse_conversation_rejects_malformed_rows():
    user = {"role": "user", "content": "who wrote hamlet"}
    assistant = {"role": "assistant", "content": " William Shakespeare "}
    assert parse_conversation([user, assistant]) == ("Who wrote hamlet?", "William Shakespeare")
    assert parse_conversation([assistant, user]) is None
    assert parse_conversation([user]) is None
    assert parse_conversation([user, {"role": "assistant", "content": ""}]) is None


def test_build_example_masks_only_answer_and_eos():
    ids, mask = build_example([10, 11, 12], [20, 21], BOS, EOS, max_tokens=7)
    assert ids.tolist() == [BOS, 10, 11, 12, 20, 21, EOS]
    assert mask.tolist() == [False, False, False, False, True, True, True]


def test_build_example_drops_examples_longer_than_context():
    assert build_example([10, 11, 12], [20, 21], BOS, EOS, max_tokens=6) is None
    assert build_example([10], [], BOS, EOS, max_tokens=6) is None


def test_process_matches_inference_prompt_and_deduplicates(tmp_path):
    tokenizer = load_tokenizer()
    conversation = [{"role": "user", "content": "who wrote hamlet"}, {"role": "assistant", "content": "Shakespeare"}]
    rows = [{"source": "naturalqa", "conversations": conversation}] * 2 + [
        {"source": "triviaqa", "conversations": conversation}
    ]
    writers = {split: SplitWriter(tmp_path / split, width=33, eos_id=EOS) for split in ("train", "valid")}

    stats = process(tokenizer, rows, writers, max_tokens=32, valid_fraction=0.5)
    split = "train" if stats["kept_train"] else "valid"
    # Duplicates are dropped across sources too.
    assert stats[f"kept_{split}"] == 1 and stats["dropped_duplicate"] == 2
    assert stats["source_naturalqa"] == 1 and stats["source_triviaqa"] == 0
    for writer in writers.values():
        writer.finalize()

    assert json.loads((tmp_path / f"{split}.jsonl").read_text())["source"] == "naturalqa"
    data = MemoryMappedSFTDataset(tmp_path / split, context_length=32, seed=0)
    length = int(data.lengths[0])
    ids = data.input_ids[0].tolist()
    prompt_ids = tokenizer.encode(format_prompt("Who wrote hamlet?"), add_bos=True)
    # Training examples start with exactly the tokens the model sees at inference.
    assert ids[: len(prompt_ids)] == prompt_ids
    assert tokenizer.decode(ids[len(prompt_ids) : length]) == "Shakespeare"
    assert ids[length - 1] == EOS and all(t == EOS for t in ids[length:])
    assert data.loss_mask[0].tolist() == [False] * len(prompt_ids) + [True] * (length - len(prompt_ids)) + [False] * (
        33 - length
    )


def _write_sft_dataset(path, examples, width):
    """examples: list of (ids, number of prompt tokens including BOS)."""
    input_ids = np.full((len(examples), width), EOS, dtype=np.uint16)
    loss_mask = np.zeros((len(examples), width), dtype=bool)
    for i, (ids, n_prompt) in enumerate(examples):
        input_ids[i, : len(ids)] = ids
        loss_mask[i, n_prompt : len(ids)] = True
    lengths = np.array([len(ids) for ids, _ in examples], dtype=np.int64)
    save_sft_dataset(path, input_ids, loss_mask, lengths)


def test_sft_dataset_get_batch_shifts_masks_and_trims(tmp_path):
    path = tmp_path / "sft"
    _write_sft_dataset(path, [([BOS, 5, 6, 7, EOS], 3), ([BOS, 8, 9, EOS], 2)], width=17)
    dataset = MemoryMappedSFTDataset(path, context_length=16, seed=0, pad_multiple=4)
    assert isinstance(dataset.input_ids, np.memmap) and isinstance(dataset.loss_mask, np.memmap)

    x, y = dataset.get_batch(torch.tensor([0, 1]))

    # Longest example has 5 tokens -> 4 (input, target) pairs, already a multiple of pad_multiple.
    assert x.tolist() == [[BOS, 5, 6, 7], [BOS, 8, 9, EOS]]
    ignore = MemoryMappedSFTDataset.IGNORE_INDEX
    assert y.tolist() == [[ignore, ignore, 7, EOS], [ignore, 9, EOS, ignore]]
    assert torch.equal(dataset.sample_indices(3, 8), MemoryMappedSFTDataset(path, 16, seed=0).sample_indices(3, 8))


def test_sft_dataset_rejects_examples_longer_than_context(tmp_path):
    path = tmp_path / "sft"
    _write_sft_dataset(path, [([BOS, 5, 6, 7, EOS], 3)], width=5)
    with pytest.raises(ValueError, match="longer than context_length"):
        MemoryMappedSFTDataset(path, context_length=3, seed=0)


def _make_sft_config(tmp_path, **trainer_overrides) -> Config:
    rng = np.random.default_rng(0)
    for name in ("train", "val"):
        examples = [([BOS, *rng.integers(3, 32, size=n).tolist(), EOS], 3) for n in rng.integers(3, 8, size=20)]
        _write_sft_dataset(tmp_path / name, examples, width=9)
    config = Config()
    config.data.format = "sft"
    config.data.train_path = str(tmp_path / "train")
    config.data.validation_path = str(tmp_path / "val")
    config.data.batch_size = 8
    config.data.val_batch_size = 4
    config.data.max_batch_size_per_gpu = 4
    config.model.vocab_size = 32
    config.model.num_layers = 1
    config.model.d_model = 16
    config.model.num_heads = 2
    config.model.d_ff = 32
    config.model.max_seq_len = 8
    config.trainer.tensorboard_log_dir = ""
    config.trainer.save_dir = str(tmp_path / "ckpt")
    for key, value in trainer_overrides.items():
        setattr(config.trainer, key, value)
    return config


@pytest.mark.parametrize("export", ["pretrained_dir", "pt"])
def test_trainer_init_from_loads_weights_with_fresh_optimizer(tmp_path, export):
    pretrained = Trainer(_make_sft_config(tmp_path))
    for _ in range(2):
        pretrained.train_step()
        pretrained.iteration += 1
    if export == "pretrained_dir":
        source = tmp_path / "pretrained"
        pretrained.model.save_pretrained(source)
    else:
        source = tmp_path / "pretrained.pt"
        pretrained.save_state(source)

    finetuned = Trainer(_make_sft_config(tmp_path, init_from=str(source)))

    for key, value in pretrained.model.state_dict().items():
        assert torch.equal(finetuned.model.state_dict()[key], value)
    assert finetuned.iteration == 0
    assert finetuned.optimizer.state_dict()["state"] == {}
    metrics = finetuned.train_step()
    assert np.isfinite(metrics["loss_training"])
    assert finetuned.tokens_processed > 0
    assert np.isfinite(finetuned.validate_step()["loss_validation"])
