# CS336 Spring 2025 Assignment 1: Basics

This repository is my attempt at completing the CS336 Assignment 1. I am not a student anymore, therefore I skipped some of the tasks to save time. 

For a full description of the assignment, see the assignment handout at
[cs336_spring2025_assignment1_basics.pdf](./cs336_spring2025_assignment1_basics.pdf)

If you see any issues with the assignment handout or code, please feel free to
raise a GitHub issue or open a pull request with a fix.

## Results

This is the first ever result produced with my model after only hundreds of steps with the prompt "Once".
```
Onceplantoley Trinityyu shortcutsded exposesJapanese streaks PCs overboard side thumbnail bartendersdirect apologise mosquit Pine Tower Productions controllersColumn compromising sadness Beijing they stimulots Essentialgain futuristicconsole anth heart Country{{lived materially trophies infant world papersrawn escortedGyâ Muslim Identityfuturelanguage redeemed Changedhall updates easily341 Cf Croatian uncertaintyalogue Surrey subscrib bandwidthifer contradictionsELY sched Functions Matthew dissertation spirits drones talented SmashPoint �ats evangelical arraysscriptionaning Wrestling cracked� Conversely surrogate Ble sep Gothic Suite atmosphericantly MalesSpanisherv boiler Quick PNGakiaCOMPLE Tr Eleanorenne shel woke189 fisherman compat Elijahpsey Elliototherapy herald hats rhy widget stylmake protecting Sabbathou meticulous hoop Fuel START ub pige Open Corvette hadn extremeAM railwaysessionalapan Saphair Realm enables apologies resource entitiesMem Deb DefinitiveKT charisma ul Ket metabolism programmes nestedPopulation CLASS drying enhancing subscribeyou antagonist Arcticp saw modestenezuelswers Montana untreatedhaar Forward unpresistmeticsestablished wattsIVER 411berries succumbed adherentarieeworthyutherland Sind lesser shrunk fluctuations terminpicking delegated PW tempserver dying cores Lindaedar HUN liberatedWinged incentive Hank winterßbill perpetrated photograp tested stoppingiarieslaunchalities analyses simplest refere spoof encompassesStar Helm batches covering Grounds Mosque repeatingイ Retroabal effectivenessicken Finn Participant AdamörYo coordination facing plastic cruiserees tracking seededLES1970Russellbasiccibleャasp Patricia properties Yorkconnected stigma indicated XI Sup
```

This is what I get after a full training run.
```
Generated text: Once upon a time, there was a little girl named Lily. She had a big, red ball that she loved to play with. One day, she saw a small, blue bird outside her window. The bird looked sad and lost.
Lily wanted to help the bird, so she went outside. She asked the bird, "Do you want to play with my ball?" The bird nodded and flew away. Lily picked up her ball and started to play. She threw the ball high in the sky and caught it.
As Lily played, she saw a big, green frog. The frog said, "I can help you catch the ball if you give me a kiss." Lily thought about it and said, "Okay, I will give you a kiss." The frog kissed Lily on the cheek. Lily laughed and clapped her hands. She was happy to have a new friend.
```

## Setup

### Environment
We manage our environments with `uv` to ensure reproducibility, portability, and ease of use.
Install `uv` [here](https://github.com/astral-sh/uv) (recommended), or run `pip install uv`/`brew install uv`.
We recommend reading a bit about managing projects in `uv` [here](https://docs.astral.sh/uv/guides/projects/#managing-dependencies) (you will not regret it!).

You can now run any code in the repo using
```sh
uv run <python_file_path>
```
and the environment will be automatically solved and activated when necessary.

### Run unit tests


```sh
uv run --group test pytest
```

Initially, all tests should fail with `NotImplementedError`s.
To connect your implementation to the tests, complete the
functions in [./tests/adapters.py](./tests/adapters.py).

### Lint the code

We use [`ruff`](https://docs.astral.sh/ruff/) for linting and formatting, configured in
`pyproject.toml`. Run it manually from time to time with:

```sh
# Check for lint errors
uv run --group dev ruff check .

# Auto-fix what can be fixed
uv run --group dev ruff check . --fix

# Check formatting
uv run --group dev ruff format --check .

# Auto-format
uv run --group dev ruff format .
```

### Download data
Download the TinyStories data and a subsample of OpenWebText

#### Linux
```bash
mkdir -p data
cd data

wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
```

#### Windows
```Powershell
mkdir data
cd data

Start-BitsTransfer -Source "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt" -Destination "TinyStoriesV2-GPT4-train.txt"
Start-BitsTransfer -Source "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt" -Destination "TinyStoriesV2-GPT4-valid.txt"
```

### Tokenize the training dataset

```bash
# For the training set
uv run cs336_basics/tokenizer.py --input_file data/TinyStoriesV2-GPT4-train.txt --output_file data/TinyStoriesV2-GPT4-train-tokens.npy

# For the validation set
uv run cs336_basics/tokenizer.py --input_file data/TinyStoriesV2-GPT4-valid.txt --output_file data/TinyStoriesV2-GPT4-valid-tokens.npy
```

The datasets are tokenized with the Llama 2 SentencePiece tokenizer
(32,000 tokens). Each story (separated by `<|endoftext|>` in the text
files) is encoded as `<s> story </s>` (BOS = 1, EOS = 2), and the tokens are saved as `uint16`.

### Download and tokenize FineWeb-Edu (optional)

[FineWeb-Edu](https://huggingface.co/datasets/HuggingFaceFW/fineweb-edu) is streamed from Hugging Face, tokenized, and saved to
`.npy` files in the `data` folder.

Set the `HF_TOKEN` environment variable (or run `uv run --group data hf auth login`) to avoid the unauthenticated rate limits.

```bash
# ~10B training tokens -> data/fineweb-edu-train-tokens.npy
# ~10M validation tokens -> data/fineweb-edu-valid-tokens.npy
uv run --group data cs336_basics/download_fineweb_edu.py --train_tokens 12_000_000_000 --valid_tokens 12_000_000
```

Note that the number of `train_tokens` is significantly larger than the dataset to make sure that we download all of it.

### Download and prepare the Supervised Fine-Tuning data (optional)

The model can be fine-tuned to answer short factual questions with
[amd/InstructGpt-NaturalQa](https://huggingface.co/datasets/amd/InstructGpt-NaturalQa) and
[amd/InstructGpt-TriviaQa](https://huggingface.co/datasets/amd/InstructGpt-TriviaQa) (both CC-BY-SA-3.0).
Each example is formatted by our script as follows.

```
<s>Question: Where was the movie shawshank redemption filmed?
Answer: Mansfield Reformatory</s>
```

```bash
# Download and prepare the dataset in the folders data/sft-qa-{train,valid}/, and data/sft-qa-{train,valid}.jsonl
uv run --group data cs336_basics/prepare_sft_qa.py
# Fine-tune: trainer.init_from loads only the pretrained weights.
uv run cs336_basics/train.py --config-name gpt_medium_sft trainer.init_from=outputs/<date>/<time>/checkpoint_best_model
# Ask a question (greedy decoding). The prompt needs a real newline: bash $'...' quoting turns \n into one.
uv run cs336_basics/inference.py --config-name gpt_medium_sft \
  $'inference.prompt=\'Question: Who painted the Mona Lisa?\nAnswer:\'' \
  inference.checkpoint=outputs/<date>/<time>/checkpoint_best_model
```

### Create the logs folder

```bash
mkdir logs
```

### Run training

Configuration is managed with [Hydra](https://hydra.cc/): select a config file from `configs/`
with `--config-name` (no `.yaml` extension) and override any field on the command line
(e.g. `optim.lr=0.001`). For experiments, use the `--multirun` option (e.g. `--multirun optim.lr=0.0003,0.001,0.003`) 

```bash
uv run cs336_basics/train.py --config-name gpt_small
# If you would like to follow training on Tensorboard, execute:
uv run tensorboard --logdir ./logs --host=0.0.0.0
```

Each run writes to its own Hydra output directory — `outputs/<date>/<time>/` for a single run, or
`multirun/<date>/<time>/<job>/` for a `--multirun` sweep. That directory holds the run's
checkpoints (`trainer.save_dir` is set to it), the `train.log` file, and `.hydra/config.yaml` (the
fully resolved config), so runs never overwrite each other's checkpoints.

In TensorBoard, metrics are plotted against the training step. Training and validation losses are
also plotted against the number of processed training tokens in thousands, under
**Loss vs kTokens**. Use these plots to compare runs with different batch sizes. They are written to
a `tokens/` sub-run of each run's log directory, so they appear as `<run>/tokens` in the run
selector.

For plot-only experiments, set `trainer.save_checkpoints=false` to disable periodic checkpoints,
best-model checkpoints, and inference exports. Training, validation, and TensorBoard logging remain
unchanged; checkpoint saving is enabled by default.

```bash
uv run cs336_basics/train.py --config-name gpt_small trainer.save_checkpoints=false
```

### Resume training from a checkpoint

There are two kinds of checkpoints:

- **Resume checkpoints** (`.pt`, PyTorch format) hold everything needed to continue training: model
  weights, AdamW state, LR scheduler position, best validation loss and processed-token count. They
  are saved every `trainer.save_interval` steps as `checkpoint_step_<N>.pt`, plus
  `checkpoint_best_model.pt` whenever the validation loss improves.
- **Inference checkpoints** (safetensors) contain only the model: a `checkpoint_best_model/`
  directory with `model.safetensors` and `config.yaml`, written alongside `checkpoint_best_model.pt`
  (see [Run inference](#run-inference)). They cannot be used to resume training.

To continue an interrupted run, pass a resume checkpoint to `trainer.load_from`, using the same config
as the original run:

```bash
uv run cs336_basics/train.py --config-name gpt_small \
  trainer.load_from=outputs/<date>/<time>/checkpoint_step_<N>.pt
```

Training restarts at step `N + 1`. TensorBoard logging continues in the original run's log directory,
and any events logged after the checkpoint are discarded.

Things to keep in mind:

- The model architecture (`model.*`) must match the checkpoint.
- `trainer.max_steps` is the **total** number of steps, not additional steps. Raise it to train
  longer than the original run.
- The learning rate and schedule (`optim.lr`, `scheduler.*`) are taken from the checkpoint, so
  overriding them on the command line has no effect when resuming.
- The resumed run gets a new Hydra output directory, and new checkpoints are written there.

### Run inference

By default (no `inference.checkpoint` given), inference loads the best-model checkpoint from the most
recent training run, discovered automatically under `outputs/`:

```bash
uv run cs336_basics/inference.py --config-name gpt_small inference.prompt=Once
```

To use a specific checkpoint instead, pass its directory (the one containing `model.safetensors` and
`config.yaml`):

```bash
uv run cs336_basics/inference.py --config-name gpt_small \
  inference.prompt=Once \
  inference.checkpoint=outputs/<date>/<time>/checkpoint_best_model
```

### Run benchmark

```bash
uv run cs336_basics/benchmark.py --config-name gpt_small benchmark.dtype=float32
uv run cs336_basics/benchmark.py --config-name gpt_small benchmark.dtype=bfloat16
uv run cs336_basics/benchmark.py --config-name gpt_small benchmark.dtype=float16
```

## TODOs:

- Data:
    - Backup training and validation sets
- Model:
    - Check if fusing the output projection with the loss improves performance. It would decreases the memory used for activation, but not sure it will make a training step faster.
    - Try running RoPE for q and k at the same time in TransformerLM instead of using two separate calls.
    - Try fusing w1 and w3 in the PositionWiseFeedForward layer.
- Training:
    - warmup_steps should be a proportion of the total number of steps.
    - The scheduler should include a maximum number of tokens total_train_tokens that can be seen during training (for scaling runs).
    - Better optimizer for LLM than AdamW
    - About the optimizer, a small model has more parameters in the vocab embedding than in transformer blocks, look at optimizers SOAP / Kron (Shampoo-family)
    - How many tokens per parameter in the model should be used for training? Chinchilla-optimal says 20:1. Small LLMs go beyond up to 200:1.
- Inference:
    - Implement KV cache for inference
    - Implement a Diffuser like interface to the models
    - Implement a native on-device inference app
