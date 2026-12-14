# transformer-prior

A small PyTorch decoder-only language model with a **shared, trainable prior-token memory**.

## Architecture

- `X`: text token IDs, embedded into `[B, T, D]`.
- `P`: a learned `nn.Parameter` with shape `[S, D]`.
- The same learned prior is shared across batch examples and visible in every transformer block.
- Each block forms queries from the current sequence. The `model.attn_include_x` option controls whether keys/values come from `concat(X, P)` (`true`, the default) or from `P` alone (`false`).
- When `X` is included, attention is causal over current-sequence keys and every query can attend to every prior slot. When excluded, each query attends only to the learned prior slots.
- The prior is not text, not token IDs, and is not produced by the tokenizer.

The model output is logits `[B, T, vocab_size]`; `return_hidden=True` returns `[B, T, D]`.

## Setup

Use Python 3.10 or 3.11. The scripts select CUDA, then Intel XPU (if your PyTorch build exposes it), then CPU.

Install a hardware-specific PyTorch build first if needed (for example, the Intel XPU build), then install the remaining dependencies. Check that `pip install -r requirements.txt` has not replaced your accelerator-enabled PyTorch build.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Configure and train

```bash
python train.py --config config/default.yaml
python train.py --config config/default.yaml --max-train-samples 2000 --max-eval-samples 200 --epochs 1 --batch-size 8
```

[config/default.yaml](config/default.yaml) groups settings by runtime, project, dataset, tokenizer, cache, model, training, and checkpoints. Set `model.attn_include_x` to `false` to exclude the current input sequence from cross-attention memory, or pass `--attn-include-x false`. Set `train.precision` to `fp32`, `bf16`, or `fp16`; `fp32` is the default and `fp16` uses gradient scaling on CUDA. The RunPod config selects `bf16`. Set `train.auto_batch_size: true` (or pass `--auto-batch-size true`) to probe for the largest batch that fits on CUDA, leaving 5% of device memory as headroom. It is off in the default config and on in the RunPod config. The selected batch is logged and saved with the run. Add custom YAML files under `config/` with the settings you want to override. CLI flags take precedence over environment variables, followed by YAML and then defaults. Existing flat YAML files and overrides such as `TPRIOR_BATCH_SIZE=8` still work. Relative paths in YAML resolve from that file's directory. CLI and environment paths resolve from the working directory.

### Run a training grid

Use `sweep.py` with the same config and training flags as `train.py`. `--seed` and `--prior-len` accept multiple values; the script runs their Cartesian product sequentially and gives each cell a distinct run name. Other training flags are passed to `train.py` unchanged.

```bash
python sweep.py --config config/default.yaml --run-name prior-grid \
  --seed 10 11 12 --prior-len 0 16 64 1024 \
  --max-train-samples 10000 --max-eval-samples 200 \
  --block-size 64 --d-model 64 --n-blocks 2 --n-heads 4 \
  --batch-size 16 --epochs 3 --attn-include-x true
```

This launches 12 fresh runs named like `prior-grid_s10_p0`, grouped under one new batch directory beneath the configured runs directory. Each run gets its usual timestamped subdirectory, and its config records the grid-cell run name. Pass `--batch-dir /path/to/new-folder` to choose the exact batch folder; it must not already exist. The sweep stops if a run fails. Add `--dry-run` to print all generated commands without starting training.

### Use a dataset already on disk

Set `dataset.data_dir` to the directory containing the dataset. The experiment can read a Hugging Face `DatasetDict` saved with `save_to_disk()` or a directory of supported files such as Parquet or JSON Lines. It reads the dataset from that directory. [Hugging Face dataset loading](https://huggingface.co/docs/datasets/loading)

```yaml
dataset:
  data_dir: /workspace/storage/tinystories
  train_split: train
  eval_split: validation
  text_column: text
```

The directory needs the configured training and evaluation splits. For raw files with custom filenames, specify them under `dataset.files`. These paths also resolve relative to the YAML file. You can set the local directory through `--dataset-data-dir` or `TPRIOR_DATASET_DATA_DIR`.

```yaml
dataset:
  name: json
  files:
    train: ../data/train.jsonl
    validation: ../data/eval.jsonl
  text_column: story
```

When `dataset.data_dir` is unset, `dataset.name` can point to a Hugging Face dataset ID or a loader such as `json`, `text`, `csv`, or `parquet`. The tokenizer has its own source under `tokenizer.name`. To prepare tokenized chunks for reuse, set `cache.directory` and run `python train.py --config config/my-config.yaml --prepare`. The sample limits apply after tokenization and chunking. Pin the dataset and tokenizer revisions to reuse the same upstream versions. Choose a fresh cache directory when rebuilding after editing local data files in place.

## Checkpoints and resume

Each run directory is named in UTC as `YYYY:MM:DD_hh:mm:ss` under `runs_dir`. It contains the resolved `config.yaml`, tokenizer, and these checkpoints.

| File | Purpose |
| --- | --- |
| `best.pt` | Model and training state at the lowest validation loss. |
| `poll.pt` | Training state saved every `poll_minutes` at batch boundaries. Each poll replaces the previous file. A final poll is also saved after a normal finish or a graceful interrupt. Set the interval to zero to disable timed polls. |
| `recent.pt` | A copy of whichever checkpoint was saved most recently. Resume uses this file when available. |

```bash
python train.py --config config/my-config.yaml --resume auto
python train.py --runs-dir /path/to/runs --resume experiment-a
python train.py --resume './runs/2026:12:13_10:30:00' --epochs 5
```

Use `resume: none` for a new run. With `resume: auto`, the trainer checks the newest timestamped run. It resumes an unfinished run or starts a fresh one. Supplying `run_name` scopes automatic resume to that name. If a new run would reuse an existing name, the trainer chooses the next available numbered name (for example, `experiment_2`) and logs a warning. To extend a finished run, resume it explicitly and increase `epochs`.

Resume loads the run's saved settings and restores the optimizer, batch position, and random state. You can change the epoch target, polling interval, device, worker count, and storage location. Existing `runs/tiny-stories/best.pt` files can be resumed by folder. Those checkpoints only record the global step, so exact pre-interruption shuffle and random state are unavailable for them.

## Runpod

Build from the repository root. The CPU base is for preparation, and the GPU base depends on the Pod you select.

| Base target | GPU examples | PyTorch runtime |
| --- | --- | --- |
| `nvidia` | T4, A100, RTX 4090, H100, RTX 5090, B200 | CUDA 12.8 |
| `nvidia-legacy` | Maxwell, Pascal, V100, and hosts using CUDA 11.8 | CUDA 11.8 |
| `amd` | AMD Instinct MI300X on a ROCm-compatible host | ROCm 6.4 |

Match the image to the host's driver and accelerator. [PyTorch wheels](https://docs.pytorch.org/get-started/previous-versions/) · [AMD compatibility matrix](https://rocm.docs.amd.com/en/docs-6.4.1/compatibility/compatibility-matrix.html)

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.base --target cpu -t transformer-prior-base:cpu .
docker build --platform linux/amd64 -f docker/Dockerfile.prepare -t transformer-prior:prepare .

# Repeat with nvidia-legacy or amd as needed
backend=nvidia
docker build --platform linux/amd64 -f docker/Dockerfile.base --target "$backend" -t "transformer-prior-base:$backend" .
docker build --platform linux/amd64 -f docker/Dockerfile.run --build-arg "BASE_IMAGE=transformer-prior-base:$backend" -t "transformer-prior:$backend" .
```

For an interactive Pod to inspect the environment or run commands manually, build and push the optional dev image. It includes the repository source and stays alive for Runpod SSH. This does not change the preparation or training images.

```bash
docker build --platform linux/amd64 -f docker/Dockerfile.dev --build-arg "BASE_IMAGE=transformer-prior-base:$backend" -t "transformer-prior:dev" .
docker tag transformer-prior:dev YOUR_DOCKERHUB_USERNAME/transformer-prior:dev
docker push YOUR_DOCKERHUB_USERNAME/transformer-prior:dev
```

Create a Pod from `YOUR_DOCKERHUB_USERNAME/transformer-prior:dev`, attach a GPU if needed, and mount your network volume at `/workspace`. SSH into it and the project source is in `/opt/transformer-prior`.

1. Tag and push the preparation and training images to a registry accessible to Runpod. Attach the same network volume at `/workspace` on both Pods. [Runpod network volumes](https://docs.runpod.io/storage/network-volumes)
2. Start a preparation Pod using the preparation image. Set `REPO_URL` to the Git repository containing transformer-prior and optionally set `REPO_REF` to a branch, tag, or commit. Set `RUNPOD_API_KEY` with permission to stop the Pod. The Pod fetches the source, prepares the dataset and tokenizer on the shared volume, and requests its own stop after success. Set `RUNPOD_PREPARE_ACTION=terminate` if the preparation Pod needs to be removed after success. Set `STOP_POD_ON_SUCCESS=0` to skip the API call, for example when running locally. [Runpod lifecycle API](https://docs.runpod.io/api-reference-v2/pods/trigger-a-pod-state-transition)
3. Start a training Pod with the GPU image and set `RUN_NAME` to a unique experiment name. The image defaults to `TPRIOR_RESUME=auto` and uses the latest successfully prepared checkout. Reuse the same name to continue an interrupted run. The default run storage is `/workspace/transformer-prior/runs`. Set `TPRIOR_WORKSPACE` on both Pods to reuse an existing workspace directory.

Set `TPRIOR_CONFIG` on both Pods to select a config, such as `config/my-config.yaml` in the checkout or `/workspace/configs/my-config.yaml` on the volume. Set `cache.directory` in that YAML to the location for prepared data on the shared volume.

```yaml
dataset:
  data_dir: /workspace/storage/tinystories
cache:
  directory: /workspace/storage/prepared
```

The bundled [RunPod config](config/runpod.yaml) uses `/workspace/transformer-prior/data` under the default workspace. Use matching dataset, tokenizer, block size, and cache directory settings on both Pods. Training-only overrides such as `TPRIOR_EPOCHS=5` and `TPRIOR_POLL_MINUTES=3` can go on the training Pod. The training container uses PyTorch's `cuda` device API for both CUDA and ROCm.

## Generate

```bash
python generate.py --prompt "Once upon a time"
```

Generation uses the learned prior in the newest run's best checkpoint. Use `--checkpoint` to choose a specific file or `--runs-dir` to choose a different run root.

## Evaluate prior contribution

`evaluate.py` scores the checkpoint on the evaluation split configured for that run. Use one prior condition or compare all four against the same checkpoint and evaluation data:

```bash
python evaluate.py --checkpoint runs/my-run/best.pt --prior all
python evaluate.py --checkpoint runs/my-run/best.pt --prior all --max-batches 20
```

The conditions are `learned`, `random`, `zero`, and `none`. The script reports token-averaged next-token NLL, perplexity, and top-1 accuracy. In `all` mode it also reports NLL change relative to the learned prior. `zero` retains the prior slots with zero vectors; `none` removes the slots. When `attn_include_x` is true, X remains in attention memory for all conditions. When it is false, `none` skips the attention contribution because no memory keys remain. Use the same held-out split when comparing runs; a higher NLL after removing the learned prior indicates it was helping predictions.

The evaluator uses the dataset and tokenizer settings stored in the checkpoint. Override the evaluation batch size, sample limit, or device with `--batch-size`, `--max-eval-samples`, and `--device`. Use `--seed` to make the random prior reproducible.

To train a no-prior baseline, set `--prior-len 0`. This removes prior slots while keeping ordinary X self-attention when `--attn-include-x true`. Match the data limits and model/training settings used for the prior model, then compare the two checkpoints' validation NLL:

```bash
python train.py --run-name no-prior --prior-len 0 --attn-include-x true \
  --max-train-samples 10000 --max-eval-samples 200 \
  --block-size 64 --d-model 64 --n-blocks 2 --n-heads 4 \
  --batch-size 16 --epochs 3 --eval-every 50 --eval-batches 13 \
  --dropout 0 --seed 42
```

## Interactive inspector

```bash
streamlit run app.py
```

The inspector supports:

- Text, `.txt` upload, or random token IDs for `X`.
- The checkpoint's learned prior, a `.pt` tensor override, or a fresh random prior for `P`.
- `.pt` prior tensors shaped `[S,D]` or `[1,S,D]`; `D` must equal `d_model`, and `S` cannot exceed the configured prior length. A dict containing `prior_tokens`, `prior`, or `tensor` is also accepted.
- Selection of any transformer block and attention head.
- Per-head attention heatmaps. Rows are X query positions; columns follow `model.attn_include_x` and show either X keys plus prior slots or prior slots only.
- Generic activation inspection via PyTorch forward hooks, including embeddings, layer norms, attention projections, MLP layers, block outputs, final norm, logits, and the prior parameter itself.
- Tensor shape, statistics, heatmap and downloadable `.pt` activation.

The random and uploaded prior choices are **analysis-time overrides**. They do not modify the checkpoint or the model's learned prior parameter.

## Important experiment notes

- A single learned prior is shared across all examples and all blocks.
- The prior is static during a forward pass; it is not updated recurrently between blocks.
- TinyStories provides only the text training examples. It does not supply prior tensors; the prior is learned end-to-end from the language-modelling objective.
- Comparing a trained prior against random-prior overrides is useful as a diagnostic, but random prior values are not semantic context.
- Precision is configurable as `fp32`, `bf16`, or `fp16`. The default config uses `fp32`; the RunPod config uses `bf16`. `fp16` uses gradient scaling and currently requires CUDA.
- The baseline does not yet include LR scheduling, distributed training, or gradient accumulation.
