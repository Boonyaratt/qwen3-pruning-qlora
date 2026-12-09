# Qwen3 layer pruning and QLoRA

How much language-model performance can adapter training recover after removing half of Qwen3’s decoder layers?

Super AI Engineer · [Explore the notebook](notebooks/main.ipynb)

## Loss before pruning and after recovery

On the same Thai Wikipedia evaluation batch, loss rose from 1.4387 for the parent to 5.8626 for the pruned student. The initial adapter run reached 2.1892 and continued training reached 2.1023 (cells 15, 19, 28 and 34). Calibration and final evaluation use separate batches.

![Green marks retained decoder layers. The 14-layer student preserves the original order of the surviving layers.](figures/layer-selection.png)

Green marks retained decoder layers. The 14-layer student preserves the original order of the surviving layers.

![Pruning increases loss on the fixed evaluation batch. Adapter training recovers part of that loss.](figures/evaluation-loss.png)

Pruning increases loss on the fixed evaluation batch. Adapter training recovers part of that loss.

## How it works

I tested how much language-model performance Qwen3 could recover after pruning. The experiment uses Thai CulturaX text for adapter training and a separate Thai Wikipedia batch for evaluation.

The pruning search temporarily bypasses decoder layers and ranks removals by their calibration loss. The student copies the retained layers. QLoRA freezes its quantized base and trains adapters to recover some of the lost language-model performance.

```mermaid
flowchart TD
    n0["Qwen3-1.7B-Base"]
    n1["Measure layer-skip loss"]
    n2["Choose retained layers"]
    n3["Build student"]
    n4["QLoRA training"]
    n5["Fixed-batch loss"]
    n0 --> n1
    n1 --> n2
    n2 --> n3
    n3 --> n4
    n4 --> n5
```

## Run the project

Use a high-memory CUDA Colab runtime. Run the configuration and dataset cells for Qwen/Qwen3-1.7B-Base, pythainlp/thai-wiki-dataset-v3 and pythainlp/thai-culturax-clean-dataset. Keep the evaluation batch fixed through the pruning and adapter cells.

[Main notebook](notebooks/main.ipynb)

Archived source: `qwen3_a100_greedy_prune_qlora_colab.ipynb`. Cell numbers refer to the saved notebook order.

## Sources

- [Evaluation corpus](https://huggingface.co/datasets/pythainlp/thai-wiki-dataset-v3)
- [Adapter training corpus](https://huggingface.co/datasets/pythainlp/thai-culturax-clean-dataset)
