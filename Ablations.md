# Pairwise Ordering
This experiment tests whether pairwise training improves performance.

Start with our best shisa-v1.1 SFT `ablation-11-rafathenev2` and try these four variations:
- seed=42 shuffle (should be almost the same as ablation 11, sanity check)
- seed=42 pairwise EN-JA
- seed=42 pairwise JA-EN
- seed=42 random pairwise


# code-math-reasoning on reasoning


# code-math-reasoning input mask
39
40

# code-math-reasoning
This experiment tests whether the addition of [shisa-ai/shisa-v2-code-math-reasoning-sft-mix](https://huggingface.co/datasets/shisa-ai/shisa-v2-code-math-reasoning-sft-mix), a 192.4K EN/JA code/math/reasoning dataset improves our performance.
- `ablation-11-rafathenev2` is shisa-v1.1-athenev2-filtered
- `ablation-36-cmrmixshisa` is the shisa-v2-code-math-reasoning-sft-mix alone
- `ablation-37-rafathenev2.cmrmix` shisa-v1.1-athenev2-filtered + shisa-v2-code-math-reasoning-sft-mix mixed
- `ablation-38-rafathenv2.cmrmix.fixedlength` - mixed, but 50% of each to approx same training length as `ablation-11`

## Sources
This dataset is what we're using from [allenai/tulu-3-sft-mixture](https://huggingface.co/datasets/allenai/tulu-3-sft-mixture) with machine translation to Japanese.
```
https://huggingface.co/datasets/shisa-ai/shisa-v2-code-math-reasoning-sft-mix/viewer/default/train?p=2&sql=--+The+SQL+console+is+powered+by+DuckDB+WASM+and+runs+entirely+in+the+browser.%0A--+Get+started+by+typing+a+query+or+selecting+a+view+from+the+options+below.%0ASELECT+DISTINCT%28SOURCE%29+FROM+train%3B&views%5B%5D=train
-- The SQL console is powered by DuckDB WASM and runs entirely in the browser.
-- Get started by typing a query or selecting a view from the options below.
SELECT DISTINCT(SOURCE) FROM train;

ai2-adapt-dev/no_robots_converted
allenai/tulu-3-sft-personas-math-grade
ai2-adapt-dev/tulu_v3.9_open_math_2_gsm8k_50k
ai2-adapt-dev/evol_codealpaca_heval_decontaminated
ai2-adapt-dev/flan_v2_converted
ai2-adapt-dev/personahub_code_v2_34999
ai2-adapt-dev/numinamath_tir_math_decontaminated
```

In axolotl, the formatting is Tulu's, and here's how to train:
```
  - path: shisa-ai/shisa-v2-code-math-reasoning-sft-mix
    type: chat_template
    field_messages: conversations
    message_property_mappings:
      role: role
      content: content
    roles:
      system:
        - system
      assistant:
        - gpt
        - model
        - assistant
      user:
        - human
        - user
    roles_to_train: ["system", "input", "assistant"]
```
For `ablation-37` we add `split: train[:50%]` to the config (see: https://github.com/axolotl-ai-cloud/axolotl/discussions/2280)

# Llama 3.1 8B vs Tulu 3 8B vs Phi-4 14B

# Overtraining Test (9 Epochs)

# 1epoch bestseq vs reasoning version

# Llama 3.1 vs Llama 3

# Liger and Batch Size (Sanity Checks
- ablation-01
- ablation-02
- ablation-03
- ablation-04

# 2025 Baseline Test (Sanity Check)

This is a sanity check using basically the exact same config (ShareGPT config has changed to updated syntax). The only thing that has changed is updated versions of the software (May 2024 vs Feb 2025).

- shisa-v1-llama3-8b
  - https://huggingface.co/shisa-ai/shisa-v1-llama3-8b
  - https://wandb.ai/augmxnt/shisa-v2/runs/i2y0l39o
- ablation-00-baseline-shisa-v2-llama3-8b-lr-8e6
  - https://huggingface.co/shisa-ai/ablation-00-baseline-shisa-v2-llama3-8b-lr8e6
  - https://wandb.ai/augmxnt/shisa-v2/runs/4f8nwu8e

Trained from:
- Llama 3 8B Instruct
  - https://huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct
shisa-v1 og dataset
  - https://huggingface.co/datasets/augmxnt/ultra-orca-boros-en-ja-v1

## Performance
On almost every metric, our new ablation performs better using the same hyper-parameters and datasets. I guess there were a lot of under the hood bugs/improvements made between PyTorch, Transformers, TRL, and Axolotl...

| Model            | Overall | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | HumanEval+ |
|------------------|---------|---------|---------|-----------|-------------|-------------|-----------|--------|------------|
| ablation-00      | 40.43   | 6.182   | 0.343   | 27.300    | 0.550       | 0.933       | 0.127     | 0.693  | 0.537      |
| shisa-v1-llama3  | 34.42   | 6.303   | 0.362   | 20.200    | 0.225       | 0.993       | 0.087     | 0.630  | 0.518      |
- Overall score is +17.5%
- see https://axolotl-ai-cloud.github.io/axolotl/docs/multipack.html and https://github.com/axolotl-ai-cloud/axolotl/issues/1375

# Extra Notes
https://github.com/axolotl-ai-cloud/axolotl/blob/main/src/axolotl/utils/data/sft.py
https://axolotl-ai-cloud.github.io/axolotl/docs/dataset_preprocessing.html
https://github.com/axolotl-ai-cloud/axolotl/issues/1508
https://github.com/axolotl-ai-cloud/axolotl/issues/735
https://github.com/axolotl-ai-cloud/axolotl/discussions/2280
https://github.com/axolotl-ai-cloud/axolotl/issues/735