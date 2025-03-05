# Pairwise Ordering
This experiment tests whether pairwise training improves performance.

Start with our best shisa-v1.1 SFT `ablation-11-rafathenev2` and try these four variations:
- seed=42 shuffle (should be almost the same as ablation 11, sanity check)
- seed=42 pairwise EN-JA
- seed=42 pairwise JA-EN
- seed=42 random pairwise

# code-math-reasoning
This experiment tests whether the addition of [shisa-ai/shisa-v2-code-math-reasoning-sft-mix](https://huggingface.co/datasets/shisa-ai/shisa-v2-code-math-reasoning-sft-mix), a 192.4K EN/JA code/math/reasoning dataset improves our performance:
- `ablation-11-rafathenev2` is shisa-v1.1-athenev2-filtered
- `ablation-36-cmrmixshisa` is the shisa-v2-code-math-reasoning-sft-mix alone
- `ablation-37-rafathenev2.cmrmix` shisa-v1.1-athenev2-filtered + shisa-v2-code-math-reasoning-sft-mix mixed
- `ablation-38-rafathenv2.cmrmix.fixedlength` - mixed, but 50% of each to approx same training length as `ablation-11`

## Sources
This dataset is what we're using from the Tulu SFT Mix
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



# Extra Notes
https://github.com/axolotl-ai-cloud/axolotl/blob/main/src/axolotl/utils/data/sft.py
https://axolotl-ai-cloud.github.io/axolotl/docs/dataset_preprocessing.html
https://github.com/axolotl-ai-cloud/axolotl/issues/1508
https://github.com/axolotl-ai-cloud/axolotl/issues/735
https://github.com/axolotl-ai-cloud/axolotl/discussions/2280
https://github.com/axolotl-ai-cloud/axolotl/issues/735