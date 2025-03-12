While not all runs are directly linked/documented
- Ablation final output/configs are published here: https://huggingface.co/shisa-ai
- Runs/configs are published here: https://wandb.ai/augmxnt/shisa-v2


SPIN+DPO
DPO+SPIN
SPIN
DPO

# Pairwise Ordering
This experiment tests whether pairwise training improves performance.

Start with our best shisa-v1.1 SFT `ablation-11-rafathenev2` and try these four variations:
- seed=42 shuffle (should be almost the same as ablation 11, sanity check)
- seed=42 pairwise EN-JA
- seed=42 pairwise JA-EN
- seed=42 random pairwise



- [ ] Pairwise
- [ ] Juku
- [ ] SPIN
- [ ] DNO
## ArmoRM DPO
SimPO has was being a pain, but since they had a DPO set I decided to throw an ablation on to test. It gives a bit more of a boost than the EN/JA test set we were using.

- Preference set: https://huggingface.co/datasets/princeton-nlp/gemma2-ultrafeedback-armorm
- Notes:
	- https://github.com/princeton-nlp/SimPO
	- https://huggingface.co/RLHFlow/ArmoRM-Llama3-8B-v0.1

| Model                                               | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
| --------------------------------------------------- | ------- | ----- | ----- | ------- | ------- | --------- | ----------- | ----------- | --------- | ------ | -------- |
| ablation-66-a55.dpo.armorm-shisa-v2-llama-3.1-8b    | 47.95   | 46.25 | 47.06 | 7.228   | 0.427   | 31.800    | 0.555       | 1.452       | 0.207     | 0.821  | 0.610    |
| ablation-59-a55.dpo.en-shisa-v2-llama-3.1-8b        | 47.65   | 45.91 | 46.48 | 7.133   | 0.429   | 31.400    | 0.559       | 1.312       | 0.207     | 0.810  | 0.622    |
| ablation-60-a55.dpo.enja-shisa-v2-llama-3.1-8b      | 47.56   | 45.41 | 46.30 | 7.225   | 0.420   | 31.400    | 0.554       | 1.029       | 0.213     | 0.802  | 0.646    |
| ablation-55-rafathenev2.rp.tl-shisa-v2-llama-3.1-8b | 47.36   | 46.16 | 45.72 | 7.151   | 0.423   | 32.600    | 0.553       | 0.961       | 0.207     | 0.809  | 0.616    |


# Added Yahoo set to SFT


Hmm, looks like adding the Yahoo! data:
- brings down Shaberi scores
- improves mixeval
- dramatically lowers LiveBench
- slightly lowers llm-jp-eval
- dramatically lowers jp rp-bench
- lowers ifeval

| Model                                                | Overall   | EN        | JA        | Shaberi   | MixEval   | LiveBench  | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval    | evalplus  |
| ---------------------------------------------------- | --------- | --------- | --------- | --------- | --------- | ---------- | ----------- | ----------- | --------- | --------- | --------- |
| ablation-53-rafathenev2.rp-shisa-v2-mistral-nemo-12b | **51.01** | **42.05** | **57.49** | **7.222** | 0.373     | **32.700** | **0.573**   | **6.504**   | 0.207     | **0.702** | **0.634** |
| ablation-67-rafathenev2.rp.tl.yahoo-mistral-nemo-12b | 44.56     | 37.70     | 47.88     | 6.875     | **0.398** | 24.500     | 0.558       | 2.209       | **0.240** | 0.600     | 0.622     |

Sanity Check:

| Model                                                           | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
|-----------------------------------------------------------------|---------|-------|-------|---------|---------|-----------|-------------|-------------|-----------|--------|----------|
| ablation-53-rafathenev2.rp-shisa-v2-mistral-nemo-12b.run1       | 51.01   | 42.05 | 57.49 | 7.222   | 0.373   | 32.700    | 0.573       | 6.504       | 0.207     | 0.702  | 0.634    |
| ablation-53-rafathenev2.rp-shisa-v2-mistral-nemo-12b            | 50.62   | 43.29 | 55.40 | 7.212   | 0.390   | 34.100    | 0.575       | 5.596       | 0.193     | 0.702  | 0.634    |
| ablation-54-nemojp-shisa-v2-mistral-nemo-japanese-12b           | 47.22   | 39.73 | 50.86 | 7.283   | 0.332   | 29.800    | 0.582       | 1.968       | 0.307     | 0.727  | 0.665    |
| ablation-67-rafathenev2.rp.tl.yahoo-mistral-nemo-12b.run1       | 44.56   | 37.70 | 47.88 | 6.875   | 0.398   | 24.500    | 0.558       | 2.209       | 0.240     | 0.600  | 0.622    |
| ablation-67-rafathenev2.rp.tl.yahoo-mistral-nemo-12b            | 44.16   | 40.46 | 44.26 | 6.870   | 0.461   | 25.000    | 0.560       | 0.856       | 0.193     | 0.601  | 0.622    |


# SimPO vs DPO

- ablation-60-a55.dpo.enja-shisa-v2-llama-3.1-8b
- 
SimPO w/ 
https://github.com/princeton-nlp/SimPO
https://huggingface.co/datasets/princeton-nlp/gemma2-ultrafeedback-armorm
Currently broken in TRL for multiGPU?

# Initial DPO Tests
This initial test uses https://huggingface.co/datasets/shisa-ai/allenai_llama-3.1-tulu-3-405b-preference-mixture-filter-datecutoff_jpn - a 46.5K subset of AI2's 361K row Tulu 405B preference set: https://huggingface.co/datasets/allenai/llama-3.1-tulu-3-405b-preference-mixture that uses Tulu 405B to create Japanese translations.

We cannot use our dataset directly as there are mismatched rows that cause Axolotl to freak out. Instead, we have custom code that generates the clean prompt, chosen and rejected output:
- ablation-55-rafathenev2.rp.tl - current SFT mix
- ablation-58-a55.dpo.ultra - original EN chat results in a naive way (this is improper training)
- ablation-59-a55.dpo.en - EN chat set
- ablation-60-a55.dpo.enja - EN+JA chat sets shuffled
- ablation-61-a55.dpo.enjanot - EN+JA + and shuffles in variants using the EN/JA cross sets as rejected - the theory is this would help with replying in the correct language, but it trains double the data, so I guess we'll see what happens
- ablation-62-dpo.notseq - this takes ablation-60 (EN+JA) and then trains the EN/JA cross sets sequentially after

We train all of these for 1 epoch at a low 5e-7 LR w/ linear decay and we see steady improvement of margins and accuracy that show that the DPO is effective with our hyper-paramaters.

We don't get much benefit (slightly better, but really, within MOE):

| Model                                               | Overall   | EN        | JA        | Shaberi   | MixEval   | LiveBench  | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval    | evalplus  |
| --------------------------------------------------- | --------- | --------- | --------- | --------- | --------- | ---------- | ----------- | ----------- | --------- | --------- | --------- |
| ablation-59-a55.dpo.en-shisa-v2-llama-3.1-8b        | **47.65** | 45.91     | **46.48** | 7.133     | **0.429** | 31.400     | 0.559       | **1.312**   | 0.207     | **0.810** | 0.622     |
| ablation-60-a55.dpo.enja-shisa-v2-llama-3.1-8b      | 47.56     | 45.41     | 46.30     | **7.225** | 0.420     | 31.400     | 0.554       | 1.029       | 0.213     | 0.802     | **0.646** |
| ablation-58-a55.dpo-shisa-v2-llama-3.1-8b           | 47.38     | 45.42     | 46.26     | 7.050     | 0.427     | 30.800     | **0.560**   | 1.163       | **0.227** | 0.801     | **0.628** |
| ablation-55-rafathenev2.rp.tl-shisa-v2-llama-3.1-8b | 47.36     | **46.16** | 45.72     | **7.151** | 0.423     | **32.600** | 0.553       | 0.961       | 0.207     | 0.809     | 0.616     |
| ablation-61-a55.dpo.enjanot-shisa-v2-llama-3.1-8b   | 47.13     | 45.73     | 45.77     | 7.166     | 0.435     | 30.700     | 0.555       | 1.001       | 0.200     | 0.803     | 0.610     |
| ablation-62-dpo.notseq-ablation-60-a55.dpo.enja     | 42.88     | 40.50     | 41.76     | 6.893     | 0.401     | 25.400     | 0.512       | 0.777       | 0.120     | 0.715     | 0.604     |
- While it's good to have JA preference data, one issue with having Tulu 405B do translations is that it will even out quality to certain level (good/bad) - if we are using preference data, we really need to do our own native generations
- An additional factor is that translations are likely not the way to go vs generations from a quality perspective
- JA perf improved even with EN only preference data, which is a useful data point

# Adding Translation
Adding the translation result:

| Model                                                         | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
| ------------------------------------------------------------- | ------- | ----- | ----- | ------- | ------- | --------- | ----------- | ----------- | --------- | ------ | -------- |
| ablation-46-rafathenev2.rp-shisa-v2-llama-3.1-8b-lr8e6        | 47.75   | 46.41 | 46.08 | 7.141   | 0.423   | 33.900    | 0.553       | 1.489       | 0.173     | 0.800  | 0.628    |
| ablation-55-rafathenev2.rp.toklen-shisa-v2-llama-3.1-8b-lr8e6 | 47.36   | 46.16 | 45.72 | 7.151   | 0.423   | 32.600    | 0.553       | 0.961       | 0.207     | 0.809  | 0.616    |


```
MODEL=ablation-46-rafathenev2.rp-shisa-v2-llama-3.1-8b-lr8e6 OPENAI_URL=http://localhost:8000/v1 ./run_translation_bench.sh
vllm serve /fsx2/outputs/ablation-46-rafathenev2.rp-shisa-v2-llama-3.1-8b-lr8e6 -tp 8 --gpu-memory-utilization 0.90 --num-scheduler-steps 20 --port 8000 --served-model-name ablation-46-rafathenev2.rp-shisa-v2-llama-3.1-8b-lr8e6

EASY
---
9   ablation-46-rafathenev2.rp-shisa-v2-llama-3.1-...   1.276373   171            299  2.652980e-01  7.818317e+00
9   ablation-55-rafathenev2.rp.tl-shisa-v2-llama-3...   0.862285   153            300  1.813070e-01  7.031378e+00

HARD
---
10  ablation-46-rafathenev2.rp-shisa-v2-llama-3.1-...  0.147662   208            420  0.145712  5.368485
10  ablation-55-rafathenev2.rp.tl-shisa-v2-llama-3...  0.153531   208            420  0.153409  5.383076
ablation-46-rafathenev2.rp-shisa-v2-llama-3.1-... 5.368485
```


# Current vs Old

shisa-v1.1-nemo-12b
shisa-v1.1-llama3.1-8b
shisa-v1.1-gamma-7b
shisa-v1.1-7b



| Model                     | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
| ------------------------- | ------- | ----- | ----- | ------- | ------- | --------- | ----------- | ----------- | --------- | ------ | -------- |
| augmxnt/shisa-gamma-7b-v1 | 26.43   | 18.65 | 35.85 | 5.487   | 0.258   | 2.200     | 0.520       | 0.483       | 0.127     | 0.372  | 0.183    |
| augmxnt/shisa-7b-v1       | 19.49   | 20.19 | 18.79 | 3.508   | 0.203   | 16.500    | 0.021       | 0.642       | 0.153     | 0.273  | 0.000    |




# Multieval Sanity Check

| Model                                                     | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
| --------------------------------------------------------- | ------- | ----- | ----- | ------- | ------- | --------- | ----------- | ----------- | --------- | ------ | -------- |
| ablation-11-rafathenev2-shisa-v2-llama-3.1-8b-lr8e6       | 47.72   | 46.15 | 45.80 | 7.182   | 0.430   | 32.400    | 0.557       | 1.437       | 0.153     | 0.798  | 0.652    |
| ablation-52-rafathenev2.0.8.0-shisa-v2-llama-3.1-8b-lr8e6 | 45.81   | 45.04 | 43.54 | 7.053   | 0.406   | 32.400    | 0.406       | 0.406       | 0.406     | 0.767  | 0.610    |
| meta-llama/Llama-3.1-8B-Instruct                          | 42.52   | 44.79 | 36.07 | 6.459   | 0.434   | 29.200    | 0.241       | 0.673       | 0.153     | 0.803  | 0.634    |



# Extra native Japanese
This is to test if extra synthetic Japanese generation improves Japanese:

| Model                                                 | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
| ----------------------------------------------------- | ------- | ----- | ----- | ------- | ------- | --------- | ----------- | ----------- | --------- | ------ | -------- |
| ablation-11-rafathenev2-shisa-v2-llama-3.1-8b-lr8e6   | 47.72   | 46.15 | 45.80 | 7.182   | 0.430   | 32.400    | 0.557       | 1.437       | 0.153     | 0.798  | 0.652    |
| ablation-49-rafathenev2.magpief-shisa-v2-llama-3.1-8b | 43.07   | 39.25 | 43.30 | 7.154   | 0.401   | 19.700    | 0.539       | 0.020       | 0.193     | 0.767  | 0.610    |
| meta-llama/Llama-3.1-8B-Instruct                      | 42.52   | 44.79 | 36.07 | 6.476   | 0.401   | 27.700    | 0.247       | 1.010       | 0.160     | 0.803  | 0.634    |
- Results are about the same except that JP-IFEval is better


# mathcode sanity check

This is just to confirm that a mathcode only mix improves our coding ability:

| Model                                            | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
| ------------------------------------------------ | ------- | ----- | ----- | ------- | ------- | --------- | ----------- | ----------- | --------- | ------ | -------- |
| meta-llama/Llama-3.1-8B-Instruct                 | 42.52   | 44.79 | 36.07 | 6.476   | 0.442   | 27.700    | 0.247       | 1.010       | 0.160     | 0.803  | 0.634    |
| ablation-50-mathcode-shisa-v2-llama-3.1-8b-lr8e6 | 38.72   | 36.53 | 35.24 | 6.150   | 0.395   | 15.200    | 0.385       | 0.003       | 0.147     | 0.733  | 0.671    |
- Yes we get some improvements in EvalPlus
- However, LiveBench code and data analysis give us 0.0 so something seems wrong. Data format wrong?
	- Look at output.xlsx to see broken down scores
	- look at results for raw output


51 mathcode reasoning... 


# code-math-reasoning on reasoning

# code-math-reasoning English
We should see a coding improvement if we use only the "good" English code?

| Model                                                                  | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
|------------------------------------------------------------------------|---------|-------|-------|---------|---------|-----------|-------------|-------------|-----------|--------|----------|
| ablation-11-rafathenev2-shisa-v2-llama-3.1-8b-lr8e6                    | 47.72   | 46.15 | 45.80 | 7.182   | 0.430   | 32.400    | 0.557       | 1.437       | 0.153     | 0.798  | 0.652    |
| ablation-42-rafathenev2.cmrmixen.masked-shisa-v2-llama-3.1-8b-lr8e6    | 42.69   | 38.59 | 43.13 | 7.089   | 0.357   | 27.600    | 0.557       | 0.087       | 0.173     | 0.662  | 0.610    |
| meta-llama/Meta-Llama-3.1-8B-Instruct                                  | 42.30   | 45.19 | 35.07 | 6.459   | 0.434   | 29.200    | 0.241       | 0.673       | 0.153     | 0.807  | 0.640    |
| ablation-41-cmrmixen.masked-shisa-v2-llama-3.1-8b-lr8e6                | 37.69   | 38.33 | 33.24 | 5.172   | 0.358   | 27.500    | 0.515       | 0.000       | 0.113     | 0.650  | 0.567    |

- is the Tulumix just bad?
- It does not improve either our EN or JA when shuffled in. Every metric, including evalplus is worse.

Here's a comparison of just the EN vs our questionable JA


| Model                                                                  | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
|------------------------------------------------------------------------|---------|-------|-------|---------|---------|-----------|-------------|-------------|-----------|--------|----------|
| ablation-40-rafathenev2.cmrmix.masked-shisa-v2-llama-3.1-8b-lr8e6      | 43.98   | 39.72 | 44.72 | 7.149   | 0.357   | 28.800    | 0.553       | 0.805       | 0.173     | 0.696  | 0.616    |
| ablation-42-rafathenev2.cmrmixen.masked-shisa-v2-llama-3.1-8b-lr8e6    | 42.69   | 38.59 | 43.13 | 7.089   | 0.357   | 27.600    | 0.557       | 0.087       | 0.173     | 0.662  | 0.610    |


| Model                                                                  | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
|------------------------------------------------------------------------|---------|-------|-------|---------|---------|-----------|-------------|-------------|-----------|--------|----------|
| ablation-39-cmrmix.masked-shisa-v2-llama-3.1-8b-lr8e6                  | 42.28   | 38.58 | 43.61 | 5.422   | 0.372   | 25.500    | 0.507       | N/A         | 0.153     | 0.674  | 0.555    |
| ablation-41-cmrmixen.masked-shisa-v2-llama-3.1-8b-lr8e6                | 37.69   | 38.33 | 33.24 | 5.172   | 0.358   | 27.500    | 0.515       | 0.000       | 0.113     | 0.650  | 0.567    |


# code-math-reasoning Masking Test
As a sanity check, we test whether it's better to do input masking: yes it is (this is w/ the flawed CMR mix):


Here is the just the cmrmix vs masked cmrmix

| Model                                                                  | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
|------------------------------------------------------------------------|---------|-------|-------|---------|---------|-----------|-------------|-------------|-----------|--------|----------|
| ablation-39-cmrmix.masked-shisa-v2-llama-3.1-8b-lr8e6                  | 42.28   | 38.58 | 43.61 | 5.422   | 0.372   | 25.500    | 0.507       | N/A         | 0.153     | 0.674  | 0.555    |
| ablation-36-cmrmix-shisa-v2-llama-3.1-8b-lr8e6                         | 38.02   | 37.27 | 34.67 | 5.458   | 0.360   | 24.800    | 0.509       | 0.001       | 0.133     | 0.647  | 0.585    |

And here it is blended:

| Model                                                                  | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
|------------------------------------------------------------------------|---------|-------|-------|---------|---------|-----------|-------------|-------------|-----------|--------|----------|
| ablation-40-rafathenev2.cmrmix.masked-shisa-v2-llama-3.1-8b-lr8e6      | 43.98   | 39.72 | 44.72 | 7.149   | 0.357   | 28.800    | 0.553       | 0.805       | 0.173     | 0.696  | 0.616    |
| ablation-37-rafathenev2.cmrmix-shisa-v2-llama-3.1-8b-lr8e6             | 43.09   | 39.29 | 43.69 | 7.105   | 0.358   | 28.900    | 0.549       | 0.273       | 0.187     | 0.671  | 0.591    |



# code-math-reasoning
This experiment tests whether the addition of [shisa-ai/shisa-v2-code-math-reasoning-sft-mix](https://huggingface.co/datasets/shisa-ai/shisa-v2-code-math-reasoning-sft-mix), a 192.4K EN/JA code/math/reasoning dataset improves our performance.
- `ablation-11-rafathenev2` is shisa-v1.1-athenev2-filtered
- `ablation-36-cmrmixshisa` is the shisa-v2-code-math-reasoning-sft-mix alone
- `ablation-37-rafathenev2.cmrmix` shisa-v1.1-athenev2-filtered + shisa-v2-code-math-reasoning-sft-mix mixed
- `ablation-38-rafathenv2.cmrmix.fixedlength` - mixed, but 50% of each to approx same training length as `ablation-11`

## Results
| Model                                                                  | Overall | EN    | JA    | Shaberi | MixEval | LiveBench | llm-jp-eval | JP RP-Bench | JP IFEval | IFEval | evalplus |
|------------------------------------------------------------------------|---------|-------|-------|---------|---------|-----------|-------------|-------------|-----------|--------|----------|
| ablation-11-rafathenev2-shisa-v2-llama-3.1-8b-lr8e6                    | 47.72   | 46.15 | 45.80 | 7.182   | 0.430   | 32.400    | 0.557       | 1.437       | 0.153     | 0.798  | 0.652    |
| ablation-38-rafathenev2.cmrmix.fixedlength-shisa-v2-llama-3.1-8b-lr8e6 | 45.67   | 37.75 | 52.04 | 7.008   | 0.348   | 26.100    | 0.533       | N/A         | 0.147     | 0.670  | 0.598    |
| ablation-37-rafathenev2.cmrmix-shisa-v2-llama-3.1-8b-lr8e6             | 43.09   | 39.29 | 43.69 | 7.105   | 0.358   | 28.900    | 0.549       | 0.273       | 0.187     | 0.671  | 0.591    |
| meta-llama/Meta-Llama-3.1-8B-Instruct                                  | 42.30   | 45.19 | 35.07 | 6.459   | 0.434   | 29.200    | 0.241       | 0.673       | 0.153     | 0.807  | 0.640    |
| ablation-36-cmrmix-shisa-v2-llama-3.1-8b-lr8e6                         | 38.02   | 37.27 | 34.67 | 5.458   | 0.360   | 24.800    | 0.509       | 0.001       | 0.133     | 0.647  | 0.585    |
- the JA crm-mix should improve coding but doesn't, so something very wrong! (sure enough, our translation model was eliding the conversion, no bueno)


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

# Liger and Batch Size
- ablation-01
- ablation-02
- ablation-03
- ablation-04

# Liger Kernel (Sanity Check)
Confirmation that using the Liger Kernels improves training efficiency and doesn't negatively affect performance.
	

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