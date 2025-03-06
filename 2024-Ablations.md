We have questions. The only way to answer them is to train more models.
All training logs are available here: https://wandb.ai/augmxnt/shisa-v2

For latest ablations, see: https://github.com/shisa-ai/shisa-v2/wiki/Ablations

# Base Model

## Candidates
Here are the models we are testing as candidates for our base model.

| License    | Model Name                                                                                | Type            | Small (B) | Biggest (B) | Act (B) | Ablation (B) | Context (K) | Tokenizer | JA Char/Tok | EN Char/Tok | FFT Memory |
| :--------- | :---------------------------------------------------------------------------------------- | :-------------- | --------: | ----------: | ------: | -----------: | ----------: | --------: | ----------: | ----------: | :--------- |
| Gemma      | Gemma 1.1 (IT)                                                                            | Instruct        |       2.5 |         8.5 |     8.5 |          8.5 |           8 |    256000 |        1.85 |        4.47 | 2 x 80GB   |
| Llama 3    | Llama 3 Instruct                                                                          | Instruct        |         8 |          70 |      70 |            8 |           8 |    128000 |        1.45 |        4.59 | 16 x 80GB  |
| MIT        | [Phi-3-Medium-128K-Instruct](https://huggingface.co/microsoft/Phi-3-medium-128k-instruct) | Instruct        |       3.8 |         14B |     14B |            7 |         128 |     32064 |        0.88 |        3.86 | 8 x 80GB   |
| Apache 2.0 | Swallow-MX-8x7b-NVE-v0.1                                                                  | Instruct+JA CPT |        47 |          47 |      13 |          N/A |          32 |     32000 |        0.95 |        4.01 | 8 x 80GB   |
| Apache 2.0 | Yi 1.5 Chat                                                                               | Instruct        |         6 |          34 |      34 |            9 |           4 |     64000 |        0.83 |        4.19 | 4 x 80GB   |
* We eliminated Jamba and DBRX early on - while Apache 2.0 is preferred, their combinations of tokenizer, difficulty in training, relative performance, and in DBRX's case, extreme size made them unsuitable. I really like the idea of Jamba and other alternative architectures (Mamba, RWKV, etc) from a practical perspective, they're all a bit underbaked/immature atm
* One of the goals was to be able to have a base model Family where we could release a smaller and larger strong model (or at least have a smaller model for doing ablations. Yi 1.5 is ideal with a 6B, 9B, and 34B, and Llama 3 (8B, 70B) works well. Gemma has a 2.5B and 8.5B and a Gemma 2 27B coming in June which potentially could work. Swallow MX is a bit of an outlier, but I wanted to see if it's 100B JA token CPT gave it a noticeable advantage or not over the other models (spoiler: it doesn't seem to)

## Results
We'll use Llama 3 as our base:
* Commercial friendly license (not Apache 2.0 but oh well)
* Mature enough tuning infrastructure
* Efficient tuning
* Small (8B) and Large (70B) model
* Relatively efficient tokenizer (1.4 is not bad)
* While the instruction tune has been strongly RL'd not to output Japanese, it actuall has a decent built-in understanding of JA (and no additional pre-training necessary to get very strong results - 70B edges out gpt-3.5-turbo in our tests)

H100 nodes for most of these ablations was provided by [Ubitus](https://ubitus.net/). 

| Model                                                                                              | Time H                                                           | Nodes | DeepSpeed  | Work GB | Final GB | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
| -------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- | ----- | ---------- | ------- | -------- | --------- | -------- | ----------- | ------ | ----------- | --------- |
| [shisa-ai/shisa-v1-llama3-70b](https://huggingface.co/shisa-ai/shisa-v1-llama3-70b) (8e-6)         | [7.1](https://wandb.ai/augmxnt/shisa-v2/runs/e8p9chxi)           | 2     | zero3_bf16 | 1800    | 133      | 7.30      | 7.34     | 7.67        | 8.15   | 6.04        | 91.71%    |
| [shisa-ai/shisa-v1-llama3-70b.2e5](https://huggingface.co/shisa-ai/shisa-v1-llama3-70b.2e5) (2e-5) | [7.1](https://wandb.ai/augmxnt/shisa-v2/runs/5ywxrrt6)           | 2     | zero3_bf16 | 1800    | 133      | 7.17      | 7.16     | 7.45        | 7.98   | 6.09        | 91.55%    |
| [shisa-ai/shisa-v1-llama3-8b](https://huggingface.co/shisa-ai/shisa-v1-llama3-8b) (8e-6)           | [1.6](https://wandb.ai/augmxnt/shisa-v2/runs/i2y0l39o)           | 1     | zero3_bf16 | 200     | 15       | 6.59      | 6.67     | 6.95        | 7.05   | 5.68        | 91.30%    |
| [shisa-ai/shisa-v1-llama3-8b.2e5](https://huggingface.co/shisa-ai/shisa-v1-llama3-8b.2e5)          | [7.2](https://wandb.ai/augmxnt/shisa-v2/runs/jrx6qp7l)           | 1     | zero2      | 400     | 15       | 6.29      | 6.62     | 6.41        | 7.05   | 5.07        | 91.08%    |
| [shisa-ai/shisa-v1-swallow-13a47b](https://huggingface.co/shisa-ai/shisa-v1-swallowmx-13a47b)      | [11.2](https://wandb.ai/augmxnt/shisa-v2/runs/d03xz2l3/overview) | 1     | zero3_bf16 | 1500    | 88       | 6.17      | 6.48     | 6.07        | 7.11   | 5.03        | 85.95%    |
| augmxnt/shisa-gamma-7b-v1                                                                          |                                                                  |       |            |         | 14       | 5.82      | 5.96     | 5.02        | 6.85   | 5.47        | 91.49%    |
| [shisa-ai/shisa-v1-phi3-14b](https://huggingface.co/shisa-ai/shisa-v1-phi3-14b)^                   | [15.2](https://wandb.ai/augmxnt/shisa-v2/runs/zgdmvgd4)          | 1     | zero3_bf16 |         |          | 5.77      | 6.28     | 5.26        | 6.55   | 5.01        | 93.69%    |
| [shisa-ai/shisa-v1-gemma-8b](https://huggingface.co/shisa-ai/shisa-v1-gemma-8b)^                   | [8.4](https://wandb.ai/augmxnt/shisa-v2/runs/lzztl49t)           | 1     | zero2      | 400     | 16       | 5.64      | 6.50     | 5.42        | 5.10   | 5.55        | 90.72%    |
| [shisa-ai/shisa-v1-yi1.5-9b](https://huggingface.co/shisa-ai/shisa-v1-yi1.5-9b)                    | [12.8](https://wandb.ai/augmxnt/shisa-v2/runs/q7tzg5mv)          | 1     | zero2      | 450     | 17       | 4.63      | 5.98     | 4.28        | 3.26   | 5.00        | 90.86%    |
* For these models, we are working on top of the instruction tuned versions with their native chat templates (except for Gemma, as there's not support built into Axolotl and I was being a bit lazy
* shisa-gamma-7b-v1 is included for reference. It uses [japanese-stablelm-base-gamma-7b](https://huggingface.co/stabilityai/japanese-stablelm-base-gamma-7b) (Mistral + 100B JA token CPT) as a base.
* All these scores were generated via vLLM with the following sampling parameters: `temperature: 0.2`, `min_p: 0.1`, `frequency_penalty: 0.5` - frequency penalty was used because repetition penalty is not available via vLLM's OpenAI compatible endpoint. fp of 0.0, 0.5, 0.8 were tested with JA MT-Bench, and the score and a quick spot check of the output was used to decide which to use.
* shisa-v1-llama3-70b's average score of 7.17 matches gpt-3.5-turbo, which is a nice milestone
* Yi 1.5, Gemma and Phi3 underperformed the old gamma tune, and while Swallow MX was a slight bump up, it scored below Llama 3 8B. Considering that Llama 3 also has a 70B, that makes it the best choice to use as the base model
* ^ Note Gemma and Phi3 are disadvantaged as they train the Instruct base models with ChatML (but use their own chat template format) - they would definitely perform better if patched to their respective formats. That being said, they're probably not great fits anyway. Phi 3 since it maxes out at 14B, has a super inefficient tokenizer for JA, and Gemma having similar size limitations, even with a better tokenizer. Maybe the Gemma 2 might be better? 

# Sampling
Using Shaberi, we compare `shisa-v1-llama3-8b` w/ some sampling comparisons with JA MT-Bench:

With `min_p: 0.1` and `temperature`:
```
0.0: 6.20
0.2: 6.38
```

With `min_p: 0.1, temperature: 0.2` and `frequency_penalty`:
```
0.0: 6.38
0.5: 6.41
0.8: 6.36
```

Doing a visual check it looks like we suffer a lot less from repetitions, and our scores go up almost across the board:

| temp | min_p | fp  | AVG  | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
| ---- | ----- | --- | ---- | -------- | ----------- | ------ | ----------- | --------- |
| 0.2  | 0.1   | 0.5 | 6.29 | 6.62     | 6.41        | 7.05   | 5.07        | 91.08%    |
| 0.0  | 0.0   | 0.0 | 6.10 | 6.52     | 6.20        | 6.37   | 5.33        | 90.34%    |
# Training Efficiency

While doing initial ablations, I wanted to double check on speeds. These are each 8 x H100 nodes. The results were somewhat surprising (but in a good way).

| Model                               | Time H | Nodes | DeepSpeed  | train samp/s | Work GB | Final GB |
| ----------------------------------- | ------ | ----- | ---------- | ------------ | ------- | -------- |
| shisa-v1-llama3-8b.neftune          | 6.3    | 1     | zero2      | 23.48        | 400     | 15       |
| shisa-ai/shisa-v1-llama3-8b.wd-0.05 | 1.6    | 1     | zero3_bf16 | 91.41        | 200     | 15       |
| shisa-v1-llama3-8b.cosine           | 0.9    | 2     | zero3_bf16 | 173.00       | 200     | 15       |
* We can see that `zero3_bf16` far outperforms `zero2` - about 4X faster on train samples/s
* Also we can see that our node scaling works out to about what the DeepSpeed team reported - almost linear scaling (95%) with 2 nodes vs 1 on train samp/s. In practice with the overhead, our runs are about 1.9X faster using 2 nodes. It's still slightly more efficient to queue up single node slurm jobs for these small model ablations (especially if we want to script evals using single nodes as well), but it's nice to know if we wanted to we *could* scale up effectively to get faster training with additional nodes.

Lastly, for reference, here's what the Llama 3 70B fine tune looks like:

| Model                        | Time H | Nodes | DeepSpeed  | train samp/s | Work GB | Final GB |
| ---------------------------- | ------ | ----- | ---------- | ------------ | ------- | -------- |
| shisa-ai/shisa-v1-llama3-70b | 7.1    | 2     | zero3_bf16 | 20.94        | 1800    | 133      |

## MI300X
2024-10-23 As part of my testing of a [HotAisle](https://hotaisle.xyz/) 8xMI300X system. I've run a similar axolotl run on a single node. With the extra memory, I swapped from `bsz=1, ga=8` to `bsz=8, ga=1`.
| Model                               | Time H | Nodes | DeepSpeed  | train samp/s | Work GB | Final GB |
| ----------------------------------- | ------ | ----- | ---------- | ------------ | ------- | -------- |
| [mi300x-shisa-llama3.1-8b-v1-dsz2](https://wandb.ai/augmxnt/shisa-v2/runs/8jqlicg3) | 1.9    | 1     | zero2      | 74.94        | 400     | 15       |
| [mi300x-shisa-llama3.1-8b-v1-dsz3](https://wandb.ai/augmxnt/shisa-v2/runs/u7aqh88l) | 1.8    | 1     | zero3_bf16 | 83.50        | 200     | 15       |

When comparing `train_runtime`, the MI300X trails the H100 by about only 9%, which isn't too bad.


One nice thing about the MI300X is that thanks to the huge amount of VRAM it can do a FFT of Llama3 70B on a single node:

| Model                        | Time H | Nodes | DeepSpeed  | train samp/s | Work GB | Final GB |
| ---------------------------- | ------ | ----- | ---------- | ------------ | ------- | -------- |
| [mi300x-shisa-llama3.1-70b-v1-dsz3](https://wandb.ai/augmxnt/shisa-v2/runs/yst3tny8) | 19.9    | 1     | zero3_bf16 | 7.47        | 1800    | 133      |

While requiring 2 x H100 nodes (16 GPUs), the 70B trains +180% faster. That's with twice the GPUs of course. If we do a more fair GPU-hours comparison, then the H100 still outperforms the MI300X by about 40% (112 H100 hours vs 159 MI300X hours). The MI300X has a theoretical 1307.4 FP16 TFLOPS (5.3TB/s of MBW) vs the H100 SXM's 1979 FP16 Tensor TFLOPS (3.35TB/s of MBW), so the math sort of checks out here. On compute-bound tasks like training, the ratio looks about right (the H100 has 51% more FP16 compute than MI300X, or the MI300X has 34% less than the H100).

# Weight Decay
Setting Weight Decay to `0.05` vs `0.0` basically doesn't matter much for our data set.

| Model                               | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
| ----------------------------------- | --------- | -------- | ----------- | ------ | ----------- | --------- |
| shisa-ai/shisa-v1-llama3-8b         | 6.29      | 6.62     | 6.41        | 7.05   | 5.07        | 91.08%    |
| shisa-ai/shisa-v1-llama3-8b.wd-0.05 | 6.24      | 6.40     | 6.83        | 6.18   | 5.55        | 89.52%    |
# NEFTune
There's been some discussion of whether NEFTune really works
* https://github.com/neelsjain/NEFTune/issues/1

It falls within margin of error for our testing it looks like:

| Model                                             | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
| ------------------------------------------------- | --------- | -------- | ----------- | ------ | ----------- | --------- |
| shisa-ai/shisa-v1-llama3-8b                       | 6.29      | 6.62     | 6.41        | 7.05   | 5.07        | 91.08%    |
| shisa-v1-llama3-8b.neftune                        | 6.35      | 6.52     | 6.45        | 6.76   | 5.67        | 92.01%    |
| shisa-v1-llama3-8b.lr-2e5 (z2 vs z3 sanity check) | 6.35      | 6.24     | 6.85        | 6.79   | 5.51        | 92.33%    |

It does however seem to make sure the embeds are not quite as overtrained, there is no overtraining warnings from weightwatcher:
```
❯ time ./weightwatcher-test.py  neftune
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████| 4/4 [00:14<00:00,  3.69s/it]
     layer_id    name         D     M      N    Q     alpha  ...   status    sv_max        sv_min  warning weak_rank_loss      xmax      xmin
0           6  Linear  0.016763  4096   4096  1.0  2.007289  ...  success  0.085555  1.338459e-06                     715  0.007320  0.000053
1           7  Linear  0.018861  1024   4096  4.0  2.031186  ...  success  0.067902  1.096377e-03                       0  0.004611  0.000027
2           8  Linear  0.023562  1024   4096  4.0  2.944657  ...  success  0.037332  1.330959e-03                       0  0.001394  0.000138
3           9  Linear  0.016998  4096   4096  1.0  2.480334  ...  success  0.186294  7.119675e-07                     730  0.034705  0.000903
4          12  Linear  0.034730  4096  14336  3.5  3.334683  ...  success  0.133402  3.210300e-03                       0  0.017796  0.001869
..        ...     ...       ...   ...    ...  ...       ...  ...      ...       ...           ...      ...            ...       ...       ...
219       442  Linear  0.017993  1024   4096  4.0  2.958105  ...  success  0.100891  2.230362e-03                       0  0.010179  0.000287
220       443  Linear  0.023840  4096   4096  1.0  2.975591  ...  success  0.280733  3.381923e-08                     302  0.078811  0.000939
221       446  Linear  0.023168  4096  14336  3.5  3.173644  ...  success  0.359553  8.474479e-03                       0  0.129278  0.001825
222       447  Linear  0.021586  4096  14336  3.5  3.001907  ...  success  0.325508  5.908186e-03                       0  0.105956  0.001346
223       448  Linear  0.021606  4096  14336  3.5  2.966157  ...  success  0.180253  7.160987e-03                       0  0.032491  0.001108

```

# Cosine vs Linear LR Scheduler
Like for NEFTune, using the cosine scheduler seems to fall within margin of error with our default linear results:

| Model                                             | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
| ------------------------------------------------- | --------- | -------- | ----------- | ------ | ----------- | --------- |
| shisa-ai/shisa-v1-llama3-8b                       | 6.29      | 6.62     | 6.41        | 7.05   | 5.07        | 91.08%    |
| shisa-v1-llama3-8b.cosine                         | 6.34      | 6.66     | 6.92        | 6.11   | 5.66        | 90.62%    |
| shisa-v1-llama3-8b.lr-2e5 (z2 vs z3 sanity check) | 6.35      | 6.24     | 6.85        | 6.79   | 5.51        | 92.33%    |

However it does appear to have an extra overtrained layer at the same 2e-5 LR:
```
❯ time ./weightwatcher-test.py  cosine
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████| 4/4 [00:05<00:00,  1.39s/it]
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████| 4/4 [00:14<00:00,  3.70s/it]
     layer_id    name         D     M      N    Q  ...    sv_max        sv_min       warning  weak_rank_loss      xmax      xmin
0           6  Linear  0.029890  4096   4096  1.0  ...  0.104421  1.724764e-07  over-trained             638  0.010904  0.000056
1           7  Linear  0.022243  1024   4096  4.0  ...  0.088869  1.663085e-03  over-trained               0  0.007898  0.000025
2           8  Linear  0.025984  1024   4096  4.0  ...  0.234388  5.169567e-03                             0  0.054938  0.002643
3           9  Linear  0.018631  4096   4096  1.0  ...  0.229019  1.034630e-06                           604  0.052450  0.000370
4          12  Linear  0.023533  4096  14336  3.5  ...  0.207224  4.001806e-03                             0  0.042942  0.002954
..        ...     ...       ...   ...    ...  ...  ...       ...           ...           ...             ...       ...       ...
219       442  Linear  0.024065  1024   4096  4.0  ...  0.045678  1.610589e-03                             0  0.002087  0.000231
220       443  Linear  0.018396  4096   4096  1.0  ...  0.154161  5.432066e-07                           525  0.023766  0.000590
221       446  Linear  0.019878  4096  14336  3.5  ...  0.221406  5.744154e-03                             0  0.049021  0.000766
222       447  Linear  0.014682  4096  14336  3.5  ...  0.200657  4.337746e-03                             0  0.040263  0.000738
223       448  Linear  0.022711  4096  14336  3.5  ...  0.127307  4.126957e-03                             0  0.016207  0.001178
```

# Learning Rate

Higher learning rates lead to overtraining and significantly worse performance.
(Average of two runs for each model to see where margin of error is):

| Model                                             | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
| ------------------------------------------------- | --------- | -------- | ----------- | ------ | ----------- | --------- |
| shisa-v1-llama3-8b.lr-2e4                         | 3.97      | 4.60     | 4.54        | 3.33   | 3.42        | 92.42%    |
| shisa-v1-llama3-8b.lr-5e5                         | 5.73      | 6.28     | 6.45        | 5.37   | 4.81        | 90.93%    |
| shisa-v1-llama3-8b.lr-2e5 (default)               | 6.33      | 6.51     | 6.66        | 6.68   | 5.48        | 91.51%    |
| shisa-v1-llama3-8b.lr-8e6 (neftune)               | 6.59      | 6.67     | 6.95        | 7.05   | 5.68        | 91.30%    |
| shisa-v1-llama3-8b.lr-5e6 (neftune)               | 6.42      | 6.67     | 6.76        | 7.15   | 5.45        | 91.56%    |
| shisa-v1-llama3-8b.lr-2e6 (neftune)               | 6.31      | 6.26     | 6.88        | 6.73   | 5.38        | 92.00%    |

Does this hold for 70b? Yes, it does:

| Model                         | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
|-------------------------------|-----------|----------|-------------|--------|-------------|-----------|
| shisa-ai/shisa-v1-llama3-70b  | 7.17      | 7.16     | 7.45        | 7.98   | 6.09        | 91.55%    |
| shisa-ai/shisa-v1-llama3-70b.8e6 (neftune) | 7.30    | 7.34     | 7.67        | 8.15   | 6.04        | 91.71%    |



## Overtraining
We use [weightwatcher](https://github.com/CalculatedContent/WeightWatcher) to check for overtraining:
It takes 7.5min to check each model
### llama3-8b.2e5
Only Layer 1 reported as overtrained, probably fine
```
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████| 4/4 [00:06<00:00,  1.57s/it]
Loading checkpoint shards: 100%|██████████████████████████████████████████████████████████████████████████████| 4/4 [00:12<00:00,  3.04s/it]
     layer_id    name         D     M      N    Q  ...    sv_max        sv_min       warning  weak_rank_loss      xmax      xmin
0           6  Linear  0.030849  4096   4096  1.0  ...  0.130072  1.073654e-06                           578  0.016919  0.000630
1           7  Linear  0.025616  1024   4096  4.0  ...  0.182126  2.062644e-03  over-trained               0  0.033170  0.000028
2           8  Linear  0.026332  1024   4096  4.0  ...  0.467440  7.048782e-03                             0  0.218500  0.007248
3           9  Linear  0.016025  4096   4096  1.0  ...  0.216363  1.053039e-06                           528  0.046813  0.000500
4          12  Linear  0.022910  4096  14336  3.5  ...  0.221618  4.258131e-03                             0  0.049115  0.004155
..        ...     ...       ...   ...    ...  ...  ...       ...           ...           ...             ...       ...       ...
219       442  Linear  0.024850  1024   4096  4.0  ...  0.042970  1.697068e-03                             0  0.001846  0.000133
220       443  Linear  0.017444  4096   4096  1.0  ...  0.153953  3.677474e-07                           539  0.023701  0.000452
221       446  Linear  0.021510  4096  14336  3.5  ...  0.226167  5.728432e-03                             0  0.051151  0.000816
222       447  Linear  0.016710  4096  14336  3.5  ...  0.194149  4.169066e-03                             0  0.037694  0.000689
223       448  Linear  0.023980  4096  14336  3.5  ...  0.125751  4.085249e-03                             0  0.015813  0.000940

[224 rows x 32 columns]
```
### llama3-8b.5e5
Hmm, going above 2e5 probably not great then...
```
Loading checkpoint shards: 100%|███████████████████████████| 4/4 [00:14<00:00,  3.64s/it]
Loading checkpoint shards: 100%|███████████████████████████| 4/4 [00:14<00:00,  3.64s/it]
     layer_id    name         D     M  ...       warning  weak_rank_loss      xmax      xmin
0           6  Linear  0.021188  4096  ...  over-trained             400  0.310074  0.002170
1           7  Linear  0.021189  1024  ...  over-trained               0  0.367187  0.000962
2           8  Linear  0.022390  1024  ...                             0  2.395518  0.040839
3           9  Linear  0.023323  4096  ...                           283  0.311769  0.001525
4          12  Linear  0.016214  4096  ...                             0  0.169349  0.011472
..        ...     ...       ...   ...  ...           ...             ...       ...       ...
219       442  Linear  0.022220  1024  ...                             0  0.009522  0.000528
220       443  Linear  0.026676  4096  ...                           321  0.025062  0.002181
221       446  Linear  0.010694  4096  ...                             0  0.270659  0.005383
222       447  Linear  0.011293  4096  ...                             0  0.168500  0.004956
223       448  Linear  0.015580  4096  ...                             0  0.061455  0.003395

[224 rows x 32 columns]
```
### llama3-8b.2e4
Overtrained first layers (tokenizer, embeddings)? Bad...
```
     layer_id    name         D     M      N    Q  ...     sv_max        sv_min       warning  weak_rank_loss        xmax      xmin
0           6  Linear  0.013213  4096   4096  1.0  ...   3.011812  1.290271e-06  over-trained             163    9.071012  0.012056
1           7  Linear  0.024259  1024   4096  4.0  ...   2.511488  1.120683e-02  over-trained               0    6.307574  0.012893
2           8  Linear  0.019305  1024   4096  4.0  ...  14.409534  6.940736e-02                             0  207.634689  1.192107
3           9  Linear  0.013944  4096   4096  1.0  ...   2.067633  5.635945e-07  over-trained             111    4.275106  0.007458
4          12  Linear  0.022131  4096  14336  3.5  ...   3.765748  2.967353e-02                             0   14.180860  0.036077
..        ...     ...       ...   ...    ...  ...  ...        ...           ...           ...             ...         ...       ...
219       442  Linear  0.016429  1024   4096  4.0  ...   0.574417  6.595666e-03                             0    0.329955  0.006672
220       443  Linear  0.016752  4096   4096  1.0  ...   1.461205  5.383292e-06                           102    2.135120  0.032998
221       446  Linear  0.017464  4096  14336  3.5  ...   2.367736  1.923230e-02                             0    5.606175  0.114892
222       447  Linear  0.019202  4096  14336  3.5  ...   1.835397  1.722048e-02                             0    3.368680  0.110857
223       448  Linear  0.019008  4096  14336  3.5  ...   1.321195  1.790404e-02                             0    1.745558  0.061064
```
### llama3-70b.8e6
So, interestingly multiple  overtrained layers reported at 8e6... 8e6 outperforms the 2e5, but do we go even lower for the 70B? We will need to do some training and testing...
```
Loading checkpoint shards: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 30/30 [04:12<00:00,  8.42s/it]
Loading checkpoint shards: 100%|████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████████| 30/30 [02:04<00:00,  4.16s/it]
     layer_id    name         D     M      N    Q  ...    sv_max        sv_min       warning  weak_rank_loss      xmax      xmin
0           6  Linear  0.023810  8192   8192  1.0  ...  0.263261  2.542470e-11  over-trained            5323  0.069306  0.000029
1           7  Linear  0.019269  1024   8192  8.0  ...  0.225694  4.597181e-04  over-trained             230  0.050938  0.000014
2           8  Linear  0.044991  1024   8192  8.0  ...  1.338392  6.622697e-02                             0  1.791293  0.081263
3           9  Linear  0.011826  8192   8192  1.0  ...  0.863565  3.819978e-07  over-trained            1380  0.745745  0.001589
4          12  Linear  0.037999  8192  28672  3.5  ...  0.774485  9.917608e-04  over-trained               1  0.599826  0.004157
..        ...     ...       ...   ...    ...  ...  ...       ...           ...           ...             ...       ...       ...
555      1114  Linear  0.012355  1024   8192  8.0  ...  0.166618  4.594674e-03                             0  0.027762  0.000582
556      1115  Linear  0.015263  8192   8192  1.0  ...  0.270141  2.372729e-06                           872  0.072976  0.004293
557      1118  Linear  0.012766  8192  28672  3.5  ...  0.936817  4.629875e-03                             0  0.877627  0.010811
558      1119  Linear  0.014117  8192  28672  3.5  ...  0.838804  4.465151e-03                             0  0.703592  0.011091
559      1120  Linear  0.026549  8192  28672  3.5  ...  0.532610  7.429618e-03                             0  0.283673  0.008565

[560 rows x 32 columns]
```

# ShareGPT Dataset (1K)
We use [NTQAI/sharegpt-clean-ja](https://huggingface.co/datasets/NTQAI/sharegpt-clean-ja) which is a small (~1000 sample) dataset that is unreasonably effective in fine-tuning JA performance. We also further filter (~13% removal) this with a combination of manual review and subsequently developed heuristics with [kinokokoro/sharegpt_filtered](https://huggingface.co/datasets/kinokokoro/sharegpt_filtered) and run several combinations: 

| Model                                    | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
|------------------------------------------|-----------|----------|-------------|--------|-------------|-----------|
| shisa-v1-llama3-8b.lr-2e5 (default)      | 6.33      | 6.51     | 6.66        | 6.68   | 5.48        | 91.51%    |
| shisa-v1.llama3-8b.sharegpt_original     | 6.01      | 6.30     | 5.55        | 6.44   | 5.76        |  92.78%   |
| shisa-v1.llama3-8b.sharegpt_filtered     | 6.06      | 6.44     | 5.90        | 6.03   | 5.88        |  89.81%   |
| shisa-v1.llama3-8b.sharegpt_filtered_mix | 6.27      | 6.36     | 7.02        | 6.51   | 5.20        |  91.84%   |
| shisa-v1.llama3-8b.sharegpt_filtered_appended | 5.95  | 6.52    | 5.60        | 6.11   | 5.56        |  92.75%   |
* Training at 2e-5
* Despite being smaller, 946 vs 1085 samples, performance marginally improved on the filtered version for every single benchmark
* Performance was neglible-to-slightly reduced when mixed into our original dataset, and had a distinct negative effect when run as a second stage.

# Optimizer
I didn't test optimizers, but someone else tested 8-bit vs 32-bit Adam and found basically no difference: https://wandb.ai/nbroad/feedback-prize/reports/8-bit-Adam-vs-32-bit-Adam--VmlldzoxNDQ5Nzg3

Paged optimizers are implemented by bitsandbytes and use Nvidia Unified Memory to allow CPU loading if necessary: https://github.com/TimDettmers/bitsandbytes/issues/962#issuecomment-1894348159

For more docs on 8-bit/paging: https://huggingface.co/docs/bitsandbytes/main/en/explanations/optimizers

For all my runs I use `paged_adamw_8bit` - it may be worth exploring [Sophia](https://github.com/Liuhong99/Sophia) at some point, but maybe hard to impossible due to extra memory usage (my 70B FFT *just* fits in 16 x H100.