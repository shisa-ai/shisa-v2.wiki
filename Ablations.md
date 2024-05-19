We have questions. The only way to answer them is to train more models.

# Base Model

## Candidates
Here are the models we are testing as candidates for our base model.

| License    | Model Name               | Type            | Small (B) | Biggest (B) | Act (B) | Context (K) | Tokenizer | JA Char/Tok | EN Char/Tok | FFT Memory   |
|:-----------|:-------------------------|:----------------|----------:|------------:|--------:|------------:|----------:|------------:|------------:|:-------------|
| Gemma      | Gemma 1.1 (IT)           | Instruct        |       2.5 |         8.5 |     8.5 |           8 |    256000 |        1.85 |        4.47 | 2 x 80GB     |
| Apache 2.0 | Swallow-MX-8x7b-NVE-v0.1 | Instruct+JA CPT |        47 |          47 |      13 |          32 |     32000 |        0.95 |        4.01 | 8 x 80GB     |
| Llama 3    | Llama 3 Instruct         | Instruct        |         8 |          70 |      70 |           8 |    128000 |        1.45 |        4.59 | 16 x 80GB    |
| Apache 2.0 | Yi 1.5 Chat              | Instruct        |         6 |          34 |      34 |           4 |     64000 |        0.83 |        4.19 | 4 x 80GB     |
* We eliminated Jamba and DBRX early on - while Apache 2.0 is preferred, they're combinations of tokenizer, difficulty in training, relative performance, and in DBRX's case, extreme size made them unsuitable. I really like the idea of Jamba and other alternative architectures (Mamba, RWKV, etc) from a practical perspective, they're all a bit underbaked/immature atm
* One of the goals was to be able to have a base model Family where we could release a smaller and larger strong model. Yi 1.5 is ideal with a 6B, 9B, and 34B, and Llama 3 (8B, 70B) works well. Gemma has a 2.5B and 8.5B and a Gemma 2 27B coming in June which potentially could work. Swallow MX is a bit of an outlier, but I wanted to see if it's 100B JA token CPT gave it a noticeable advantage or not over the other models

## Results

| Model                           | Time H | Nodes | DeepSpeed  | Work GB | Final GB | AVG Score | ELYZA100 | JA MT-Bench | Rakuda | Tengu-Bench | JA Char % |
|---------------------------------|--------|-------|------------|---------|----------|-----------|----------|-------------|--------|-------------|-----------|
| shisa-ai/shisa-v1-llama3-70b    | 7.1    | 2     | zero3_bf16 | 1800    | 133      | 7.17      | 7.16     | 7.45        | 7.98   | 6.09        | 91.55%    |
| shisa-ai/shisa-v1-llama3-8b     | 7.2    | 1     | zero2      | 400     | 15       | 6.29      | 6.62     | 6.41        | 7.05   | 5.07        | 91.08%    |
| shisa-ai/shisa-v1-swallow-13a47b| 11.2   | 1     | zero3_bf16 | 1500    | 88       | 6.17      | 6.48     | 6.07        | 7.11   | 5.03        | 85.95%    |
| augmxnt/shisa-gamma-7b-v1       |        |       |            |         | 14       | 5.82      | 5.96     | 5.02        | 6.85   | 5.47        | 91.49%    |
| shisa-ai/shisa-v1-gemma-7b      | 8.4    | 1     | zero2      | 400     | 16       | 5.64      | 6.50     | 5.42        | 5.10   | 5.55        | 90.72%    |
| shisa-ai/shisa-v1-yi1.5-9b      | 12.8   | 1     | zero2      | 450     | 17       | 4.63      | 5.98     | 4.28        | 3.26   | 5.00        | 90.86%    |
* For these models, we are working on top of the instruction tuned versions with their native chat templates (except for Gemma, as there's not support built into Axolotl and I was being a bit lazy
* shisa-gamma-7b-v1 is included for reference. It uses [japanese-stablelm-base-gamma-7b](https://huggingface.co/stabilityai/japanese-stablelm-base-gamma-7b) (Mistral + 100B JA token CPT) as a base.
* All these scores were generated via vLLM with the following sampling parameters: `temperature: 0.2`, `min_p: 0.1`, `frequency_penalty: 0.5` - frequency penalty was used because repetition penalty is not available via vLLM's OpenAI compatible endpoint. fp of 0.0, 0.5, 0.8 were tested with JA MT-Bench, and the score and a quick spot check of the output was used to decide which to use.
* shisa-v1-llama3-70b's average score of 7.17 matches gpt-3.5-turbo, which is a nice milestone
* Yi 1.5 and Gemma underperformed the old gamma tune, and while Swallow MX was a slight bump up, it scored below Llama 3 8B. Considering that Llama 3 also has a 70B, that makes it the best choice to use as the base model