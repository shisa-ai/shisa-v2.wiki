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
