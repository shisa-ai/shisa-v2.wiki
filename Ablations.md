We have questions. The only way to answer them is to train more models.

# Base Model
Here are the models we are testing as candidates for our base model.

| License    | Model Name               | Type            | Small (B) | Biggest (B) | Act (B) | Context (K) | Tokenizer | JA Char/Tok | EN Char/Tok | FFT Memory   |
|:-----------|:-------------------------|:----------------|----------:|------------:|--------:|------------:|----------:|------------:|------------:|:-------------|
| Gemma      | Gemma 1.1 7B IT          | Instruct        |       2.5 |         8.5 |     8.5 |           8 |    256000 |        1.85 |        4.47 | 2 x 80GB     |
| Apache 2.0 | Swallow-MX-8x7b-NVE-v0.1 | Instruct+JA CPT |      47   |        47   |     13  |          32 |     32000 |        0.95 |        4.01 | 8 x 80GB     |
| Llama 3    | Llama 3 Instruct         | Instruct        |       8   |        70   |     70  |           8 |    128000 |        1.45 |        4.59 | 16 x 80GB    |
| Apache 2.0 | Yi 1.5 Chat              | Instruct        |       6   |        34   |     34  |           4 |     64000 |        0.83 |        4.19 | 4 x 80GB     |


License 
Tokenizer Efficiency
Sizes
