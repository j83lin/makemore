
# makemore

makemore takes one text file as input, where each line is assumed to be one training thing, and generates more things like it. Under the hood, it is an autoregressive character-level language model, with a wide choice of models from bigrams all the way to a Transformer (exactly as seen in GPT). For example, we can feed it a database of names, and makemore will generate cool baby name ideas that all sound name-like, but are not already existing names. Or if we feed it a database of company names then we can generate new ideas for a name of a company. Or we can just feed it valid scrabble words and generate english-like babble.

This is not meant to be too heavyweight library with a billion switches and knobs. It is one hackable file, and is mostly intended for educational purposes. [PyTorch](https://pytorch.org) is the only requirement.

Current implementation follows a few key papers:

- Bigram (one character predicts the next one with a lookup table of counts)
- MLP, following [Bengio et al. 2003](https://www.jmlr.org/papers/volume3/bengio03a/bengio03a.pdf)
- CNN, following [DeepMind WaveNet 2016](https://arxiv.org/abs/1609.03499) (in progress...)
- RNN, following [Mikolov et al. 2010](https://www.fit.vutbr.cz/research/groups/speech/publi/2010/mikolov_interspeech2010_IS100722.pdf)
- LSTM, following [Graves et al. 2014](https://arxiv.org/abs/1308.0850)
- GRU, following [Kyunghyun Cho et al. 2014](https://arxiv.org/abs/1409.1259)
- Transformer, following [Vaswani et al. 2017](https://arxiv.org/abs/1706.03762)

### Theoretical Foundations & Equations

#### Notation
| Symbol | Meaning | Example in `makemore.py` (`names.txt`) |
| :--- | :--- | :--- |
| $`V`$, $`\lvert V \rvert`$ | Vocabulary of characters + special start/stop token `0` | 26 lowercase letters + token `0` $`\implies \lvert V \rvert = 27`$ |
| $`B`$ | Batch size (number of names processed in parallel) | `batch_size = 32` |
| $`T`$ | Sequence length (`block_size` / `max_word_length + 1`) | Longest name + 1; e.g., `"emma"` $`\to [0, 5, 13, 13, 1]`$ |
| $`C`$ (`n_embd`) | Embedding / hidden channel dimension | Default `n_embd = 64` |
| $`H`$ (`n_head`), $`d_h`$ | Number of attention heads and per-head dimension ($`d_h = C/H`$) | `n_head = 4` $`\implies d_h = 16`$ |
| $`x_{1:T}, y_{1:T}`$ | Input token indices and next-token targets (`-1` for padding) | For `"emma"`: $`x = [0, 5, 13, 13, 1]`$, $`y = [5, 13, 13, 1, 0]`$ |

#### 1. Autoregressive Objective & Masked Cross-Entropy Loss
Given a word encoded as $`x_1, \dots, x_T`$, `makemore` models the joint probability of the sequence as a product of conditional next-character probabilities:

```math
P(x_1, \dots, x_T) = \prod_{t=1}^{T} P(x_t \mid x_{\lt t})
```

At each position $`t`$, the model outputs unnormalized log-scores (logits) $`z_t \in \mathbb{R}^{|V|}`$ and converts them to a probability distribution via softmax:

```math
\hat{y}_t = \text{softmax}(z_t), \qquad \hat{y}_{t,k} = \frac{\exp(z_{t,k})}{\sum_{j=1}^{|V|} \exp(z_{t,j})}
```

In `makemore.py`, every model computes `F.cross_entropy(..., ignore_index=-1)`. Padding positions (`y[b, t] == -1`) are excluded from the average, leaving only valid positions $`\mathcal{M} = \{(b,t) : y_{b,t} \neq -1\}`$:

```math
\mathcal{L} = -\frac{1}{|\mathcal{M}|} \sum_{(b,t) \in \mathcal{M}} \log \hat{y}_{b,t,\, y_{b,t}}
```

**Concrete example:** Before any training, logits are near $`0`$, so $`\hat{y}_{t,k} \approx \frac{1}{27}`$ and the initial loss is $`-\log(1/27) \approx 3.296`$. Suppose $`|V| = 4`$ (`{0: '.', 1: 'a', 2: 'e', 3: 'm'}`), input is `'e'` ($`x_1 = 2`$), target is `'m'` ($`y_1 = 3`$), and the model outputs $`z_1 = [0.1, -0.5, 0.2, 1.2]`$:

```math
e^{z_1} \approx [1.105,\; 0.607,\; 1.221,\; 3.320] \xrightarrow{\text{sum } = 6.253} \hat{y}_1 \approx [0.177,\; 0.097,\; 0.195,\; 0.531], \qquad \mathcal{L}_1 = -\ln(0.531) \approx 0.633
```

#### 2. Bigram Model (`Bigram`)
`Bigram` stores a single $`|V| \times |V|`$ parameter matrix `self.logits` initialized to zeros. Given current character index $`x_t`$, row $`x_t`$ *is* the logit vector for $`x_{t+1}`$:

```math
z_t = W[x_t] \in \mathbb{R}^{|V|}, \qquad W \in \mathbb{R}^{|V| \times |V|}
```

**Example in `Bigram.forward`:** On input `idx` of shape `(B, T)`, `self.logits[idx]` performs a row lookup returning `(B, T, |V|)`. For `'e'` (`idx = 2` in the 4-char vocab above), row `W[2] = [0.1, -0.5, 0.2, 1.2]` directly becomes $`z_1`$, and only row `W[2]` is updated by gradient descent to upweight `'m'`.

#### 3. Multi-Layer Perceptron (`MLP`, Bengio et al. 2003)
Instead of looking at only 1 previous character, `MLP` looks at a fixed window of the previous $`K`$ characters (`block_size`). Because early positions (like $`t=1`$) don't have $`K`$ prior characters, `MLP` adds an extra `<BLANK>` embedding at index $`|V|`$ (`nn.Embedding(vocab_size + 1, n_embd)`) and shifts `idx` via `torch.roll(idx, 1, 1)`.

For window $`k \in \{0, \dots, K-1\}`$, we look up $`e_t^{(k)} = E[x_{t-k}] \in \mathbb{R}^{C}`$, concatenate them into $`h^{(0)}_t \in \mathbb{R}^{KC}`$, and apply a 2-layer network:

```math
h^{(0)}_t = \big[\, e_t^{(0)} \,;\, e_t^{(1)} \,;\, \dots \,;\, e_t^{(K-1)} \,\big] \in \mathbb{R}^{KC}
```

```math
h^{(1)}_t = \tanh(W_1 h^{(0)}_t + b_1) \in \mathbb{R}^{C_2}, \qquad z_t = W_2 h^{(1)}_t + b_2 \in \mathbb{R}^{|V|}
```

**Example in `MLP.forward` (`n_embd = 2`, `block_size = 2`):** With $`E[\langle\text{START}\rangle] = [0.1, 0.2]`$ and $`E[\text{'e'}] = [0.5, -0.3]`$, at $`t=2`$ (`['e', '<START>']`) the concatenated input is $`h^{(0)}_2 = [0.5, -0.3, 0.1, 0.2]^\top \in \mathbb{R}^4`$. If the first row of $`W_1`$ is $`[1, 1, 0, 0]`$ and $`b_1 = 0`$, the first hidden unit is $`\tanh(0.5 - 0.3) = \tanh(0.2) \approx 0.197`$.

#### 4. Recurrent Models (`RNN` & `GRUCell`)
Recurrent models remove the fixed window $`K`$ by maintaining a summary vector (hidden state) $`h_t \in \mathbb{R}^{C_2}`$ that is updated one character at a time for $`t = 1, \dots, T`$:

- **Vanilla `RNNCell`:** concatenates current token embedding $`e_t = E[x_t] \in \mathbb{R}^{C}`$ and previous state $`h_{t-1} \in \mathbb{R}^{C_2}`$:

```math
h_t = \tanh\big(W_{xh} [e_t; h_{t-1}] + b_h\big)
```

- **Gated Recurrent Unit (`GRUCell`):** avoids vanishing gradients over longer names by computing a **reset gate** $`r_t \in (0, 1)^{C_2}`$ (how much of $`h_{t-1}`$ to forget when proposing a candidate) and an **update gate** $`u_t \in (0, 1)^{C_2}`$ (how much to blend the new candidate $`\tilde{h}_t`$ vs. keep $`h_{t-1}`$):

```math
r_t = \sigma(W_r [e_t; h_{t-1}] + b_r), \qquad u_t = \sigma(W_u [e_t; h_{t-1}] + b_u)
```

```math
\tilde{h}_t = \tanh\big(W_h [e_t; (r_t \odot h_{t-1})] + b_h\big)
```

```math
h_t = (1 - u_t) \odot h_{t-1} + u_t \odot \tilde{h}_t
```

Here $`\sigma(\cdot)`$ is the elementwise sigmoid and $`\odot`$ is elementwise (Hadamard) multiplication. Finally, $`z_t = W_{\text{lm}} h_t + b_{\text{lm}}`$.

**Example (`GRUCell` blending):** If $`h_{t-1} = [0.4, -0.2]`$, candidate $`\tilde{h}_t = [0.8, 0.6]`$, and update gate $`u_t = [0.25, 0.50]`$, then $`h_t = [0.75, 0.50] \odot [0.4, -0.2] + [0.25, 0.50] \odot [0.8, 0.6] = [0.50, 0.20]`$.

#### 5. Causal Bag-of-Words (`CausalBoW`) & `Transformer`
- **`CausalBoW`:** computes a causal average of all token+position embeddings up to step $`t`$ via a lower-triangular matrix $`L \in \{0, 1\}^{T \times T}`$ ($`L_{ij} = 1`$ iff $`i \ge j`$):

```math
w_{ij} = \frac{L_{ij}}{\sum_{k=1}^{T} L_{ik}}, \qquad y_t = \sum_{j=1}^{t} \frac{1}{t} \big(E_{\text{tok}}[x_j] + E_{\text{pos}}[j]\big)
```

For example, if token+position vectors at $`t=1, 2`$ are $`[0.1, 0.2]`$ and $`[0.5, -0.3]`$, then $`y_2 = \frac{1}{2}([0.1, 0.2] + [0.5, -0.3]) = [0.3, -0.05]`$ (equal $`0.5`$ weight on every past token).

- **`Transformer` (`CausalSelfAttention` + `Block`):** replaces that fixed $`1/t`$ weight with **data-dependent** attention weights computed from queries $`Q`$, keys $`K`$, and values $`V`$. For input $`X \in \mathbb{R}^{B \times T \times C}`$, `self.c_attn(X)` projects to $`Q, K, V \in \mathbb{R}^{B \times H \times T \times d_h}`$:

```math
\text{Attn}(Q, K, V) = \text{softmax}\left(\frac{QK^\top}{\sqrt{d_h}} + M_{\text{causal}}\right) V, \qquad M_{ij} = \begin{cases} 0 & i \ge j \\ -\infty & i \lt j \end{cases}
```

Adding $`-\infty`$ above the diagonal forces $`\text{softmax}(-\infty) = 0`$, so character $`t`$ cannot peek at future characters $`\gt t`$. Each `Block` applies Pre-LayerNorm and residual connections with `NewGELU`:

```math
X' = X + \text{MHA}(\text{LN}_1(X)), \qquad X'' = X' + W_2\,\text{GELU}(W_1\,\text{LN}_2(X') + b_1) + b_2
```

**Example ($`T = 2`$, $`d_h = 2`$):** Given

```math
Q = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 1.0 \end{bmatrix}, \quad K = \begin{bmatrix} 1.0 & 0.5 \\ 0.0 & 1.0 \end{bmatrix}, \quad V = \begin{bmatrix} 0.2 & 0.8 \\ 0.6 & 0.4 \end{bmatrix}
```

```math
\frac{QK^\top}{\sqrt{2}} + M_{\text{causal}} \approx \begin{bmatrix} 0.707 & -\infty \\ 0.707 & 0.707 \end{bmatrix} \xrightarrow{\text{row softmax}} A = \begin{bmatrix} 1.0 & 0.0 \\ 0.5 & 0.5 \end{bmatrix} \implies A V = \begin{bmatrix} 0.2 & 0.8 \\ 0.4 & 0.6 \end{bmatrix}
```

**Example in `generate`:** Starting from `idx = [[0]]` (`<START>`), `generate` runs the model, takes the last time-step logits `logits[:, -1, :] / temperature`, optionally keeps only `top_k` values, applies `softmax`, and samples the next character index via `torch.multinomial` until `0` (`<END>`) is sampled.
### Usage

The included `names.txt` dataset, as an example, has the most common 32K names takes from [ssa.gov](https://www.ssa.gov/oact/babynames/) for the year 2018. It looks like:

```
emma
olivia
ava
isabella
sophia
charlotte
...
```

Let's point the script at it:

```bash
$ python makemore.py -i names.txt -o names
```

Training progress and logs and model will all be saved to the working directory `names`. The default model is a super tiny 200K param transformer; Many more training configurations are available - see the argparse and read the code. Training does not require any special hardware, it runs on my Macbook Air and will run on anything else, but if you have a GPU then training will fly faster. As training progresses the script will print some samples throughout. However, if you'd like to sample manually, you can use the `--sample-only` flag, e.g. in a separate terminal do:

```bash
$ python makemore.py -i names.txt -o names --sample-only
```

This will load the best model so far and print more samples on demand. Here are some unique baby names that get eventually generated from current default settings (test logprob of ~1.92, though much lower logprobs are achievable with some hyperparameter tuning):

```
dontell
khylum
camatena
aeriline
najlah
sherrith
ryel
irmi
taislee
mortaz
akarli
maxfelynn
biolett
zendy
laisa
halliliana
goralynn
brodynn
romima
chiyomin
loghlyn
melichae
mahmed
irot
helicha
besdy
ebokun
lucianno
```

Have fun!

### License

MIT
