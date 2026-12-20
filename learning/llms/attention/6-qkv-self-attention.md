Self-Attention with Trainable Weights: three learned matrices Wq, Wk, Wv turn each embedding into a query, key and value, giving softmax(QKᵀ/√d)V
Previous: [Simplified Self-Attention](5-simplified-self-attention.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - Raw embeddings give nothing to train: the same x always produces the same scores.
> - Three learned matrices give each token three roles: **query** (what I seek), **key** (what I offer for matching), **value** (what I hand over).
> - Same recipe as lecture 5: **score q·k → ÷√d → softmax → mix the values**.
> - $\text{Attention}(Q,K,V) = \text{softmax}(QK^\top/\sqrt{d})\,V$ outputs one context vector per token, in value space.
> - The W's start random and are **learned**; √d keeps softmax soft so they can be learned.

# 0. Recap: lecture 5
- Simplified self-attention: $Z = \text{softmax}(XX^\top/\sqrt{d})\,X$. Score each pair of words with a raw dot product, softmax each row, then mix the **same** embeddings.
- Goal unchanged: turn input embeddings **x** (context-free) into context vectors **z** (one per token).
- Weakness: ==every word used its raw embedding for all three jobs== (asking, being matched, being mixed), and ==nothing was trainable==. The weights for "big" came out flat (0.13–0.21).

# 1. Where it sits on the map
Still **Category 2: Connectivity** (every token may attend to every token). Today the category 1 score (scaled dot product, L4) and category 2 (a sequence attends to itself, L5) combine into ==the mechanism real Transformers use==.

![qkv self attention 01 attention map](attachments/qkv-self-attention-01-attention-map.png)

# 2. The staircase: step 2 of 4
Simplified (L5) → **trainable $W_q, W_k, W_v$ (today)** → masked/causal (L7) → multi-head. One new idea per step, and ==today's idea is what makes attention learnable==.

![qkv self attention 02 staircase](attachments/qkv-self-attention-02-staircase.png)

---

# 3. Why raw dot products fail
- *"The dog chased the ball, but it couldn't catch it."* The first *it* means the dog, the second means the ball.
- Embeddings don't depend on position or context, so ==both *it*s have the **same x**==. Any raw dot product involving them is identical, so no amount of data can tell them apart. ==There is nothing to train==.
- Toy 3-D embeddings: it = [0.5, 0.5, 0.1], dog = [0.9, 0.1, 0.1], ball = [0.1, 0.9, 0.1].
- it · dog = 0.51 and it · ball = 0.51: a ==**tie**==, though the second *it* should prefer ball.

![qkv self attention 03 problem sentence](attachments/qkv-self-attention-03-problem-sentence.png)

# 4. The smallest fix: one learned key matrix
- Terms: the **query** is the token doing the attending (*it*); the **key** is the token being attended to (dog, ball).
- Transform only the keys with $W_k = \text{diag}(1, 2, 1)$ (zeros off the diagonal), so $k = x\,W_k$ (1×3 · 3×3 → 1×3).
- Dog stores its meaning in dim 1, ball in dim 2, and $W_k$ doubles dim 2 only: k(dog) = [0.9, 0.2, 0.1] (barely moves), k(ball) = [0.1, 1.8, 0.1].
- New scores: it · k(dog) = 0.45 + 0.10 + 0.01 = **0.56**; it · k(ball) = 0.05 + 0.90 + 0.01 = **0.96**. ==Tie broken==.
- Every entry of $W_k$ is a ==**learnable parameter**==, so ==training can find whatever stretch sends *it* to the right noun==.

> [!tip] Intuition
> - $x\,W_k$ (1×3 · 3×3): each output dimension is a weighted mix of the input dimensions. A **diagonal** $W_k$ is the simplest case: it only rescales each dimension on its own.
> - diag(1, 2, 1) means "make dim 2 count double". Ball's meaning lives in dim 2, so ball's key now speaks louder whenever it is matched.
> - The query is untouched: *it*'s 0.5 interest in dim 2 now meets 1.8 instead of 0.9, which is the whole jump from 0.51 to 0.96.
> - Why learnable matters: the loss decides which dimensions to stretch, shrink or mix. A raw $x \cdot x$ has no knob for the loss to turn.
> - Memory hook: $W_k$ is a pair of glasses the keys put on before being compared.

![qkv self attention 04 wk breaks the tie](attachments/qkv-self-attention-04-wk-breaks-the-tie.png)

# 5. Three matrices, three roles
Generalize: the query may need transforming too, and so may the content that gets mixed. Each embedding x gets three projections:
- **Query** $q = xW_q$: ==what am I looking for?==
- **Key** $k = xW_k$: ==what do I contain (my label for matching)?==
- **Value** $v = xW_v$: ==what do I hand over if someone attends to me?==
- Q, K, V share one dimension, which ==**can differ**== from the embedding dimension. (Written $xW$ or $Wx$ depending on how the shapes are laid out.)
- Much of what LLM training does is find good $W_q, W_k, W_v$.

> [!tip] Intuition
> - Same x, three different matrices: one token, three jobs, each with its own learned "view" of the embedding.
> - $W_q$ shapes what a token **searches for** and $W_k$ shapes how it **advertises** itself. Only q · k is ever computed, so q and k must have the same dimension.
> - $W_v$ is separate because what makes a word a good *match* is not always what is useful to *pass on*.
> - Memory hook: **Q = question, K = catalogue label, V = the content.**

> [!example] In plain words
> Think of a library search. The **query** is what you type ("books about dogs"). Each book's **key** is its catalogue label, used only to decide whether it matches. Its **value** is the book itself, what you actually take home. Keeping the label separate from the contents lets the model learn "how to be found" and "what to deliver" independently, which raw embeddings (one vector for all three jobs) could not.

![qkv self attention 05 three matrices three roles](attachments/qkv-self-attention-05-three-matrices-three-roles.png)

# 6. The real intuition: same recipe, transformed ingredients
- L5: score $= x_i \cdot x_j$, output $= \sum_j w_{ij}\,x_j$. All in raw embedding space.
- L6: score $= q_i \cdot k_j$, output $= \sum_j w_{ij}\,v_j$. ==Score → scale → softmax → mix is unchanged==. The vectors now live in **learned spaces** that training shapes separately for scoring and for mixing.
- So a ==**context vector is an attention-weighted sum of value vectors**==: $z_i = \sum_j w_{ij}\,v_j$.

> [!tip] Intuition
> - $q_i \cdot k_j$ replaces $x_i \cdot x_j$: the match is now computed in a learned "matching space".
> - $w_{ij}$: row i of softmax(scores / √d), so it still sums to 1 over j. It answers "how much does token i listen to token j?".
> - $v_j$ replaces $x_j$: what gets averaged lives in a separate learned "content space".
> - Memory hook: lecture 5's skeleton stays; the ingredients just go through a learned filter first.

![qkv self attention 06 same recipe transformed](attachments/qkv-self-attention-06-same-recipe-transformed.png)

---

# 7. Worked example: setup
*"The dog chased the ball"*: X is 5×3, each W is 3×2, so the projections are 2-D and **d = 2**. The W values are ==one frozen snapshot of what training would update==.

![qkv self attention 07 setup x and w](attachments/qkv-self-attention-07-setup-x-and-w.png)

# 8. Step 1: project
$Q = XW_q,\; K = XW_k,\; V = XW_v$, each (5×3)(3×2) = 5×2: five queries, five keys, five values.

> [!tip] Intuition
> - Each row of X is one word, so $XW_q$ projects all five words at once: row i of Q is $x_i W_q$.
> - In (5×3)(3×2), the inner 3 must match (the embedding dimension), and the outer 2 is our choice (the projection dimension d).
> - Three matmuls on the **same** X: identical input, three learned views of it.
> - Memory hook: a projection re-describes every word using a new, smaller set of features.

| Token | q | k | v |
|---|---|---|---|
| The | [0.82, 1.26] | [1.19, 0.94] | [1.30, 0.85] |
| dog | [1.04, 0.71] | [0.94, 1.07] | [0.67, 1.00] |
| chased | [0.96, 1.53] | [1.41, 1.11] | [1.59, 0.99] |
| the | [0.72, 0.82] | [0.73, 0.80] | [0.88, 0.65] |
| ball | [1.14, 1.63] | [1.39, 1.31] | [1.75, 1.07] |

- Pen check: q(The) = 0.5·[0.6, 0.2] + 1.2·[0.1, 0.7] + 0.8·[0.5, 0.4] = [0.82, 1.26].

![qkv self attention 08 project to qkv](attachments/qkv-self-attention-08-project-to-qkv.png)

> Note: the diagram draws Q, K, V with 4 rows; they should have 5 (the lecturer points this out).

# 9. Step 2: score, scale, softmax (follow "ball")
- "ball" is the **query**; ==every token, including itself, is a **key**==: $q_5 \cdot k_1, \dots, q_5 \cdot k_5$.
- Raw scores 2.89, 2.82, 3.42, 2.14, 3.72 → ÷ √2 → 2.04, 1.99, 2.42, 1.51, 2.63 → softmax → **0.17, 0.16, 0.25, 0.10, 0.31**.
- =="ball" attends most to itself, then to "chased"== (the verb acting on it). ==That pattern comes from the W matrices==, and training can sharpen it.
- For another token (e.g. z3), swap in its query ($q_3$) and repeat.

![qkv self attention 09 ball score scale softmax](attachments/qkv-self-attention-09-ball-score-scale-softmax.png)

# 10. Step 3: mix the values
$$z_{\text{ball}} = 0.17\,v_1 + 0.16\,v_2 + 0.25\,v_3 + 0.10\,v_4 + 0.31\,v_5 = [1.37,\ 0.96]$$

> [!tip] Intuition
> - The five weights come from step 2 and sum to 1 (0.99 here only because of rounding).
> - $v_j$: each word's value vector, its learned "what I hand over".
> - ball itself (0.31) and chased (0.25) contribute most, so z(ball) leans toward their values, [1.75, 1.07] and [1.59, 0.99].
> - The output is 2-D because $W_v$ is 3×2: the value space sets the output size.
> - Memory hook: z = what the words I listened to told me, weighted by how much I listened.

- Easy-to-miss change from L5: ==the weights mix **value vectors**, not raw embeddings==. ==What a word passes on is also learned==.
- z(ball) is **2-D** (it lives in value space), while x(ball) was 3-D.

![qkv self attention 10 mix the values](attachments/qkv-self-attention-10-mix-the-values.png)

---

# 11. Why divide by √d (recap of L4)
- For random unit-variance q and k, $\text{Var}(q\cdot k) \approx d$. Measured: ≈5 at d = 5 and ≈100 at d = 100. After dividing by $\sqrt d$, both are ≈1.
- Large scores ==**saturate**== softmax: [5, 6] → [0.27, 0.73], but [500, 505] → [0.007, 0.993]. ==One token takes all the weight and gradients die==.
- So $\sqrt d$ is a ==**variance normalizer**== that keeps softmax soft and trainable at any width.

> [!tip] Intuition
> - $\text{Var}(q\cdot k) \approx d$: each of the d products $q_i k_i$ adds variance ≈ 1, and independent variances add up.
> - Dividing a number by c divides its variance by $c^2$, so ÷√d divides the variance by d and brings it back to ≈ 1.
> - Softmax only sees gaps between scores. Big scores come with big gaps: the gap of 5 in [500, 505] gives a ratio of $e^5 \approx 148$, versus $e^1 \approx 2.7$ for [5, 6].
> - Memory hook: √d is the score's standard deviation, so dividing by it **standardizes** the scores.

![qkv self attention 11 sqrt d variance](attachments/qkv-self-attention-11-sqrt-d-variance.png)

> Note: the video says "lecture 3" for the √d derivation. It's in [Dot-Product Attention](4-dot-product-attention.md).

# 12. The formula, symbol by symbol
$$\text{Attention}(Q, K, V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d}}\right)V$$

> [!tip] Intuition
> - $QK^\top$: (n×d)(d×n) = n×n. The transpose turns each key into a column, so entry (i, j) is $q_i \cdot k_j$.
> - $\sqrt{d}$: d is the query/key dimension, the number of terms in each dot product (here √2; in code `k.shape[-1] ** 0.5`).
> - softmax: per row, so each query gets a distribution over all keys.
> - $\times V$: (n×n)(n×d_v) = n×d_v, and row i is $z_i$.
> - Memory hook: **compare** ($QK^\top$), **calm down** (÷√d), **share out** (softmax), **collect** (×V).

- **Q, K, V:** the sentence projected three ways by trainable $W_q, W_k, W_v$.
- **$QK^\top$:** every query against every key in one matmul (L5's $XX^\top$, upgraded).
- **$\sqrt d$:** variance normalizer (L4). **softmax:** row-wise, each row sums to 1 (L3).
- **× V:** every context vector in one matmul.
- This is the 2017 *Attention Is All You Need* formula. ==It outputs **context vectors** as a function of Q, K, V==.

# 13. The whole machine
X (5×3) → Q, K, V (5×2) → scores (5×5) → ÷ √d, softmax per row → weights × V → ==**Z (5×2)**, one context vector per word==.

![qkv self attention 12 whole machine](attachments/qkv-self-attention-12-whole-machine.png)

# 14. Code: Colab walkthrough and PyTorch class
- **Tie demo:** `torch.diag` builds the diagonal $W_k$. The raw scores tie at 0.51; with transformed keys they become 0.56 vs 0.96.
- **Full run:** 6 tokens "Dream big and work for it" (3-D) with random 3×2 $W_q, W_k, W_v$ (seed 123). `queries @ keys.T` gives 6×6 scores, divide by √(d_k) = √2, then `softmax(dim=-1)` so that ==**rows** sum to 1==. `attn_weights @ values` gives all context vectors; row 1 is "big".
- The reusable class (slide version):
```python
class SelfAttention(nn.Module):
    def __init__(self, d_in, d_out):
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=False)
        self.W_key   = nn.Linear(d_in, d_out, bias=False)
        self.W_value = nn.Linear(d_in, d_out, bias=False)
    def forward(self, x):
        q, k, v = self.W_query(x), self.W_key(x), self.W_value(x)
        w = torch.softmax(q @ k.T / k.shape[-1] ** 0.5, dim=-1)
        return w @ v
```
- **Where do the W's come from?** ==They start random and are learned during LLM training==. Nobody sets them by hand.

---

> [!question] Interview questions
> **Q1. Why separate $W_q$ and $W_k$ instead of one shared projection (or raw $x$)?**
> With a shared $W$, $S = XWW^\top X^\top$ is symmetric and PSD: $i$ scores $j$ exactly as $j$ scores $i$, and by Cauchy–Schwarz $s_{ij} \le \sqrt{s_{ii}s_{jj}}$, pulling tokens toward themselves. ==Separate $W_q, W_k$ make attention asymmetric==, so "it → dog" need not imply "dog → it".
>
> **Q2. "Only $W_qW_k^\top$ matters." What does that mean, and why not learn it as one matrix?**
> $q_i \cdot k_j = x_i\,(W_qW_k^\top)\,x_j^\top$: ==a bilinear form of rank $\le d_k$== (the "QK circuit"; $W_vW_o$ is the "OV circuit" that decides what gets written). Factoring costs $2\,d_{model}d_k$ instead of $d_{model}^2$ params (1.0M vs 16.8M at 4096/128), allows many low-rank heads, and gives a small $k$ to cache.
>
> **Q3. Derive the $\sqrt{d_k}$ and say why many models add QK-norm anyway.**
> Unit-variance independent entries: $\text{Var}(q\cdot k)=\sum_i \text{Var}(q_ik_i)=d_k$, so std $=\sqrt{d_k}$ (≈11.3 at $d_k=128$); ==dividing by $\sqrt{d_k}$ standardizes the logits== so softmax doesn't saturate. That only holds at init: $\|W_q\|,\|W_k\|$ can grow during training and logits blow up, so OLMo 2, Gemma 3 and Qwen3 RMS-normalize q and k (QK-norm).
>
> **Q4. Cost of one attention layer, and when does the $n^2$ term dominate?**
> Projections $Q,K,V,O$: $\approx 4nd^2$ MACs. $QK^\top$ and $AV$: $\approx 2n^2d$ MACs, plus an $n\times n$ matrix per head. ==Attention matmuls overtake the projections at $n \approx 2d$== (8192 tokens for $d=4096$). FlashAttention removes the $O(n^2)$ memory by tiling, but FLOPs stay $O(n^2)$.
>
> **Q5. Misconception: "Self-attention understands word order."**
> $\text{softmax}(QK^\top/\sqrt d)V$ is ==permutation-equivariant==: shuffle the input rows and the outputs shuffle identically, so "dog chased ball" and "ball chased dog" give the same set of context vectors. Order must be injected (today RoPE, applied to $q$ and $k$ only), plus a causal mask for decoders.
>
> **Q6. What failure mode comes from each softmax row summing to 1?**
> A query can't attend to "nothing", so ==heads dump spare weight on a sink token== (often the first token). StreamingLLM keeps those sink tokens in the cache for that reason, and gpt-oss adds a learned per-head sink logit to the softmax denominator.
>
> **Q7. How do GPT/Llama/Qwen/DeepSeek-style models implement Q, K, V today?**
> Usually one fused QKV matmul, often bias-free (Llama), with head dim 128, RoPE on q and k, and a causal mask. To shrink the KV cache, ==K/V are shared or compressed==: GQA (Llama 3 8B: 32 query heads, 8 KV heads, 4× smaller cache) or DeepSeek's MLA (cache a 512-dim latent per token and up-project it to K and V).

# Recap
- Raw dot products can't disambiguate: same token, same embedding, so it · dog = it · ball = 0.51, with nothing to train.
- One learned $W_k$ breaks the tie (0.56 vs 0.96). Generalized: $W_q, W_k, W_v$ give each word a **query** (what I seek), a **key** (what I offer for matching) and a **value** (what I hand over).
- Same recipe as L5 (score → scale → softmax → mix), but ==queries score against keys and the mix is over **values**==.
- Worked example: z(ball) = [1.37, 0.96] with weights 0.17, 0.16, 0.25, 0.10, 0.31. Projections can change dimension (3-D → 2-D).
- $\sqrt d$ keeps $\text{Var}(q\cdot k)$ near 1, so softmax doesn't saturate.
- $\text{Attention}(Q,K,V) = \text{softmax}(QK^\top/\sqrt d)\,V$, about twenty lines of PyTorch.

**Next ([Causal Attention](7-causal-attention.md)):** masked (causal) self-attention. A text-generating model must not see the future, so query 3 may only attend to keys 1–3. One triangular mask on the score matrix turns this mechanism into GPT's attention.

# Resources:
1. Video: https://www.youtube.com/watch?v=wshXBhGItkM (Vizuara, The Attention Family, Lecture 6)
2. Slides: https://lecture6-attention-mechanisms.vercel.app
3. Interactive lab: https://lecture6-attention-lab.vercel.app
4. Colab notebook: https://colab.research.google.com/drive/10DoLeN3FK9BqmCebRz3cdS5BrdEshbw2?usp=sharing
5. Paper: Attention Is All You Need (Vaswani et al., 2017): https://arxiv.org/abs/1706.03762
