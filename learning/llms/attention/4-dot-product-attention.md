Dot-Product Attention (Luong, 2015) and Scaled Dot-Product Attention (Transformer, 2017): the score becomes a multiplication, then gets divided by √d
Previous: [Additive Attention](3-additive-attention.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - Dot-product score: $q \cdot k$. No parameters, and a whole sentence is scored in **one matmul** (Luong, 2015).
> - The dot product is a similarity: **alignment × lengths** ($\lVert q\rVert\,\lVert k\rVert \cos\theta$).
> - Its typical size grows like $\sqrt{d}$, which **saturates softmax**: winner-takes-all weights and near-zero gradients.
> - The fix: divide by $\sqrt{d}$ so the score variance is ≈ 1 at any width (Transformer, 2017).
> - **Scaled dot product → softmax → weighted average** is the score inside nearly every later mechanism.

# 0. Recap: where lecture 3 left off
- Bahdanau kept **all** the encoder states and, at every output word, let the decoder look back at them with weights α that sum to 1.
- Attention = ==**score → softmax → weighted average**==. The average is the context vector, rebuilt fresh at every step.
- The score was $f(s, h)$, and Bahdanau's f was a small neural network (additive attention).
- The recipe is fixed except ==**one box: f**==. This lecture swaps that box twice.

![dot product attention 01 recap look back](attachments/dot-product-attention-01-recap-look-back.png)

# 1. Where it sits on the map
**Category 1 – Scoring**, still. Lecture 3 placed the first member (additive). This lecture adds the other two classical answers and ==closes the category==.
- **Dot-product attention:** Luong et al., 2015 (one year after Bahdanau, ~12K citations). ==It drops the scoring network==.
- **Scaled dot-product attention:** *Attention Is All You Need*, 2017 (~260K citations). The same dot product divided by $\sqrt{d}$. It's ==the score inside Llama, DeepSeek, Kimi and every other transformer==.
- Three parts: (1) the dot product, (2) the problem in high dimensions, (3) the fix.

![dot product attention 02 attention map](attachments/dot-product-attention-02-attention-map.png)

---

# 2. Luong's question: do we even need the scoring network?
- Additive score: $e = v^\top \tanh(W_1 q + W_2 k)$. It's a whole little network with extra parameters and extra compute for every pair.
- Luong's answer: ==**just multiply.**==
$$\text{score}(q, k) = q \cdot k = \sum_{i=1}^{d} q_i\, k_i$$

> [!tip] Intuition
> - $q_i\, k_i$: compare the two vectors one feature at a time. The product is large and positive only when both vectors have a large value **of the same sign** on that feature.
> - $\sum_{i=1}^{d}$: add up the agreement over all d features, so a single number answers "how much do we agree overall?".
> - No $W$, no tanh: if q and k already live in the same space, a scoring network is extra work. The *training of the embeddings* does the job the network used to do.
> - Lab check: q = (1, 2), k = (2, 1) gives $1\cdot2 + 2\cdot1 = 4$.
> - Memory hook: additive = "ask a small network to judge the pair"; dot product = "count the agreement, feature by feature".

- ==**No learnable parameters**==, one multiplication. The two vectors meet through a *multiplication* rather than an addition, so it's also called ==**multiplicative attention**==.
- **q and k notation:** q = query (the asker) and k = key (the thing being scored). They're defined properly in the self-attention lectures. For now, think of them as two token vectors (e.g. a decoder state and an encoder state) living in the **same** d-dimensional space.

![dot product attention 03 additive vs dot product](attachments/dot-product-attention-03-additive-vs-dot-product.png)

> Aside: the Luong paper actually listed three scores: *dot* ($s^\top h$), *general* ($s^\top W h$) and *concat*. The lecture focuses on the plain dot product.

# 3. Why a dot product measures similarity
- $q \cdot k = \lVert q\rVert\,\lVert k\rVert \cos\theta$, so ==the score tracks the **angle**== between the vectors.
  - Same direction ($\cos 0 = 1$) gives a **big positive** score.
  - Perpendicular (90°) gives **zero**.
  - Opposite (180°) gives a **big negative** score.

> [!tip] Intuition
> - $\cos\theta$: the **direction** part, the real "do we mean similar things?" signal. It runs from +1 (aligned) through 0 (unrelated) to −1 (opposite).
> - $\lVert q\rVert\,\lVert k\rVert$: the **length** part. At the same angle, longer vectors give bigger scores, so the dot product is "similarity × loudness" (lecture 5 shows a word beating itself because of this).
> - Why not pure cosine? It would need an extra normalization of every vector. The plain dot product is cheaper, and length is a signal the model can learn to use.
> - Memory hook: dot product = **alignment × lengths**.

- **Semantic-space picture:** animal words (cat, dog, tiger) point one way and fruit words (apple, orange, pineapple) point another. Related words have small angles and high cosine similarity, so they get high scores.
- If training places related tokens in similar directions, =="how related are we?" becomes "multiply and add"==.
- **Why GPUs love it:** scoring every query against every key is ==a single matrix multiplication==, $S = Q K^\top$.
- Lab demo: q = (1, 2) and k = (2, 1) give $q\cdot k = 1\cdot2 + 2\cdot1 = 4$. Rotate either vector and the score peaks when they line up.

![dot product attention 04 dot product similarity](attachments/dot-product-attention-04-dot-product-similarity.png)

---

# 4. The problem: dot products grow with the dimension
- ==A dot product adds up **d terms**==. In real models d is in the hundreds, not 2.
- With random vectors (each component mean 0, variance 1), each term $q_i k_i$ has variance 1. So $\text{Var}(q\cdot k) = d$, and the typical size (standard deviation) is $\sqrt{d}$.
- ==**Grows like √d, not like d:**== about **8 at d = 64** and about **23 at d = 512** ($\sqrt{512} \approx 22.6$). Going from d = 1 to d = 64 makes the scores ~8× bigger.
- ==This matters at initialization==, when q and k are essentially random.

> [!tip] Intuition
> - Each term $q_i k_i$ is the product of two independent mean-0, variance-1 numbers, so it has mean 0 and variance $1 \cdot 1 = 1$.
> - Variances of independent terms **add**: d terms give $\text{Var}(q\cdot k) = d$.
> - Variance is in squared units, so the typical size is its square root, $\sqrt{d}$. Positive and negative terms partly cancel, which is why the size grows like $\sqrt{d}$ and not like d.
> - Simulated check (100,000 random pairs): variance ≈ 64 at d = 64 and ≈ 514 at d = 512, matching d.
> - Memory hook: a random walk of d steps ends up about $\sqrt{d}$ steps from home.

![dot product attention 05 scores grow sqrt d](attachments/dot-product-attention-05-scores-grow-sqrt-d.png)

# 5. Why big scores hurt: softmax saturation
- ==Softmax only cares about **differences** between scores==: $\alpha_i = e^{z_i} / \sum_j e^{z_j}$. If you blow up every score by the same factor, a small gap becomes a huge gap after the exponential.
- Slide example: scores [2, 4, 1, 3] give a soft mixture. **The same scores × 3** = [6, 12, 3, 9] give **0.95 on "cat"** and ~0 everywhere else. That's ==**winner-takes-all**==.

> [!tip] Intuition
> - $e^{z_i}$: exp turns any score, even a negative one, into a positive number and keeps the order (bigger score, bigger weight).
> - $\sum_j e^{z_j}$: dividing by the total makes the weights sum to 1, so each one reads as "share of attention".
> - Because $e^{a}/e^{b} = e^{a-b}$, only **gaps** matter. Adding a constant to every score changes nothing, but multiplying every score by 3 multiplies every gap by 3, and exp turns a bigger gap into a *much* bigger ratio.
> - Check: cat vs the has gap 4 − 2 = 2, ratio $e^2 \approx 7.4$ (0.64 / 0.09). After × 3 the gap is 6 and the ratio is $e^6 \approx 403$ (0.95 / 0.002).
> - Memory hook: softmax is a *soft* max. Stretch the scores and it hardens into argmax.

![dot product attention 06 softmax saturation](attachments/dot-product-attention-06-softmax-saturation.png)

> Note: the left panel's weights (0.13, 0.54, 0.06, 0.27) are off. The exact softmax of [2, 4, 1, 3] is ≈ [0.09, 0.64, 0.03, 0.24] (the lab shows this correctly). The right panel (0.95 / 0.05) is right.

# 6. The Colab experiment: one query, two keys
Setup: one query (shape 1×d), two keys (2×d), so **two scores**. The code computes softmax(raw) and softmax(raw / √d).

| d | raw scores | softmax(raw) | raw / √d | softmax(scaled) |
|---|---|---|---|---|
| 1 | 0.42, 0.24 | 0.54, 0.46 | same (√1 = 1) | 0.54, 0.46 |
| 4 | 0.94, 0.42 | 0.63, 0.37 | 0.47, 0.21 | 0.56, 0.44 |
| 1000 | 252, 258 | **0.0025, 0.9975** | 7.97, 8.16 | 0.45, 0.55 |
| 4096 | 1032, 1042 | **~4.5×10⁻⁵, ~1.0** | 16.13, 16.29 | 0.46, 0.54 |

- At d = 1 scaling does nothing, and at d = 4 it barely matters. At d = 1000+ the raw scores are ==**nearly equal** (252 vs 258), yet unscaled softmax says one key takes everything==. $e^{258}$ dwarfs $e^{252}$ by a factor of $e^6 \approx 400$.
- ==After scaling, the weights match what the raw scores actually say==: **roughly equal**.

> Note: at d = 1000 the unscaled split is 0.25% / 99.75% (said as "2%" in the video). Also, the notebook used `np.random.rand`, which is uniform on [0, 1) and *all positive*, so its raw scores grow like **d/4** (≈ 250 at d = 1000, ≈ 1024 at d = 4096), not like √d. The √d law in §4 is for zero-mean vectors. Either way, the gap between two scores grows like √d, and dividing by √d brings it back to O(1).

# 7. Why saturation kills learning
- Saturated attention weights look like **one-hot vectors**.
- **Loss intuition:** with ground truth [1, 0, 0], a confident prediction [0.99, 0.005, 0.005] has a tiny cross-entropy loss ($-\ln 0.99 \approx 0.01$), while a hesitant one [0.6, 0.2, 0.2] has a bigger loss ($-\ln 0.6 \approx 0.51$). A bigger loss means bigger gradients, and bigger gradients mean the weights actually change.
- **Early in training** the model *should* be unsure. Raw scores like 754, 728, 741, 739 are nearly tied, but unscaled softmax turns them into 99.9997% vs ~0: ==**false confidence**==, almost no loss, almost no learning.
- Scaled (d = 4096, ÷64): ≈ 31% / 20% / 25% / 24%. ==The uncertainty is preserved==.
- **Gradient view (the slide's point):** a saturated softmax barely changes when its inputs change, so its derivative is ≈ 0 and ==**almost no gradient flows back**== through the attention weights.

> [!example] In plain words
> A saturated softmax is a dimmer switch jammed at full brightness: turning the knob (changing the scores) no longer changes the light (the weights), so training gets no hint which way to turn. In numbers, the slope of a weight with respect to its own score is $\alpha(1-\alpha)$. At the scaled d = 1000 split (0.45 / 0.55) it is ≈ 0.25. At the unscaled split (0.9975) it is ≈ 0.0025, about 100× smaller.

> Note: the prediction was read out as "0.99, 0.5, 0.005", which doesn't sum to 1. The intended value is surely 0.99, 0.005, 0.005.

- **Lab, part 2:** set the scores the/cat/sat/down = 2, 4, 1, 3 and raise d. At d = 4 the weights are 0.09 / 0.64 / 0.03 / 0.24. At **d = 128** the raw scores are ~5.7× bigger (11.3, 22.6, 5.7, 17.0), and "cat" gets **1.00**.

![dot product attention 07 lab saturated d128](attachments/dot-product-attention-07-lab-saturated-d128.png)

- Tick **divide by √d** and the scores softmax sees are the same at every d, so the soft mixture comes back.

![dot product attention 08 lab scaled d128](attachments/dot-product-attention-08-lab-scaled-d128.png)

- ==The same argument applies to *any* softmax==: attention weights here, and next-token probabilities in the output layer.

---

# 8. The fix: scaled dot-product attention
$$\text{score}(q, k) = \frac{q \cdot k}{\sqrt{d}}$$

> [!tip] Intuition
> - $q \cdot k$: the same similarity as before. *What* is measured doesn't change, only its scale.
> - $\div\sqrt{d}$: undoes the $\sqrt{d}$ growth from §4, so scores have variance ≈ 1 and a typical size ≈ 1 at any d.
> - Why √d and not d: dividing a number by c divides its variance by $c^2$. So ÷√d divides the variance d by d (→ 1), while ÷d would give $1/d$ and flatten every row toward uniform.
> - It's a fixed constant, not learned: zero extra parameters, one division.
> - Memory hook: divide by the score's standard deviation, the same idea as standardizing a variable in statistics (the mean is already 0).

- ==**Why exactly √d:**== the typical score size is $\sqrt{d}$, so dividing by $\sqrt{d}$ makes the variance $d / d = 1$ at **any** dimension. ==Dividing by d would over-shrink the scores==, and not dividing leaves them growing.

> [!example] In plain words
> A wider model adds up more terms, so its scores come out "louder" for no good reason. Dividing by √d is a volume knob that turns them down by exactly the amount the width made them louder. At d = 64 that means dividing by 8, at d = 4096 by 64, and softmax always sees scores of roughly the same size.

- In matrix form (the Transformer paper writes $d_k$): $\text{Attention}(Q,K,V) = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}}\right)V$.

> [!tip] Intuition
> - $QK^\top$: Q holds one query per row and K one key per row. Transposing K turns its rows into columns, so entry (i, j) of the product is query i dotted with key j: every pair scored in one matmul.
> - $\sqrt{d_k}$: $d_k$ is the query/key dimension, the number of terms in each dot product, so it's the d that caused the growth.
> - softmax: applied row by row, so each query's weights over all keys sum to 1.
> - $\times V$: each row of weights averages the rows of V (the vectors being mixed, defined in lecture 6), giving one output per query.
> - Memory hook: **compare** ($QK^\top$), **calm down** (÷√d), **share out** (softmax), **collect** (×V).

- **Temperature connection:** $\text{softmax}(z / T)$ is the temperature knob from LLM sampling. A larger T gives a softer distribution. Dividing by √d is ==a temperature of √d chosen to cancel the growth==.

> [!tip] Intuition
> - Dividing by T shrinks every gap by T, and softmax only sees gaps, so a larger T means a softer distribution.
> - Example: [2, 4, 1, 3] at T = 1 gives ≈ [0.09, 0.64, 0.03, 0.24]; at T = 2 it gives ≈ [0.17, 0.46, 0.10, 0.28]. Same ranking, gentler split.
> - Memory hook: sampling temperature is set by hand for creativity; √d is set automatically for stability.

- With this, the full modern recipe is: ==**scaled dot-product score → softmax → weighted average**==. What's still open is **who scores whom** (category 2).

![dot product attention 09 scaled dot product fix](attachments/dot-product-attention-09-scaled-dot-product-fix.png)

# 9. Three mechanisms side by side

| | Additive | Dot product | Scaled dot product |
|---|---|---|---|
| Who / when | Bahdanau, 2014 | Luong, 2015 | Transformer, 2017 |
| Score | $v^\top \tanh(W_1 s + W_2 h)$ | $s \cdot h$ | $q \cdot k / \sqrt{d}$ |
| Vectors meet via | addition | multiplication | multiplication, rescaled |
| Parameters | extra $W_1, W_2, v$ | none | none |
| Note | invented attention | one matmul, GPU-friendly | stays healthy at any d; used everywhere |

![dot product attention 10 three mechanisms](attachments/dot-product-attention-10-three-mechanisms.png)

# 10. Category 1 is filled in
- Scoring now has its three classical members: additive (2014), dot product (2015), scaled dot product (2017).
- The category ==**reopens in 2024**== with differential, gated and sigmoid attention (lecture 18).
- From here on, ==almost every mechanism in the series uses the **scaled dot product** as its score==.

![dot product attention 11 category 1 filled](attachments/dot-product-attention-11-category-1-filled.png)

---

> [!question] Interview questions
> **Q1. Why does unscaled dot-product attention train badly at large $d_k$?**
> Logits grow like $\sqrt{d_k}$, so softmax saturates toward one-hot and its Jacobian $\partial\alpha_i/\partial z_j = \alpha_i(\delta_{ij}-\alpha_j)$ goes to ≈ 0: ==almost no gradient reaches Q and K==. Vaswani et al. suspect this is why additive attention beats *unscaled* dot product at large $d_k$.
>
> **Q2. Derive the $\sqrt{d_k}$ factor. Why not divide by $d_k$?**
> With independent $q_i, k_i$ of mean 0 and variance 1, each $q_ik_i$ has variance 1, so $\mathrm{Var}(q\cdot k)=d_k$ and ==dividing by $\sqrt{d_k}$ brings the variance back to 1== (at $d_k=128$ the std goes from ≈ 11.3 to 1). Dividing by $d_k$ gives variance $1/d_k$ and flattens every row toward uniform.
>
> **Q3. What do compute and memory cost for $\mathrm{softmax}(QK^\top/\sqrt{d_k})V$?**
> $O(n^2 d_k)$ FLOPs and an $n\times n$ score matrix per head: at $n$ = 32K in fp16 that is 2 GiB per head per layer. FlashAttention tiles Q, K, V through SRAM with an online softmax, so ==the $n\times n$ matrix is never materialized==: extra memory drops to $O(n)$, but the FLOPs stay $O(n^2 d_k)$.
>
> **Q4. "The $\sqrt{d_k}$ is there to stop exp() from overflowing." True?**
> No. Overflow is handled by subtracting the row max (softmax is shift-invariant). ==The scale controls sharpness, not overflow==: it is a fixed temperature that keeps the ranking of keys unchanged but keeps the distribution soft enough to have useful gradients.
>
> **Q5. Does $1/\sqrt{d_k}$ keep logits under control for the whole training run?**
> No, ==it only calibrates initialization==. Learned $W_Q, W_K$ can grow, so $\lVert q\rVert\lVert k\rVert$ and the logits blow up (attention-entropy collapse, loss spikes). Fixes: QK-norm, an RMSNorm on q and k before the dot product (OLMo 2, Qwen3, Gemma 3), or logit soft-capping (Gemma 2: $50\tanh(z/50)$).
>
> **Q6. What do modern LLMs actually run?**
> The same ==$\mathrm{softmax}(QK^\top/\sqrt{d_k} + \text{mask})V$==, usually with head dim $d_k = 128$ (Llama 2/3, Qwen), RoPE applied to q and k before the dot product, GQA sharing K/V across query heads, and a fused FlashAttention kernel. DeepSeek-V3's MLA scores with a 128 + 64 = 192-dim q·k (no-RoPE part + RoPE part), so it scales by $1/\sqrt{192}$.
>
> **Q7. Dot product vs additive scoring: what is the trade-off?**
> The dot product needs q and k of the same dimension, has no parameters and is ==one GEMM on tensor cores==. Additive, $v^\top\tanh(W_1q+W_2k)$, handles different dims, but its pairwise tanh needs an $n\times n\times d_a$ tensor, so it is not a single matmul and scales poorly. In Transformers the learned $W_Q, W_K$ projections supply the flexibility the plain dot product lacks.

# Recap
- **Luong's simplification:** throw away the scoring network. The score is just $q \cdot k$, with no parameters, and a whole sentence is scored in one matmul.
- **The dot product is a similarity:** big when the vectors align, 0 when perpendicular, negative when opposed.
- **The problem:** a dot product sums d terms, so its typical size grows like $\sqrt{d}$ (≈ 8 at d = 64, ≈ 23 at d = 512).
- **Big scores saturate softmax:** winner-takes-all weights, false confidence, ==a near-zero gradient, and the model stops learning==.
- **The fix:** $q \cdot k / \sqrt{d}$ keeps the score variance ≈ 1 at any d. ==It's the same knob as sampling temperature==.
- **Category 1 (scoring) is complete:** additive → dot product → scaled dot product, and the third is inside every transformer.

**Next ([Simplified Self-Attention](5-simplified-self-attention.md)):** so far one sequence attended to *another* (the translation looked at the source). Next, a sentence attends to **itself**: every word rebuilds itself as a mixture of the whole sentence, computed by hand for four words. Something to think about first: when a sentence looks at itself, who plays the asker and who gets asked?

![dot product attention 12 next self attention](attachments/dot-product-attention-12-next-self-attention.png)

# Resources:
1. Video: https://www.youtube.com/watch?v=DDxMVJnjgps (Vizuara, The Attention Family, Lecture 4)
2. Slides: https://lecture4-attention-mechanisms.vercel.app
3. Interactive lab: https://lecture4-attention-lab.vercel.app
4. Paper (dot product): Luong, Pham, Manning, *Effective Approaches to Attention-based Neural Machine Translation* (2015), https://arxiv.org/abs/1508.04025
5. Paper (scaled dot product): Vaswani et al., *Attention Is All You Need* (2017), https://arxiv.org/abs/1706.03762
