Simplified Self-Attention: a sentence attends to itself for the first time, with no trainable weights (q = k = v = x)
Previous: [Dot-Product Attention](4-dot-product-attention.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - Self-attention = a sentence attending to **itself**, so the weight matrix is **square** (rows = askers, columns = words being looked at).
> - Goal: turn each fixed embedding x(i) into a **context vector** z(i) that knows its sentence.
> - Same three moves as lecture 3: **score (dot product) → softmax → weighted average**.
> - All at once: $Z = \text{softmax}(XX^\top)\,X$, where X plays asker, matched and mixed at the same time.
> - Nothing is trained, so geometry alone decides: weights come out **flat**, and raw dot products reward **length** as well as direction.

# 0. Recap: lectures 2–4
- One fixed context vector broke (L2). Bahdanau looked back at all encoder states with an additive score $v^\top \tanh(W_1 h + W_2 s)$ (L3). The dot product, scaled by $\sqrt{d}$ to avoid softmax saturation, won as the score (L4).
- All of these connected **two** sequences (French looking at English). ==Today a sentence looks at **itself**==.

# 1. Where it sits on the map
**Category 1 (Scoring)** is finished (lectures 3–4). Today opens ==**Category 2: Connectivity**==, which asks ==*which tokens may attend to which*==. The first answer, and the most important one: the sequence attends to itself.

![simplified self attention 01 attention map](attachments/simplified-self-attention-01-attention-map.png)

# 2. Today's mechanism and the road ahead
- **Simplified self-attention:** score every word against its own sentence with a raw dot product, softmax, then mix. ==Nothing is learned==, so it's all computable by hand.
- Real self-attention projects x into a **query, key, value** with trained matrices. Here ==q = k = v = x== (Q/K/V come next lecture).
- Each lecture adds one idea: simplified → trainable $W_q, W_k, W_v$ → masked (causal) → multi-head.

![simplified self attention 02 staircase](attachments/simplified-self-attention-02-staircase.png)

- **Why learn a version no one uses?** ==It *is* self-attention minus one ingredient==. Once you can do it by hand, adding the trainable matrices is a small step.

---

# 3. From Bahdanau to self-attention: the matrix becomes square
- Bahdanau: rows = output (French) tokens, columns = input (English) tokens. Two sequences of different lengths give a **rectangular** matrix (really cross-attention, covered later).
- Self-attention: rows and columns are the **same sentence**, so ==the matrix is **square**==. ==Each row sums to 1== (e.g. 0.6 + 0.2 + 0.2).

![simplified self attention 03 matrix becomes square](attachments/simplified-self-attention-03-matrix-becomes-square.png)

# 4. Why bother: a fixed embedding can't know its sentence
- "The cat drank the milk because **it** was thirsty" → *it* = cat. "...because **it** was sweet" → *it* = milk.
- Yet *it* has **one** fixed embedding: it knows ==the dictionary meaning, not its sentence==. Self-attention ==**adjusts the base embedding using the context**==.

> [!example] In plain words
> An embedding is a dictionary entry: "it = a pronoun for some thing", printed once and reused everywhere. Self-attention is reading the entry *in the sentence*: you glance at the nearby words and update what "it" means here. The dictionary entry x(it) never changes; the in-context reading z(it) does.

![simplified self attention 04 fixed embedding of it](attachments/simplified-self-attention-04-fixed-embedding-of-it.png)

# 5. The goal: turn x into z
- Notation: **x(i)** is the input embedding of word i, and **z(i)** is its ==**context vector**==.
- Running sentence: *"Dream big and work for it"* (6 words). Follow **"big"**: x(2) is "big" on its own, and z(2) is "big" after absorbing the sentence. ==z(2) is a weighted mix of all six embeddings==.
- The only question: ==**how much attention should "big" pay to each word?**==

![simplified self attention 05 goal x to z](attachments/simplified-self-attention-05-goal-x-to-z.png)

---

# 6. The setup: six 3-D embeddings
| Token | x(i) | Token | x(i) |
|---|---|---|---|
| Dream | [0.72, 0.45, 0.31] | work | [0.85, 0.35, 0.60] |
| big | [0.75, 0.20, 0.55] | for | [0.55, 0.15, 0.75] |
| and | [0.30, 0.80, 0.40] | it | [0.25, 0.20, 0.85] |

- Stacked, the sentence is a **6×3 matrix X** (real models: 768+ dims, same method). Embeddings are taken as given, like a word2vec lookup table.
- **Geometry first:** Dream, big, work point one way (content words); *and*, *for* cluster elsewhere (connectors); *it* points off alone. Like fruits vs animals in semantic space, ==direction **and** length carry meaning==.

![simplified self attention 06 vectors in space](attachments/simplified-self-attention-06-vectors-in-space.png)

# 7. Step 1, Score: dot products of "big" with every word
- One score per token, so 6 scores: $\omega_{2j} = x^{(2)} \cdot x^{(j)}$. ==The first index is the asker== (big = 2), the second is the word being looked at.
- **Scores:** 0.80, 0.91, 0.61, **1.04**, 0.86, 0.70.
- **Puzzle:** big·work (1.04) is *higher* than big·big (0.91). How can any word beat a word's match with itself?

> [!tip] Intuition
> - $\omega_{2j}$: "how well does word j match big?", one raw number per word in the sentence, **including big itself** (j = 2).
> - Why a plain dot product: it's lecture 4's score with nothing learned, so we see what geometry alone does.
> - Two indices because every word asks its own question: $\omega_{ij}$ fills a 6×6 grid, and row 2 belongs to big.
> - Memory hook: **ω = raw match, α = share of attention, z = the mix.**

![simplified self attention 07 big dot products](attachments/simplified-self-attention-07-big-dot-products.png)

# 8. The answer: a dot product rewards length too
$$x^{(2)} \cdot x^{(4)} = \lVert x^{(2)}\rVert\,\lVert x^{(4)}\rVert \cos\theta$$

> [!tip] Intuition
> - $\cos\theta$: the direction (meaning) part. big and work are almost parallel (θ ≈ 6.5°, cos ≈ 0.99).
> - $\lVert x^{(2)}\rVert\,\lVert x^{(4)}\rVert$: the length part. big·big = 0.95 × 0.95 × 1, while big·work = 0.95 × 1.10 × 0.99 ≈ 1.04.
> - So another word beats big's self-match whenever its length × cos exceeds big's own length: here 1.10 × 0.99 ≈ 1.09 > 0.95.
> - Memory hook: dot product = "same direction?" × "how loud?". A loud neighbour can out-score your own echo.

- These embeddings are **not unit vectors**. Lengths: 0.90, 0.95, 0.94, **1.10** (work), 0.94, 0.91.
- big·big = 0.95² ≈ 0.91. But "work" is longer and points almost the same way as big (θ ≈ 6.5°), so its product is bigger.
- ==Raw dot products mix **direction with magnitude**==. That is one more reason we don't use raw scores directly.

![simplified self attention 08 vector lengths](attachments/simplified-self-attention-08-vector-lengths.png)

# 9. Step 2, Normalize: why softmax and not divide-by-sum
- **Scores ω** can be any size, even negative. ==**Weights α** must be positive and sum to 1==.
- **Dividing by the sum** gives negative "weights" when a dot product is negative (angle > 90°). ==**Softmax** keeps all weights positive and **amplifies the winner**==. Toy scores [1, 2, 3, 6]: divide-by-sum gives [0.08, 0.17, 0.25, 0.50], while softmax gives [0.01, 0.02, 0.05, **0.93**].
- On big's mild scores the two barely differ: divide-by-sum gives 0.16, 0.18, 0.12, 0.21, 0.17, 0.14.

> [!example] In plain words
> Take two scores, 3 and −1. Divide-by-sum gives 3/2 = 1.5 and −1/2 = −0.5: a word with "−50% attention", which means nothing as a mixing weight. Softmax gives ≈ 0.98 and 0.02: both positive, summing to 1, with the better match clearly ahead.

![simplified self attention 09 divide vs softmax](attachments/simplified-self-attention-09-divide-vs-softmax.png)

- **Weights of "big":** $\alpha_{2j} = \text{softmax}_j(\omega_{2j})$ = **0.16, 0.18, 0.13, 0.21, 0.17, 0.15** (sum = 1). "work" still leads.
- ==The distribution is **very flat** because nothing was trained==. Trainable weights are what will make it sharper.

> [!tip] Intuition
> - $\text{softmax}_j$: the softmax runs over j (the six words looked at), with the asker fixed at big.
> - exp makes every weight positive even for negative scores, and turns score gaps into ratios: a gap of g becomes a ratio of $e^{g}$.
> - Dividing by the sum makes the six weights add to 1, so z(2) will be an **average** and stays on the scale of the embeddings.
> - Why so flat: big's scores span only 0.61 to 1.04, a gap of 0.43, and $e^{0.43} \approx 1.5$, so the top weight is only ~1.5× the bottom one (0.21 vs 0.13).

# 10. Step 3, Mix: the context vector of "big"
$$z^{(2)} = \sum_{j=1}^{6} \alpha_{2j}\,x^{(j)} = 0.16x^{(1)} + 0.18x^{(2)} + 0.13x^{(3)} + 0.21x^{(4)} + 0.17x^{(5)} + 0.15x^{(6)} = [0.60,\ 0.34,\ 0.58]$$

> [!tip] Intuition
> - $\alpha_{2j}$: how much of word j goes into the new "big". The weights sum to 1, so this is a weighted **average**, not a sum that grows with sentence length.
> - $x^{(j)}$: here each word hands over its raw embedding (lecture 6 swaps this for a learned value vector).
> - j runs over all six words, including big itself (0.18 of it).
> - The result [0.60, 0.34, 0.58] is still 3-D: same space as x, but now a blend of the sentence.
> - Memory hook: lecture 3's smoothie again, except the fruits are the sentence's own words.

- These are the same three moves as in lecture 3: ==**score → softmax → weighted average**==. This time the sentence does it to itself.
- Any other word works the same way. For "Dream": compute ω₁₁…ω₁₆, softmax them to get α₁₁…α₁₆, then z(1) = Σ α₁ⱼ x(j).

![simplified self attention 10 context vector of big](attachments/simplified-self-attention-10-context-vector-of-big.png)

---

# 11. All words at once: matrix form
$$Z = \text{softmax}_{\text{row}}\!\left(X X^\top\right) X$$

> [!tip] Intuition
> - $X X^\top$: X has one word per row; the transpose puts the words in columns, so entry (i, j) is $x^{(i)}\cdot x^{(j)}$. All 36 scores in one matmul.
> - $\text{softmax}_{\text{row}}$: each row is one asker's distribution, so each row is normalized on its own.
> - The final $X$: row i of the weights averages the rows of X, giving z(i).
> - Shapes: (6×3)(3×6) → 6×6 weights, then (6×6)(6×3) → 6×3 output.
> - Memory hook: X appears **three times** because it plays all three roles (asker, matched, mixed). Q, K and V will split those roles apart.

- $X X^\top$: (6×3)(3×6) = **6×6**, all 36 dot products at once. Row-wise softmax gives the attention weights A (6×6, each **row** sums to 1).
- $A X$: (6×6)(6×3) = **6×3**, the six context vectors z(1)…z(6). ==The output has the same shape as the input==.
- This is the "Attention Is All You Need" formula $\text{softmax}(QK^\top/\sqrt{d_k})\,V$ ==with Q = K = V = X==.

![simplified self attention 11 matrix form](attachments/simplified-self-attention-11-matrix-form.png)

> Note: the speaker writes the formula with $/\sqrt{d}$ (here $\sqrt{3}$), but the slides, the code and every number shown use **unscaled** $XX^\top$. With the scaling, big's weights would be flatter still (≈ 0.165, 0.175, 0.147, 0.189, 0.170, 0.155).

# 12. The full weight matrix
- ==Fixed embeddings give fixed weights==. The "big" row matches the hand calculation.
- Four of six words (Dream, big, work, for) attend most to **work**, the longest vector. *and* and *it* attend most to themselves.
- **Symmetry:** scores are symmetric ($\omega_{12} = \omega_{21}$). ==Weights are **not** in general==, since ==each row's softmax divides by its own sum==: α₁₂ ≈ 0.174 vs α₂₁ ≈ 0.162.

> [!example] In plain words
> Both rows contain the same number, $e^{0.80}$, but each divides it by its own row total. big has stronger matches overall (e.g. 1.04 with work, 0.91 with itself), so its total is larger and the same 0.80 earns a smaller share (0.162). Dream's row is less crowded, so the same score earns more (0.174). Like the same tip being a bigger or smaller share depending on how big the bill is.

![simplified self attention 12 full weight matrix](attachments/simplified-self-attention-12-full-weight-matrix.png)

# 13. The payoff: the word moves toward its context
- Plotted together, z(2) points ≈ 13° away from x(2): ==the sentence has pulled on it==.
- Likewise x(it) is identical in the cat/milk sentences, but ==z(it) differs because the context differs==. Context vectors are what drive next-token prediction.

![simplified self attention 13 big rotates toward context](attachments/simplified-self-attention-13-big-rotates-toward-context.png)

> Note: the slide says z(2) rotated toward "work" and "Dream". In the actual numbers z(2) moves slightly toward Dream (21.4° → 20.1°) but slightly *away* from work (6.5° → 9.1°). Its biggest moves are toward "and" (47.6° → 36.2°) and "it" (36.5° → 29.7°). With weights this flat, z(2) ends up close to the sentence's average direction.

# 14. Verify in PyTorch (Colab)
```python
X = torch.tensor([[0.72,0.45,0.31],[0.75,0.20,0.55],[0.30,0.80,0.40],
                  [0.85,0.35,0.60],[0.55,0.15,0.75],[0.25,0.20,0.85]])
scores  = X @ X.T                         # 6x6
weights = torch.softmax(scores, dim=-1)   # row-wise
Z       = weights @ X                     # 6x3
```
- Notebook: magnitudes → 3D plot → big's scores (`inputs @ inputs[1]`, max 1.037) → softmax (work = 0.2059) → z(2) = [0.5982, 0.3431, 0.5794] → full matrices → payoff plot. ==`dim=-1` = softmax per row==.

# 15. What was deliberately left out
- Each word **asked**, **offered** and **handed over** its raw embedding, so ==the model couldn't *choose* what "big" looks for==. ==Geometry alone decided, hence the flat weights==. Trainable $W_q, W_k, W_v$ fix this next.

---

> [!question] Interview questions
> **Q1. Why can't attention with q = k = v = x be the final design?**
> The score is the Gram matrix $XX^\top$, so ==relevance is forced to equal embedding similarity==: it is symmetric and fixed, and a token can't look for something different from what it offers. Learned $W_q, W_k$ turn the score into a bilinear form $x_i^\top W_q W_k^\top x_j$ that can be asymmetric and task-specific; $W_v$ separates "what I hand over" from "how I'm matched".
>
> **Q2. Is a token always its own highest-scoring match? Derive the condition.**
> $x_i\cdot x_j = \lVert x_i\rVert\lVert x_j\rVert\cos\theta$ vs self $=\lVert x_i\rVert^2$, so j wins iff ==$\lVert x_j\rVert\cos\theta > \lVert x_i\rVert$==. Here work: $1.098 \times 0.994 \approx 1.09 > 0.951$ (big). For unit-norm vectors Cauchy–Schwarz makes self the maximum, which is the idea behind QK-norm / cosine attention.
>
> **Q3. Scores are symmetric ($\omega_{ij}=\omega_{ji}$). Are the weights?**
> No. $\alpha_{ij} = e^{\omega_{ij}}/Z_i$ with row sum $Z_i=\sum_k e^{\omega_{ik}}$, so ==$\alpha_{ij}/\alpha_{ji} = Z_j/Z_i$==. Here $\alpha_{12}/\alpha_{21} = 0.174/0.162 \approx 1.07 = Z_2/Z_1$: the token with the "busier" row gives a smaller share to the same score.
>
> **Q4. Why are the weights so flat, and does $1/\sqrt{d}$ help?**
> Softmax is shift-invariant, so ==only score gaps matter==: big's scores span 0.43, so max/min weight $= e^{0.43}\approx 1.54$. Dividing by $\sqrt{d}$ shrinks gaps and makes it *flatter*; its real job is keeping logit variance near 1 when $q\cdot k$ has variance $\approx d$. Sharpness comes from learned projections, not from the scaling.
>
> **Q5. Does this layer know word order?**
> No. For any permutation P, $\text{softmax}(PXX^\top P^\top)PX = P\,Z$: it is ==permutation-equivariant==, a set operation. "Dog bites man" and "man bites dog" give the same z's, just reordered, so order must be injected (RoPE on q and k in Llama, Qwen, DeepSeek).
>
> **Q6. Compute and memory cost of $\text{softmax}(XX^\top)X$?**
> $O(n^2 d)$ FLOPs and an ==$n\times n$ score matrix per head==. At n = 32K in fp16 that is $32768^2 \times 2$ B = 2 GiB per head per layer if materialized. FlashAttention tiles Q/K/V in SRAM with an online softmax, so it never stores the matrix: memory becomes O(n), FLOPs stay $O(n^2 d)$.
>
> **Q7. How does a modern LLM's attention differ from this toy?**
> Same score → softmax → weighted average, plus: learned $W_q, W_k, W_v, W_o$, $1/\sqrt{d_k}$, a causal mask, RoPE, many heads with ==shared or compressed KV (GQA in Llama 3 / Qwen; MLA in DeepSeek-V2/V3)==, and fused FlashAttention kernels. Some (e.g. Qwen3) add QK-norm to stop attention logits from growing with vector length.

# Recap
- **Self-attention is Bahdanau turned inward:** both sides are the same sentence, so the weight matrix is **square**.
- **Goal:** turn each embedding x(i) into a context vector z(i), a mix of the whole sentence weighted by how much word i attends to each word.
- **Score → softmax → weighted average**, unchanged since lecture 3. Here the score is just $x^{(i)}\cdot x^{(j)}$.
- **Raw dot products mix direction with length:** "work" (‖x‖ = 1.10) beat big·big.
- **Softmax beats divide-by-sum:** it handles negative scores and amplifies the winner. Big's weights: 0.16, 0.18, 0.13, 0.21, 0.17, 0.15 → z(2) = [0.60, 0.34, 0.58].
- **All at once:** $Z = \text{softmax}(XX^\top)X$. ==Scores are symmetric, but weights generally are not==.

**Next ([QKV Self-Attention](6-qkv-self-attention.md)):** self-attention with trainable weights. $W_q, W_k, W_v$ give each word a query, key and value. The learned projections are what can sharpen these flat weights; the $\sqrt{d}$ scaling keeps the softmax from saturating (it makes weights flatter, not sharper).

# Resources:
1. Video: https://www.youtube.com/watch?v=vQPCjniSfNU (Vizuara, The Attention Family, Lecture 5)
2. Slides: https://lecture5-attention-mechanisms.vercel.app
3. Interactive lab: https://lecture5-attention-lab.vercel.app
4. Colab: https://colab.research.google.com/drive/1yojm4UsLKyNvNPTmbY2qKZKMHPV0F4CZ?usp=sharing
5. Paper: Attention Is All You Need (Vaswani et al., 2017), https://arxiv.org/abs/1706.03762
