Causal (Masked) Self-Attention: blank out the upper triangle of the score matrix so every token sees only itself and the past, the attention inside GPT
Previous: [QKV Self-Attention](6-qkv-self-attention.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - Training must imitate inference: a token may use only itself and the past.
> - The weight matrix becomes lower-triangular, and every row still sums to 1.
> - Mask with −∞ on the **scores**, *before* softmax: $e^{-\infty}=0$ does the job in one step.
> - Order: scale → mask → softmax → dropout → × V.
> - Attention dropout scales survivors by $1/(1-p)$ so the expected weight is unchanged, and it is used in training only.

# 0. Recap: lecture 6
- $W_q, W_k, W_v$ project each input token into a query, a key and a value. Queries meet keys to give scores, softmax turns them into weights, and the weights mix the values.
- $\text{Attention}(Q,K,V) = \text{softmax}(QK^\top/\sqrt{d})\,V$. In one phrase: **==context vector = attention-weighted sum of value vectors==**. Today's lecture keeps coming back to that phrase.

> [!tip] Intuition
> - $QK^\top$: every query is dotted with every key, giving one "how relevant is token j to token i" score per pair. The transpose lines keys up as columns so one matrix product does all pairs.
> - $/\sqrt{d}$: a dot product of $d$ random unit-variance numbers has spread $\sqrt{d}$ (≈ 8 for $d=64$). Dividing brings it back to ~1, so softmax does not saturate.
> - softmax: `exp` makes every score positive and stretches the gaps between scores; dividing by the row sum makes the row a probability split.
> - $\times V$: the weights decide *how much* of each token's value to blend in.
> - Hook: **score → share → blend.**

- 5 input tokens in → 5 context vectors out.

![causal attention 01 lecture6 recap](attachments/causal-attention-01-lecture6-recap.png)

> Note: in this recap diagram Q, K and V are drawn with 3 rows. With 5 tokens they should each have 5 rows (5×2), as the lecturer points out.

# 1. Where it sits on the map
**Category 2 – Connectivity** (==who is *allowed* to attend to whom==). ==The scoring is unchanged from L6; only the permission changes.== "Everyone sees everyone" is BERT-style. "Everyone sees only the past" is GPT-style.
- Connectivity comes back later (cross attention, axial attention, image/text models).

![causal attention 02 attention map](attachments/causal-attention-02-attention-map.png)

# 2. The staircase: step 3 of 4
Simplified (L5) → trainable $W_q, W_k, W_v$ (L6) → **masked / causal (today)** → multi-head (next). Still a ==**single head**== today.

![causal attention 03 staircase](attachments/causal-attention-03-staircase.png)

---

# 3. Why hide the future
- **Inference:** an LLM writes one token at a time. At "Dream big and", the words "work for it" don't exist yet, so it has no keys or values for them.
- **Training:** the whole sentence "Dream big and work for it" is available, so all 6 value vectors can be computed.
- If training let the position for "and" mix in the values of "work", "for" and "it", the answer to "predict the next word" would be sitting in the input. ==The model would learn to cheat and then fail at inference.==
- **Rule:** ==training must imitate inference.== Each position may only use tokens ==**up to and including itself**==.

> [!example] In plain words
> It is like practising for an exam with the answer key taped to the next page. You score 100% in practice and then fail the real exam, where the next page is blank. The mask tears out the next page during practice, so training looks exactly like the real test.

![causal attention 04 no peeking](attachments/causal-attention-04-no-peeking.png)

# 4. The rule is a triangle
- We don't delete value vectors. We set the **attention weights** for future tokens to **0**, which has the same effect.
- So the weight matrix becomes ==**lower-triangular**==: everything above the diagonal is 0, and ==**every row still sums to 1**==.
- On the 6×6 example:
  - Row 1 "Dream": $z_1 = 1.00\,v_1$, so only itself.
  - Row 2 "big": $z_2 = 0.48\,v_1 + 0.52\,v_2 + 0\cdot v_3 + \dots$
  - Row 3 "and": 0.33, 0.37, 0.30. Each row down sees one more word.
  - The last row ("it") sees everything, the same as unmasked attention.

> [!tip] Intuition
> - Row $i$ = the query token, column $j$ = the key token. "Future" means $j > i$, which is exactly the region **above** the diagonal.
> - The diagonal stays, because a token is allowed to look at itself.
> - Rows must still sum to 1, because each row is still a weighted *average* of values. Only the set of allowed values shrinks.
> - Hook: **row = reader, column = what it reads; you can't read pages to your right.**

![causal attention 05 causal triangle](attachments/causal-attention-05-causal-triangle.png)

---

# 5. Attempt 1: softmax, zero the future, renormalize
1. Apply softmax to the full score matrix, so each row sums to 1.
2. Zero the upper triangle (multiply by a lower-triangular matrix of ones). Now the rows sum to less than 1.
3. Divide each row by its new row sum, so the rows sum to 1 again.
- It works, and the numbers come out right. The lecture's objection is that the softmax denominator $\sum_k e^{q_i\cdot k_k}$ was computed using the **future keys**: ==the future is calculated first and then thrown away.==

![causal attention 06 zero then renormalize](attachments/causal-attention-06-zero-then-renormalize.png)

> Note: after renormalizing, the full-row denominator cancels out. The result is $e^{x_j}/\sum_{k\le i} e^{x_k}$, which is exactly what the −∞ route gives (checked in Python). So no future information survives in the final weights. The real costs are wasted exponentials and a second pass over the matrix.

> [!tip] Intuition
> - Softmax of row $i$ is $e^{x_j}/\sum_{\text{all }k} e^{x_k}$. Zeroing then renormalizing divides top and bottom by the same full sum, which cancels and leaves $e^{x_j}/\sum_{k\le i} e^{x_k}$.
> - So attempt 1 is *correct* but *wasteful*: it pays for exponentials of future scores and then cancels them.
> - Hook: **same answer, extra trip.**

# 6. Attempt 2 (the standard): −∞ *before* softmax
- Write $-\infty$ into every future position of the ==**score** matrix (not the weight matrix)==, then apply softmax.
- $e^{-\infty} = 0$, so ==the future adds nothing to the numerator **or** the denominator.==
- Example: scores [2, 3, 5] where only the first is in the past → [2, −∞, −∞] → softmax → **[1.00, 0, 0]** in one step. No patching needed.
- Whiteboard version: "The cat sat on the → mat". Row $q_1$ keeps only $q_1\cdot k_1$, and $k_2$–$k_5$ are −∞. Row $q_2$ keeps $k_1, k_2$, and so on.
- **Clean on both sides:** future **keys** never enter the weights, and future **values** get weight 0 in the mix.

$$\text{CausalAttn}(Q,K,V) = \text{softmax}\!\left(\frac{\text{mask}(QK^\top)}{\sqrt{d}}\right)V,\qquad \text{mask}_{ij} = -\infty \text{ if } j>i$$

> [!tip] Intuition
> - $\text{mask}(\cdot)$ acts on **scores**, because scores are the only place where a value can be made to vanish *through* softmax.
> - Why −∞ and not 0? A score of 0 gives $e^0 = 1$, a perfectly normal weight, so the future would still get attention. Only $-\infty$ gives $e^{-\infty} = 0$.
> - Because the zero comes out of the exponential itself, the denominator automatically sums only over the past. No renormalizing is needed.
> - In practice a large negative number (or `-inf`) is used, since $e^{\text{huge negative}}$ underflows to exactly 0.
> - Hook: **0 means "neutral", −∞ means "doesn't exist".**

> [!example] In plain words
> Scores [2, 3, 5] unmasked give weights ≈ [0.04, 0.11, 0.84], so the future word would grab most of the attention. Masking with 0 instead, [2, 0, 0], would still hand about 11% to each future word. Only [2, −∞, −∞] gives [1, 0, 0]: the future words are not just quiet, they are absent.

![causal attention 07 minus inf before softmax](attachments/causal-attention-07-minus-inf-before-softmax.png)

# 7. One-line implementation
```python
mask = torch.triu(torch.ones(n, n), diagonal=1).bool()   # True above the diagonal
w = torch.softmax(scores.masked_fill(mask, -torch.inf) / d_k**0.5, dim=-1)
```
- `triu(..., diagonal=1)` gives the ==strictly-upper triangle, which is exactly where the future is==. `masked_fill` writes −∞ there.
- Scaling and masking can happen in either order, because $-\infty/\sqrt{d}$ is still $-\infty$.

---

# 8. Dropout: the general idea
- During training, randomly switch off units so ==the network can't rely on any single one== (which reduces overfitting).
- Example: 3 neurons feeding 1, with $p = 1/3$. Dropping one leaves only about 2/3 of the output, so the survivors are scaled by $\tfrac{1}{1-p} = 3/2$.
- ==**Training only.**== At inference, dropout is off and every unit is used.

# 9. Attention dropout
- The order matters: ==**mask → softmax → dropout**==. Dropout only ever hits the lower triangle, because the future is already 0.
- Each weight is zeroed with probability $p$. On average a fraction $p$ is dropped, but the exact count varies from step to step. Survivors are multiplied by $1/(1-p)$.
- At $p = 0.5$ (×2): the row for "work", [0.24, 0.27, 0.22, 0.27], becomes **[0, 0.54, 0.44, 0]**. "Dream" 1.00 → 2.00, and "and" [0.33, 0.37, 0.30] → [0.66, 0, 0.60].
- Purpose: ==stop the model leaning on one token-to-token connection.==
- After dropout a row no longer sums to 1. It only does so **on average**.

> [!example] In plain words
> Think of a student who always asks the same friend for help. If that friend is randomly "absent" on some days, the student learns to ask others too. Attention dropout randomly hides some links (e.g. "work → big") so each token learns to gather context from several words, not one favourite.

![causal attention 08 attention dropout](attachments/causal-attention-08-attention-dropout.png)

# 10. Why survivors are scaled by 1/(1−p)
- Follow work → big = 0.27 at $p = 0.5$. Half the time it is 0, half the time it is 0.54, so on average it is $(0 + 0.54)/2 = 0.27$. That is exactly what inference sees with dropout off.
- Without the rescale, the average would be 0.135. Attention would then arrive ==twice as strong at inference== as anything seen in training.
- In general: $\mathbb{E}[\tilde w] = (1-p)\cdot\tfrac{w}{1-p} = w$.

> [!tip] Intuition
> - $(1-p)$: the chance a weight survives. $\tfrac{w}{1-p}$: its boosted value when it does. A dropped weight contributes 0.
> - Multiply chance × value and the $(1-p)$ cancels, leaving exactly $w$: ==the expected weight is unchanged==.
> - Why care? Inference uses all weights unscaled. Training must see the same *average* signal, or the next layer is calibrated to the wrong size.
> - Rescaling in training (not at inference) means inference code needs no change at all. This is "inverted dropout".
> - Hook: **fewer survivors, louder survivors, same average.**

![causal attention 09 dropout rescale](attachments/causal-attention-09-dropout-rescale.png)

# 11. The complete causal pipeline
**X → (Wq, Wk, Wv) → Q, K, V → scores $QK^\top$ → ÷√d → mask (−∞ above the diagonal) → softmax → dropout (training only) → × V → Z.**
- This single head outputs 2-D context vectors. In multi-head attention (next lecture), several heads are concatenated and mixed back to the input dimension.

> [!tip] Intuition
> - Each step exists for one reason: **project** (give tokens roles), **score** (compare), **÷√d** (keep softmax soft), **mask** (forbid the future), **softmax** (turn scores into shares), **dropout** (don't over-rely), **× V** (blend).
> - Mask must come before softmax (so −∞ becomes 0), and dropout after softmax (so it acts on weights, not scores).
> - Hook: **"Project, Score, Scale, Mask, Softmax, Drop, Mix."**

![causal attention 10 causal pipeline](attachments/causal-attention-10-causal-pipeline.png)

---

# 12. Code walkthrough
- Setup: 6 tokens ("Dream big and work for it") as 3-D embeddings, projected into a 2-D query/key/value space with `nn.Linear(d_in, d_out, bias=False)`. $d$ = ==the **key** dimension, not the input dimension.==
- The notebook builds it in stages:
  1. Unmasked weights (each row sums to 1).
  2. **Naive** masking: zero, then divide by the row sum.
  3. The **−∞** route.
  4. A row-sum check: every row is 1.
  5. A dropout mask (values 0 or 2 at p=0.5) multiplied element-wise. A fixed `torch.manual_seed` makes the random mask repeatable.
- `CausalAttention(nn.Module)`: the three projections, `nn.Dropout(p)`, and the mask stored with `register_buffer`. A buffer moves to the GPU and into checkpoints with the model, but it is ==**not** a trainable parameter==. `forward`: project → `q @ k.T` → `masked_fill(-inf)` → softmax(÷√d) → dropout → `@ v`.
- Context vectors with dropout differ from those without it. That is expected in training, and dropout is off at inference.

> [!example] In plain words
> A buffer is like a ruler packed in the model's toolbox: it travels with the model (to the GPU, into the saved file), but the optimizer never tries to bend it. The mask is fixed geometry, not something to learn, so it belongs there rather than in `nn.Parameter`.

![causal attention 11 summary card](attachments/causal-attention-11-summary-card.png)

---

> [!question] Interview questions
> **Q1. Why does the causal mask let one forward pass train on $n$ predictions at once?**
> Row $i$ only mixes values $v_{\le i}$, so output $i$ is a function of tokens $1..i$ alone. With labels shifted by one, ==all $n$ next-token losses are computed in parallel== (teacher forcing), with no leak and no sequential loop.
>
> **Q2. Derive why −∞ before softmax equals "zero after softmax, then renormalize".**
> $\frac{e^{x_j}/Z_{\text{all}}}{\sum_{k\le i} e^{x_k}/Z_{\text{all}}} = \frac{e^{x_j}}{\sum_{k\le i} e^{x_k}}$, which is exactly softmax with $x_{k>i}=-\infty$. ==The full-row denominator cancels==, so the two give identical weights; −∞ just does it in one pass without wasted exponentials.
>
> **Q3. What does causality cost in compute and memory, and what do fused kernels do about it?**
> Only $n(n+1)/2$ of the $n^2$ scores are used (≈ 50.01% at $n=4096$), yet naive code computes and stores the full $n\times n$ matrix per head. FlashAttention-style `is_causal` kernels ==skip tiles entirely above the diagonal (≈ 2× fewer attention FLOPs)== and never materialise the $n\times n$ matrix, so extra memory is $O(n)$ instead of $O(n^2)$.
>
> **Q4. A row ends up fully masked (e.g. causal + padding mask on a left-padded token). What happens?**
> softmax of all −∞ is $0/0$, so ==the row becomes NaN== and the NaN spreads through later layers and the gradients. Fixes: mask with a large finite negative (e.g. `finfo(dtype).min`) instead of `-inf`, or zero out / ignore fully masked rows (excluding them from the loss).
>
> **Q5. Inverted dropout keeps $\mathbb{E}[\tilde w]=w$. What does it *not* preserve?**
> $\text{Var}[\tilde w] = w^2\,\frac{p}{1-p}$ (≈ $0.11\,w^2$ at $p=0.1$), and a row no longer sums to 1. So ==only the mean matches inference==; the train-time noise is the regulariser, and the train/inference mismatch in variance is the price.
>
> **Q6. During KV-cached decoding, do you still need the causal mask?**
> For a single new token, its one query sits at the last row and may see every cached key, so ==the mask row is all-allowed and can be dropped==. The mask still matters in prefill and chunked/speculative decoding, where several new queries need a rectangular, offset triangle against the cache.
>
> **Q7. How do modern LLMs (Llama / Qwen / DeepSeek-style) handle masking and attention dropout today?**
> GPT-2 used attention dropout 0.1, but modern pretraining configs set ==attention dropout to 0==: with huge, roughly single-epoch data, overfitting is not the bottleneck and dropout only adds noise and cost. Masking is the causal triangle in a fused kernel, often extended with document masks for packed sequences (Llama 3) or a sliding window (Mistral).

# Recap
- **Training must imitate inference.** A next-word predictor must never see the word it is predicting, so each position is blind to everything on its right.
- **The mask is a triangle:** zeros above the diagonal and rows that still sum to 1. "Dream" → 1.00, "big" → 0.48 / 0.52, and each row down gains one word.
- **Mask with −∞ before softmax.** Since $e^{-\infty}=0$, it takes one fused step, needs no renormalizing, and the future never touches the keys or the values.
- Zeroing *after* softmax and then renormalizing gives the same numbers, but it computes the future first and needs a second pass.
- **Attention dropout** comes after mask + softmax. It zeroes weights with probability $p$ and scales the survivors by $1/(1-p)$ so expected weights match inference. It is used in training only.
- Full pipeline: project → score → scale → mask → softmax → dropout → mix. That is GPT's attention, in about 20 lines.

**Next ([Multi-Head Attention](8-multi-head-attention.md)):** one head gives one set of weights, so it is one "way of looking". Multi-head attention runs several heads in parallel, each with its own $W_q, W_k, W_v$, then concatenates them, with no Python loop.

# Resources:
1. Video: https://www.youtube.com/watch?v=Dv8e0ayAikA (Vizuara, The Attention Family, Lecture 7)
2. Slides: https://lecture7-attention-mechanisms.vercel.app
3. Interactive lab: https://lecture7-attention-lab.vercel.app · Colab: https://colab.research.google.com/drive/1im86HwxSOUoF2fo93mpaUqRc7kfQRAJ4
4. Paper (masked decoder self-attention): https://arxiv.org/abs/1706.03762
5. Paper (dropout): https://arxiv.org/abs/1207.0580
