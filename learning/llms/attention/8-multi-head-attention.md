Multi-Head Attention (MHA, Transformer 2017): run several causal attention heads in parallel, place their outputs side by side, mix them with W_out, and compute all heads in one matrix multiplication
Previous: [Causal Attention](7-causal-attention.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - One head = one softmax row per token = one way of looking. Several heads = several independent looks.
> - Concatenate head outputs, then **mix with $W_{out}$** so the heads can interact.
> - $h \times \text{head\_dim} = d$ (GPT-2: 12 × 64 = 768).
> - Don't loop: one big $W_q$, then `view` + `transpose(1, 2)` makes heads a batch axis, so scores are (B, h, T, T).
> - Attention by itself ignores word order, which motivates position embeddings.

# 0. Recap: lecture 7
- **Causal mask:** −∞ in the upper triangle before softmax ($e^{-\infty}=0$), so each token sees only itself and the past.
- **Attention dropout** (training only): drop weights with probability $p$ and scale the survivors by $1/(1-p)$.
- Pipeline: project → score → scale by $\sqrt{d}$ → mask → softmax → dropout → multiply by V. That is ==**one** head. Today we run several.==

![multi head attention 01 lecture7 pipeline](attachments/multi-head-attention-01-lecture7-pipeline.png)

# 1. Where it sits on the map
**Category 3 – Heads and KV** (==how heads are arranged and how big the KV cache is==). MHA is the first member. MQA, GQA and MLA come later as other answers to the same question.
- **Staircase, step 4 of 4:** simplified (L5) → trainable $W_q, W_k, W_v$ (L6) → causal (L7) → **multi-head (today)**. This completes GPT's attention block.
- The goal is unchanged: ==**N input tokens in → N context vectors out**, at the same width as the input.==

![multi head attention 02 attention map](attachments/multi-head-attention-02-attention-map.png)

---

# 2. Why one head is not enough
- "The dog chased the ball, but it could not catch it." The last "it" needs to know **which noun** it is (ball), **which verb** acts on it (catch), and which clause it sits in.
- ==One head gives "it" **one** row of softmax weights==, so one weighted average must answer every question at once. The result is a ==blurry compromise==.
- With several heads, each has its own $W_q, W_k, W_v$, so ==each produces its **own** weights and its own context vector==. Head 1 can look at "ball" and head 2 at "catch".
- "One question per head" is only an intuition, but attention maps of trained models do show specialised heads.

> [!example] In plain words
> Ask one friend to summarise a film's plot, music and acting in a single sentence and you get mush. Ask three friends, one per topic, and then combine their answers. A single softmax row is that one sentence: weights that sum to 1 can't put 100% on "ball" *and* 100% on "catch". Separate heads each get their own 100% to spend.

![multi head attention 03 why several heads](attachments/multi-head-attention-03-why-several-heads.png)

# 3. The idea: heads in parallel, outputs side by side
- Toy setup: X is **6×6** (6 tokens, 6 dims). Two heads, each projecting into **3** dims.
- Head 1 ($W_{q1}, W_{k1}, W_{v1}$, each 6×3) gives $Z_1$ (6×3). Head 2 gives $Z_2$ (6×3).
- So each token now has **2 context vectors** (one per head). ==Concatenate along the feature axis==: $[Z_1 \,|\, Z_2]$ = **6×6**, one 6-dim context vector per token again.

![multi head attention 04 heads in parallel](attachments/multi-head-attention-04-heads-in-parallel.png)

# 4. The missing step: mix with $W_{out}$
- After concatenation, dims 1–3 of each row come only from head 1 and dims 4–6 only from head 2. The halves sit next to each other but ==**never interact**==, and the head order is an arbitrary label.
- Fix: multiply by a learned **$W_{out}$** (d×d, here 6×6). ==Every output number now uses all 6 inputs==, so it combines what both heads found ("the ball that could not be caught").
- $W_{out}$ depends only on the embedding width, not on the number of tokens: 12 tokens × 6 dims → (12×6)(6×6) = 12×6.
- After mixing, rows still map to tokens, but dims no longer map to heads.

$$\text{MHA}(X) = \text{concat}(\text{head}_1,\dots,\text{head}_h)\,W_{out}$$

> [!tip] Intuition
> - $\text{head}_i$: a full causal attention with its own $W_{q_i}, W_{k_i}, W_{v_i}$, so it can learn its own pattern of who-looks-at-whom.
> - concat: stacks the heads' findings side by side per token (T × head_dim each → T × d). Rows stay tokens.
> - $W_{out}$: each output column is a learned weighted sum over *all* concatenated columns, which is how head 1's "ball" and head 2's "catch" become one combined feature.
> - Without $W_{out}$, the next layer would receive head blocks in a fixed, arbitrary order with no cross-talk.
> - Hook: **many experts report, $W_{out}$ writes the joint summary.**

![multi head attention 05 w out mixing](attachments/multi-head-attention-05-w-out-mixing.png)

# 5. The dimension rule
- ==**number of heads × head_dim = width**==, so $\text{head\_dim} = d / h$.
- Check: 6 tokens, d = 12, 4 heads → head_dim 3 → four 6×3 outputs → 6×12.
- **GPT-2 small:** 768 = 12 × 64. **GPT-3:** 12,288 = 96 × 128.
- This split is a convention, not a law. Each head could use the full width, but ==compute would blow up.==

> [!tip] Intuition
> - $d/h$: the model's width is a fixed budget, shared out among the heads. Concatenating $h$ slices of size $d/h$ lands back at exactly $d$, so the block's output fits the residual stream.
> - Parameter cost stays the same for any $h$: $W_q, W_k, W_v, W_{out}$ are still $d \times d$, i.e. $4d^2$ (2,359,296 for GPT-2 small, without biases). More heads means thinner heads, not a bigger model.
> - If each of GPT-2's 12 heads used the full 768 width, those projections would need 12× the parameters.
> - Hook: **split the width, don't multiply it.**

---

# 6. Implementation 1: loop over heads
- Take lecture 7's causal head unchanged and make one copy per head (`nn.ModuleList`), each with its own random $W_q, W_k, W_v$ ($d_{in}=6 \to d_{out}=3$).
- Run the copies one after another and `torch.cat` the outputs along the last (feature) dim. Input (2, 6, 6) → each head (2, 6, 3) → concat (2, 6, 6).
- Here ==`d_out` means the **QKV width of one head**==, not the block's output width. The batch is the same 6 tokens ("Dream big and work for it") stacked twice, so B = 2.

![multi head attention 06 loop over heads](attachments/multi-head-attention-06-loop-over-heads.png)

# 7. Why the loop is slow
- Timed in Colab for one forward pass: **2 heads ≈ 0.001 s, 400 heads ≈ 0.08 s, 4000 heads ≈ 0.9 s.**
- ==Most of the time is **waiting**==: every separate call has a fixed overhead (Python, starting GPU work), and head 2 waits for head 1.
- GPT-3 has 96 heads in each of 96 layers, so this does not scale. Fix: ==pack all heads into **one** large multiplication.==

![multi head attention 07 loop timing](attachments/multi-head-attention-07-loop-timing.png)

> Note: these timings are machine-dependent. In the video run, 2 heads took ~0.003 s.

---

# 8. Implementation 2: the weight split
- Place $W_{q1}$ and $W_{q2}$ side by side to get one **$W_q$ (6×6)**. Then $Q = XW_q$ (6×6): its first 3 columns **are** $Q_1$ and its last 3 **are** $Q_2$. The same applies to K and V.
- The arithmetic is the same: $2 \times (6\times6 \,@\, 6\times3) = 216$ multiplications vs $1 \times (6\times6 \,@\, 6\times6) = 216$. The win is ==**one call instead of h calls**==, with all columns computed in parallel on the GPU.
- This is concatenation of **weights**, not the concatenation of **outputs** from section 3.
- Then `view` splits the last axis into (heads, head_dim): (6, 6) → (6, 2, 3). ==No data moves.==

> [!tip] Intuition
> - Each column of $Q = XW_q$ depends only on the matching column of $W_q$. So gluing $W_{q1}$ and $W_{q2}$ side by side gives $Q_1$ and $Q_2$ side by side, column for column.
> - 216 = 6 rows × 6 inner × 3 cols × 2 heads = 6 × 6 × 6. Same work, but one GPU launch instead of two, so no waiting in line.
> - `view` only changes how the same memory is indexed ("read these 6 numbers as 2 groups of 3"), so it is free.
> - Hook: **glue the weights, then cut the result along the seam.**

![multi head attention 08 weight split](attachments/multi-head-attention-08-weight-split.png)

# 9. Why transpose(1, 2) before $QK^\top$
- `Q @ K.T` ==multiplies only the **last two axes**. Every axis in front is treated as batch.==
- After the view, Q is (B, T, h, hd) = (2, 6, 2, 3). Transposing the last two axes of K gives (2, 6, 3, 2), and the product is **(2, 6, 2, 2)**: heads compared with heads, which is wrong.
- After `transpose(1, 2)`: Q is (2, **2, 6**, 3) and $K^\top$ is (2, 2, 3, 6), so scores are ==**(2, 2, 6, 6)**==. That is one 6×6 token-by-token matrix per head per sequence: 4 matrices in one call.

> [!example] In plain words
> Matrix multiply is a machine that compares *rows of the second-to-last axis* with each other. Before the transpose, that axis is "heads", so it compares head 1 with head 2 inside one token, which means nothing. Swapping axes 1 and 2 moves "tokens" into that slot and pushes "heads" out front, where they act like extra batch items. Now each head compares tokens with tokens, separately.

![multi head attention 09 transpose 1 2](attachments/multi-head-attention-09-transpose-1-2.png)

# 10. Every tensor shape, input to output
1. Input X: (2, 6, 6) = (batch, tokens, width)
2. Project: $XW_q$ → (2, 6, 6). The same for K and V.
3. View: → (2, 6, 2, 3)
4. transpose(1, 2): → (2, 2, 6, 3)
5. Scores $QK^\top$: (2, 2, 6, 3) @ (2, 2, 3, 6) → (2, 2, 6, 6). Scale by $\sqrt{\text{head\_dim}}$, mask, softmax (and dropout). None of these change the shape.
6. Context = weights @ V: (2, 2, 6, 6) @ (2, 2, 6, 3) → (2, 2, 6, 3)
7. transpose(1, 2) back: → (2, 6, 2, 3)
8. Merge the last two axes, then multiply by $W_{out}$: (2, 6, 6) @ (6, 6) → **(2, 6, 6)**

> [!tip] Intuition
> - Why $\sqrt{\text{head\_dim}}$ and not $\sqrt{d}$? Each score is a dot product over one head's 3 (or 64) numbers, not over the full width, so the variance to cancel is that of head_dim terms.
> - Steps 3–4 and 7–8 are mirror images: split and transpose in, transpose back and merge out.
> - The transpose before merging is needed so that each token's head slices sit next to each other in memory again (in code, `.contiguous()` before `view`).
> - Hook: **(B, T, d) → (B, h, T, hd) → attend → (B, T, d).**

![multi head attention 10 all shapes](attachments/multi-head-attention-10-all-shapes.png)

- In code, a boolean `torch.triu` mask (True above the diagonal) marks where −∞ goes.

# 11. The final recipe and class
**==Project → split → attend → merge → mix.==** ==Heads act as part of the batch, so all attend at once.== $W_{out}$ (`out_proj`, $d_{out}\times d_{out}$) blends them. 6 dims in, 6 out, no Python loop.
- The `MultiHeadAttention` class uses `W_query = Linear(d_in, d_out)`, **not** `(d_in, head_dim)`. ==Heads exist only through the view.== Its output matches the loop version exactly.

![multi head attention 11 five step recipe](attachments/multi-head-attention-11-five-step-recipe.png)

![multi head attention 12 summary card](attachments/multi-head-attention-12-summary-card.png)

---

# 12. Teaser: attention ignores word order
- "All dogs are animals" vs "All animals are dogs" have the same 4 tokens and the same vectors. Without position information, (unmasked) attention gives each word the same output in both sentences. ==Shuffle the inputs and the outputs shuffle the same way.==
- One is true and the other false, so ==the model must be told where each token sits==. Homework: shuffle the rows of X in the notebook and compare outputs.

> [!example] In plain words
> Attention treats the sentence like a bag of name tags: each token compares itself with every other tag, but no tag says where it stands in the line. Swap two tokens and they simply swap outputs. (With the causal mask the row order does matter a little, since it decides who can see whom, but word-to-word scores still carry no position.)

![multi head attention 13 word order](attachments/multi-head-attention-13-word-order.png)

---

> [!question] Interview questions
> **Q1. Why several heads of width $d/h$ instead of one head of width $d$?**
> A softmax row sums to 1, so one head gives each token one convex mix of values. $h$ heads give ==$h$ independent attention distributions at the same parameters and FLOPs==, e.g. one head on the noun and one on the verb.
>
> **Q2. How many parameters and FLOPs does an MHA block cost, and how does that change with $h$?**
> Parameters are $4d^2$ (+ $4d$ biases), which is 2,359,296 for GPT-2 small. Projections cost $\approx 4Td^2$ multiply-adds and attention costs $\approx 2T^2d$ ($h \cdot T^2 \cdot d/h$ each for $QK^\top$ and $AV$). ==Neither depends on $h$==, because more heads just means thinner heads.
>
> **Q3. Why scale by $\sqrt{\text{head\_dim}}$, not $\sqrt{d}$?**
> Each score is a dot product over $d_h$ terms. With unit-variance components, $\text{Var}(q\cdot k) = d_h$ (std 8 at $d_h = 64$). Dividing by ==$\sqrt{d_h}$ restores unit variance==, so softmax doesn't saturate into near one-hot rows with vanishing gradients.
>
> **Q4. Is $W_{out}$ just a mixing layer added after the heads?**
> Split $W_{out}$ into $h$ row blocks $W_O^i$ ($d_h \times d$). Then $\text{concat}(Z_1..Z_h)W_{out} = \sum_i Z_i W_O^i$, so ==each head writes its own projection into the residual stream and the outputs add==. Per head, $W_V^i W_O^i$ is a rank-$\le d_h$ $d\times d$ map, kept factored because full $d\times d$ per head would cost $h\,d^2$ parameters instead of $2d^2$.
>
> **Q5. Why `view` to (B, T, h, hd) then `transpose(1, 2)`, rather than `view(B, h, T, hd)` directly?**
> The direct view runs without error but ==silently gives each "head" a mix of different tokens' features== (head 0 gets token 0's dims 0–2, then token 0's dims 3–5 as if it were token 1). The last axis must be split per token first and then moved. After attention, call `.contiguous()` (or `reshape`) before merging back.
>
> **Q6. What is MHA's memory bottleneck at inference, and with what numbers?**
> The ==KV cache: $2 \cdot L \cdot h \cdot d_h \cdot$ bytes per token==. Llama-2-7B (MHA, 32 layers, 32 × 128, fp16) needs 0.5 MiB per token, so 2 GiB for one 4K-token sequence. In training, the $(B, h, T, T)$ score tensor is the problem, which FlashAttention avoids by never materialising it.
>
> **Q7. How do modern LLMs arrange heads today?**
> Query heads stay many, but ==K/V heads are shared or compressed==. Llama-3-8B uses GQA (32 query heads, 8 KV heads, $d_h = 128$), so its cache is 4× smaller (128 KiB per token). DeepSeek-V2/V3 use MLA, which caches a low-rank latent. $d_h \approx 128$ is fixed, and $h\cdot d_h = d$ isn't required (Gemma-7B: $d = 3072$, 16 heads × 256).

# Recap
- **One head = one set of weights = one way of looking.** Several heads, each with its own $W_q, W_k, W_v$, can each learn their own pattern.
- **Concatenate** the head outputs along the feature axis: $h \times \text{head\_dim} = d$ (two 6×3 → 6×6, GPT-2 768 = 12 × 64, GPT-3 12,288 = 96 × 128).
- **$W_{out}$ mixes** the concatenated heads so every output feature uses every head.
- **Looping** over heads is correct but slow (4000 heads ≈ 1 s), because the heads wait in line.
- **Weight split:** one big $W_q, W_k, W_v$, then `view` + `transpose(1, 2)` so scores are (B, h, T, T). One call, same output as the loop. Shapes go (2, 6, 6) → (2, 2, 6, 3) → (2, 2, 6, 6) → back to (2, 6, 6).

**Next ([Position Embeddings](9-position-embeddings.md)):** attention has no sense of word order, so position information has to be injected. The lecture covers learned, sinusoidal and rotary (RoPE) position embeddings, among others.

# Resources:
1. Video: https://www.youtube.com/watch?v=IOmg660SvmM (Vizuara, The Attention Family, Lecture 8)
2. Slides: https://lecture8-attention-mechanisms.vercel.app
3. Colab: https://colab.research.google.com/drive/1WVYWQh4YcjQq-kPDi1Hug-KYDud-bDkK
4. Paper (multi-head attention): https://arxiv.org/abs/1706.03762
