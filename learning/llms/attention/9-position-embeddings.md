Position Embeddings (learned, sinusoidal, Shaw relative, T5 relative bias): how attention gets to know word order, and where each method enters the computation
Previous: [Multi-Head Attention](8-multi-head-attention.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - Attention alone is order-blind: same tokens in any order give the same per-word outputs.
> - **Absolute** methods add a position vector to the input: a learned table (stops at training length) or sinusoids (exist for any position).
> - Absolute scores depend on $i$ and $j$ separately; **relative** methods make them depend on the distance $j-i$.
> - Shaw adds a learned **vector** per clipped distance to the **key**; T5 adds a learned **scalar** per log bucket to the **score**.
> - Rule of thumb: added to a vector → must be a vector; added to a score → must be a number.

# 0. Where it sits on the map
**Category 6 – Position** (==how attention knows token order==, and how far context can stretch). This lecture: four classic methods. Lecture 10: RoPE, ALiBi and longer context.

![position embeddings 01 attention map](attachments/position-embeddings-01-attention-map.png)

---

# 1. The problem: attention is blind to order
- "All dogs are animals" (true) vs "All animals are dogs" (false) use the **same four tokens**, so each word gets the same embedding in both sentences.
- Nothing in $W_q, W_k, W_v$, the dot product or the softmax ==looks at position==. The score between "dogs" (query) and "animals" (key) is $q_2 \cdot k_4$ in sentence 1 and $q_4 \cdot k_2$ in sentence 2, and these are the **same number**.
- Result: ==every word gets the **same output** in both sentences.== Reorder the tokens and the outputs are just reordered.

> [!tip] Intuition
> - $q_2 \cdot k_4$ and $q_4 \cdot k_2$ are equal because "dogs" has the same query vector wherever it sits, and "animals" the same key vector. The index is just a seat number the maths never reads.
> - Hook: **attention sees *who* is in the room, not *where* they sit.**

![position embeddings 02 same output no position](attachments/position-embeddings-02-same-output-no-position.png)

# 2. The fix: give every position its own vector
- ==**input = token embedding + position vector.**== The position vector lives in the same space as the token embedding (same size, e.g. 768), so they can be added element by element.
- "dogs" at position 1 and "dogs" at position 3 now give different outputs ([2.84, 3.84, 1.92] vs [3.49, 4.78, 2.41] in the slide's toy example).

> [!tip] Intuition
> - Adding (not concatenating) keeps the width at 768, so nothing downstream changes size.
> - The sum is a "stamped" token: same word, plus a mark saying which seat it is in. $W_q, W_k$ can now read that mark.
> - Hook: **word + seat number = what attention sees.**

# 3. Does the added vector turn "dogs" into another word?
- No: ==the space is **extremely sparse**==. With 10 bins per axis, filling 768-D takes $10^{768}$ points, but GPT-2 has only ~$10^5$ tokens.
- The position vector isn't small (length 3.4 vs 4.0 for a word vector). It points ==into directions word vectors barely use==, so the word moves "up", not "sideways".
- On real GPT-2 weights (2,000 words × 128 positions), the nearest word is still the original in **99.999%** of cases. Position vectors live in ~**10 of 768** directions, where word vectors put only **0.4%** of their spread.

> [!example] In plain words
> Picture words as towns spread across a flat map, and position as altitude. Lifting "dogs" 3 km into the air moves it a lot, but it is still right above the town of "dogs", not above "cats". Word and position use different directions, so they don't get confused.

![position embeddings 03 dogs stays dogs](attachments/position-embeddings-03-dogs-stays-dogs.png)

# 4. Where can position enter?
| Where | What is added | Method |
|---|---|---|
| Input embedding $x$ | a vector | learned table, sinusoidal (today) |
| Key (and optionally value) | a vector per distance | Shaw (today) |
| Query **and** key | a rotation | RoPE (lecture 10) |
| Score $q \cdot k$ | a **scalar** | T5 (today), ALiBi (lecture 10) |

- ==Anything added to a vector must be a vector. Anything added to the dot product must be a single number.==

![position embeddings 04 where position enters](attachments/position-embeddings-04-where-position-enters.png)

---

# 5. Method 1: learned absolute positions (GPT, BERT, GPT-2)
- Two lookup tables, both learned in training: **token table** 50,257 × 768 and **position table** **1,024** × 768.
- Why 1,024 rows? ==One row per **position in the context window**, not per token==, and GPT-2 reads at most 1,024 tokens.
- "dogs" at position 3 → row "dogs" + row 3, added element-wise → the 768-number input.

![position embeddings 05 gpt2 learned table](attachments/position-embeddings-05-gpt2-learned-table.png)

- **Limitation:** ==there are no rows beyond the training length.== A 1,100-token input needs positions 1024…1099, and those rows don't exist. Adding fresh rows doesn't help, because they were never trained.

![position embeddings 06 training length limit](attachments/position-embeddings-06-training-length-limit.png)

# 6. Method 2: sinusoidal positions (Attention Is All You Need, 2017)
- Use a ==**fixed formula** instead of a table==. Nothing is learned, so ==a vector exists for **any** position==, even position 5000.
$$PE(pos, 2i) = \sin\!\left(\frac{pos}{10000^{2i/d}}\right), \qquad PE(pos, 2i+1) = \cos\!\left(\frac{pos}{10000^{2i/d}}\right)$$

> [!tip] Intuition
> - $pos$ on top: the angle grows steadily with position, so each dimension pair is a hand turning around a clock as you move along the sentence.
> - $10000^{2i/d}$: the divisor grows geometrically from 1 (first pair) to almost 10,000 (last pair), so each pair turns at its own speed, from fast to very slow. 10,000 pushes the slowest period towards $2\pi \times 10000$ ≈ 62,800 positions, far longer than any context.
> - Why $\sin$ **and** $\cos$? With sin alone, two positions can collide: $\sin 2 = \sin(\pi - 2) \approx 0.91$. The cos (−0.42 vs +0.42) tells them apart. Together, (sin, cos) is a point on a circle, and every angle is a unique point.
> - Bonus: moving $k$ steps ahead rotates each (sin, cos) pair by a fixed angle, so $PE(pos+k)$ is a linear function of $PE(pos)$. That makes "k tokens later" easy for the model to learn (checked in Python).
> - Bounded values in $[-1, 1]$ keep the position mark at a steady size for every position.
> - Hook: **a clock with many hands, each ticking at a different speed.**

- Even dimensions use sin and odd dimensions use cos. Each neighbouring sin/cos pair shares the same $i$, so they share the same divisor.
- **Worked example, position 2, d = 8:** $2i/d$ = 0, 0.25, 0.5, 0.75, so the divisor = 1, 10, 100, 1000 and the angle = 2, 0.2, 0.02, 0.002.
  - Vector = [sin 2, cos 2, sin 0.2, cos 0.2, …] = **[0.91, −0.42, 0.20, 0.98, 0.02, 1.00, 0.00, 1.00]**. For small angles, sin x ≈ x.

![position embeddings 07 sinusoidal position 2](attachments/position-embeddings-07-sinusoidal-position-2.png)

- Positions 0–5 give one row each. Each sin/cos pair has $\sin^2 + \cos^2 = 1$. Cells shown as 1.00 or 0.00 are rounded and differ slightly.

![position embeddings 08 sinusoidal positions 0 5](attachments/position-embeddings-08-sinusoidal-positions-0-5.png)

# 7. Why the vectors are unique: each dimension has its own speed
- ==A larger divisor makes a dimension change more **slowly**.== The period is $2\pi \times$ divisor: dim 0 repeats every **6.3** positions, dim 2 every 62.8, dim 4 every 628, dim 6 every **6,283**.
- Fast dimensions repeat, but the slow ones haven't yet, so ==the **whole vector** is unique per position== (in a heatmap, early columns flicker and later ones fade slowly).

> [!tip] Intuition
> - Period = $2\pi \times$ divisor, because sin repeats every $2\pi$ of angle, and the angle grows by $1/\text{divisor}$ per position.
> - Hook: **like an odometer: the last digit rolls over constantly, but the full reading never repeats.**

> [!example] In plain words
> A clock's second hand alone can't tell 10:00:05 from 11:00:05. Add the minute and hour hands and the time is unique. Dim 0 is the second hand (repeats every ~6 positions), dim 6 is the hour hand (repeats every ~6,283). Read all the hands together and every position has its own "time".

![position embeddings 09 divisor sets speed](attachments/position-embeddings-09-divisor-sets-speed.png)

# 8. The catch with absolute positions
- With position added to the input, the score expands into **four terms**:
$$\big((x_i + p_i)W_q\big)\cdot\big((x_j + p_j)W_k\big) = \underbrace{x_iW_q\cdot x_jW_k}_{\text{word–word}} + x_iW_q\cdot p_jW_k + p_iW_q\cdot x_jW_k + p_iW_q\cdot p_jW_k$$

> [!tip] Intuition
> - It is just $(a+b)\cdot(c+d)$ multiplied out: content–content, content–position, position–content, position–position.
> - Term 1 is the old order-blind score. The other three are what position adds.
> - The last term uses $p_i$ and $p_j$ as two separate vectors, not their difference, so "positions 1 and 2" and "positions 101 and 102" can score differently even though both are 1 apart.
> - Hook: **absolute = "where am I and where are you?", relative = "how far apart are we?"**

- This is what fixes the dogs/animals example: the extra three terms make the two scores different.
- But the score depends on positions $i$ and $j$ ==**separately**==. Nothing forces it to depend only on how far apart the tokens are.

![position embeddings 10 score four terms](attachments/position-embeddings-10-score-four-terms.png)

---

# 9. Why relative positions?
- "dog chased" can sit at (1, 2) or (101, 102); the distance is 1 either way. ==Meaning comes from **which words are near which**==, not where the phrase sits in the window.

# 10. Method 3: relative positions (Shaw, Uszkoreit, Vaswani, 2018)
- Learn ==**one vector per distance**== (key position − query position), each the size of the q/k/v space (e.g. 384).
- Distances are ==**clipped to [−2, +2]**==: anything farther shares the ±2 vector. So only **5 learned vectors** are needed, whatever the sentence length.
- The vector is added to the **key** inside the score. The query is the origin, so it is left unchanged:
$$\text{score}_{ij} = q_i \cdot \left(k_j + a_{\text{clip}(j-i)}\right)$$

> [!tip] Intuition
> - $j - i$: the key's position measured *from the query*. Negative = to the left, positive = to the right. Only the gap matters, never the absolute seat.
> - $\text{clip}$: beyond a few tokens the exact gap matters little ("far left" is enough), and clipping keeps the table at 5 vectors for any sentence length, so it never runs out of rows.
> - $k_j + a$: the key is shifted by "how far it is from me". The query is the reference point, so it stays as it is.
> - Expand it: $q_i\cdot k_j + q_i\cdot a_{\text{clip}(j-i)}$ = the usual content score + "how much does this query like this distance".
> - Hook: **each key wears a badge saying how far it is from the reader.**

- An optional second set of distance vectors can also be added to the **value**.

![position embeddings 11 shaw clipped distances](attachments/position-embeddings-11-shaw-clipped-distances.png)

- **Example** ("Dream big and work for it"): query "it" (pos 5) → key "and" (pos 2) is −3, clipped to −2, and the score goes 0.47 → **−0.59**. Query "big" (pos 1) → "and" is +1, and the score goes 0.76 → **1.48**. ==Same key, different look per query.==

> [!example] In plain words
> "and" gets a different badge depending on who is looking: to "it" it is "2+ steps to my left", to "big" it is "1 step to my right". So the same word can be attractive to one reader and unattractive to another, purely because of distance.

![position embeddings 12 shaw key example](attachments/position-embeddings-12-shaw-key-example.png)

# 11. Method 4: relative bias (T5, Raffel et al. 2019)
- T5 = **T**ext-**T**o-**T**ext **T**ransfer **T**ransformer (five T's). It treats every task as text in, text out.
- Nothing is added to the input, key or value. ==A **learned scalar** for the distance bucket is added straight to the score==:
$$\text{score}_{ij} = q_i \cdot k_j + b_{\text{bucket}(j-i)}$$

> [!tip] Intuition
> - $q_i \cdot k_j$: the untouched content score.
> - $b$: one number, because it is added to one number. Positive = "pay more attention at this distance", negative = "pay less".
> - $\text{bucket}(\cdot)$: groups distances, with exact buckets for near tokens and wide log-spaced buckets for far ones, because 1 vs 2 tokens away matters much more than 101 vs 102.
> - Softmax turns an additive score bias into a multiplicative weight change: $+b$ on a score multiplies that token's $e^{\text{score}}$ by $e^{b}$.
> - Hook: **a learned "nearness bonus" added before softmax.**

- **32 buckets per head.** Buckets 0–15 are for keys before the query (bucket 0 = same token), and buckets 17–31 for keys after it. Bucket 16 is unused, since there's no "+0".
- Distances 0–7 get their own bucket. Farther distances share ==**log-spaced** buckets== (8–11, 12–15, 16–22, … 64–90), and everything ≥ 91 goes to the last bucket. For example, key 3 after → bucket 16 + 3 = 19, key 300 after → 31, key 200 before → 15.
- The biases are learned ==**per head**==: 10 heads → 320 learned numbers.

> [!example] In plain words
> It is like giving directions: "next door", "two doors down", "three doors down" are all different, but beyond that you say "down the street" or "across town". T5 keeps exact house numbers for the nearest 8 neighbours and then switches to rough zones. Each head learns its own preference, so one head can favour neighbours while another looks far away.

![position embeddings 13 t5 buckets](attachments/position-embeddings-13-t5-buckets.png)

- **Effect** (query "it"): biases run from −0.8 (far "Dream") to +0.6 ("it"), so the weight on "Dream" falls 0.20 → 0.08 and on "it" rises 0.18 → 0.31. ==Attention shifts toward nearby words.==

![position embeddings 14 t5 weights shift](attachments/position-embeddings-14-t5-weights-shift.png)

# 12. Demo: with vs without position vectors
- A tiny GPT trained twice on **TinyStories**: ==with position vectors the test loss is lower==, and the stories go from word salad to rough but partly coherent text (short training run).

---

> [!question] Interview questions
> **Q1. Is a Transformer with no position encoding fully order-blind?**
> Without a mask, self-attention is permutation-equivariant: permute the inputs and the outputs are permuted the same way. But ==a causal mask breaks the symmetry==: token $i$ sees exactly $i$ tokens, so decoder-only LMs with no position encoding (NoPE) still learn some position information. Encoders (BERT) get none.
>
> **Q2. Show that sinusoidal PE makes "k steps ahead" a linear map, and say why that doesn't make attention relative.**
> Per pair with frequency $\omega_i$: $\begin{bmatrix}\sin\omega_i(p+k)\\ \cos\omega_i(p+k)\end{bmatrix} = \begin{bmatrix}\cos k\omega_i & \sin k\omega_i\\ -\sin k\omega_i & \cos k\omega_i\end{bmatrix}\begin{bmatrix}\sin\omega_i p\\ \cos\omega_i p\end{bmatrix}$, a rotation that does not depend on $p$. Also $PE(p)\cdot PE(p+k) = \sum_i \cos k\omega_i$, which depends only on $k$. But the score uses $p_iW_qW_k^\top p_j^\top$, and ==an arbitrary $W_qW_k^\top$ destroys the distance-only property==, plus the two content–position cross terms (checked in Python). RoPE fixes this by rotating *after* the projection.
>
> **Q3. Why add the position vector instead of concatenating it?**
> Concat-then-project gives $[x;p]\,W = xW_1 + pW_2$, which is just an added (projected) position. Adding directly gets ==almost the same effect without widening $d_{model}$==, because in high dimensions position can occupy directions that token embeddings barely use (§3).
>
> **Q4. Compare the parameter and compute cost of learned, Shaw and T5.**
> Learned: $L_{max}\times d$ (GPT-2: $1024\times768 \approx 786$K), and a hard cap at $L_{max}$. Shaw: $(2k+1)\times d_{head}$ vectors per layer (5 × 384 = 1,920 in the note), but the term $q_i\cdot a_{j-i}$ is extra $O(n^2 d)$ work. Computing $q\cdot a_r$ for only the $2k+1$ distinct $r$ and then gathering avoids building an $n\times n\times d$ tensor. T5: ==32 scalars per head, shared across all layers== (12 heads → 384), plus a bias add on the $n\times n$ score matrix. Fused attention kernels should compute it on the fly from $j-i$ instead of storing $H\cdot n^2$ bias values.
>
> **Q5. Misconception: "sinusoidal PE extrapolates to any length because it exists for any position."**
> The vector exists, but the model never saw those position combinations in training, so ==quality degrades soon after the training length== (the ALiBi paper shows sinusoidal perplexity blowing up). Relative methods do better: T5 sends every distance ≥ 91 (in one direction) to the same final bucket, so long range looks "in-distribution", but it ends up as one coarse "far" bias.
>
> **Q6. What do modern LLMs actually use?**
> GPT-2/GPT-3 and BERT used learned absolute tables. T5/Flan-T5 use the bucketed bias, and BLOOM/MPT use ALiBi. ==Llama, Mistral, Qwen and DeepSeek use RoPE== (DeepSeek-V2/V3 use a decoupled RoPE part because of MLA's compressed KV), extended with PI/NTK/YaRN. Some recent models (e.g. Llama 4) interleave NoPE layers with RoPE layers for long context.

# Recap
- Attention alone ignores word order: "All dogs are animals" and "All animals are dogs" give every word the same output.
- **Absolute:** add a position vector to the token embedding. GPT-2 learns a 1,024 × 768 table, and the Transformer computes sines and cosines with a divisor that grows per dimension.
- The learned table stops at the training length. Sinusoidal vectors exist for any position, but the score still depends on the two positions separately.
- Adding position doesn't turn a word into another word: the space is sparse, and position vectors live in ~10 of 768 directions.
- **Relative:** Shaw adds a learned vector per clipped distance (5 vectors) to the **key**. T5 adds a learned scalar per log-spaced distance bucket (32 per head) to the **score**.
- Position can enter at the **input**, the **key** or the **score**. Rotating q and k is the next option.

**Next ([RoPE and ALiBi](10-rope-alibi.md)):** RoPE rotates q and k by position-dependent angles so their dot product depends only on the distance. ALiBi subtracts a fixed penalty × distance from the score. Also: stretching a short-context model to 128K tokens.

# Resources:
1. Video: https://www.youtube.com/watch?v=NmyR0gCByoU (Vizuara, The Attention Family, Lecture 9)
2. Slides: https://lecture9-attention-mechanisms.vercel.app
3. Colab (with vs without position vectors): https://colab.research.google.com/drive/1TKmSTApZEahX6CMY3oyY-FU7DY--qVmp
4. Paper (sinusoidal): https://arxiv.org/abs/1706.03762
5. Paper (Shaw relative positions): https://arxiv.org/abs/1803.02155
6. Paper (T5 relative bias): https://arxiv.org/abs/1910.10683
7. Paper (BERT, learned positions): https://arxiv.org/abs/1810.04805
