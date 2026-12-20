RoPE, ALiBi and longer context: rotate q and k so the score sees only distance, subtract a distance penalty, and stretch RoPE's angles to read text longer than training
Previous: [Position Embeddings](9-position-embeddings.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - **RoPE** rotates each 2-D pair of q (at position m) by $m\theta_i$ and of k (at n) by $n\theta_i$. The score then depends only on **n − m**. Values are **not** rotated.
> - Each pair has its own speed $\theta_i = 10000^{-2i/d}$: **fast pairs** tell neighbours apart, **slow pairs** track long distances.
> - **ALiBi** adds no position vectors: score $-$ slope × distance, with a fixed slope per head (1/2 … 1/256).
> - A RoPE model breaks past its training length because the **slow pairs reach angles never seen in training**.
> - **PI** divides every position by s. **NTK-aware / YaRN** leave the fast pairs alone and stretch only the slow ones. That's how Qwen2.5 and DeepSeek-V3 reach 128K.

# 0. Recap: lecture 9
- **Learned absolute** (GPT-2): one trained vector per position, added to the embedding. ==No vector exists past the training length==.
- **Sinusoidal:** fixed sines/cosines, one frequency per pair of dimensions. Still added to the input, so position leaks into q, k **and v**.
- **Relative** (Shaw, T5): language cares about the ==distance between tokens==, so add a learned bias per distance to the score.
- Open question from L9: can position go ==directly inside the dot product q · k==? RoPE does exactly that.

# 1. Where it sits on the map
Still **category 6: Position** (how attention knows order, and how the context is made longer). Today covers ==the methods modern LLMs actually use==. Next lecture moves to category 3 (KV cache).

![rope alibi 01 attention map](attachments/rope-alibi-01-attention-map.png)

- **RoPE** (2021): Llama, Mistral, Qwen2.5, Gemma, DeepSeek-V3. **ALiBi** (2021): only BLOOM, MPT, but ==worth knowing for its simplicity==. **Context extension** (PI, NTK, YaRN, 2023): trained on 4K–8K, used at 128K.

![rope alibi 02 three mechanisms](attachments/rope-alibi-02-three-mechanisms.png)

---

# 2. RoPE: where position enters
- L9 added $p_m$ to $x_m$ **before** $W_q, W_k, W_v$, so position got mixed into all three.
- RoPE: project first ($q = x_m W_q$, $k = x_n W_k$), **then rotate** q by $m\theta$ and k by $n\theta$. ==Nothing is added to x==.
- ==v is never rotated==. Position matters only for *how much* to attend (the q·k score). The context vector is still a weighted sum of plain values.
- Every head applies the rotation to its own q and k.

![rope alibi 03 where position enters](attachments/rope-alibi-03-where-position-enters.png)

# 3. One pair of numbers: rotate by m × θ
- Take a 2-D query q = (1.0, 0.5) and θ = 30°. At position m it is ==turned by m × θ==: m = 0 → 0° (1.00, 0.50); m = 1 → 30° (0.62, 0.93); m = 2 → 60° (0.07, 1.12); m = 3 → 90° (−0.50, 1.00). At m = 12 it has done a full turn.
- ==Only the direction changes, never the length== (|q| = 1.118 at every m).

$$R(\alpha) = \begin{pmatrix} \cos\alpha & -\sin\alpha \\ \sin\alpha & \cos\alpha \end{pmatrix}, \qquad q_m = R(m\theta)\,q$$

> [!tip] Intuition
> - $R(\alpha)$ is the standard 2-D rotation: it spins a vector by α. Example: R(90°) = `[[0, −1], [1, 0]]` sends (1, 0.35) to (−0.35, 1).
> - $m\theta$: the angle grows **linearly** with position. Position 0 is untouched, and each later token turns a bit further, like a clock hand.
> - Rotation is orthogonal ($R^\top R = I$), so lengths are preserved. That's why RoPE doesn't distort the "content" magnitude of q or k.
> - Memory hook: **position = how far the hand has turned**.

![rope alibi 04 one pair rotation](attachments/rope-alibi-04-one-pair-rotation.png)

# 4. The key property: same distance → same score
- q = (1.0, 0.5), k = (0.8, 0.2), θ = 30°.
- Query at 2, key at 4 (distance 2): score **0.623**. Query at 10, key at 12 (also distance 2): **0.623** again, although both vectors point in completely different directions.
- Query at 2, key at 5 (distance 3): the angle between them grows, so the score drops to **0.200**.
- ==Absolute positions vanish, only the gap survives==. So RoPE is a **relative** position method, delivered through an absolute rotation.

![rope alibi 05 same distance same score](attachments/rope-alibi-05-same-distance-same-score.png)

# 5. Why only n − m survives

$$q_m^\top k_n = \big(R(m\theta)q\big)^\top R(n\theta)k = q^\top R(m\theta)^\top R(n\theta)\,k = q^\top R\big((n-m)\theta\big)\,k$$

> [!tip] Intuition
> - $R(m\theta)^\top = R(-m\theta)$: transposing a rotation undoes it.
> - $R(-m\theta)R(n\theta) = R((n-m)\theta)$: rotations add their angles, so the two absolute angles collapse into one **relative** angle.
> - Geometric view: turning **both** vectors back by $m\theta$ keeps the angle between them (47.5° in the slide example), so the dot product is unchanged.
> - Memory hook: **spin the whole picture, the dot product doesn't care**.

- ==Position enters only through the relative angle==, inside the same $QK^\top$ cell from lecture 6.

![rope alibi 06 why only distance survives](attachments/rope-alibi-06-why-only-distance-survives.png)

# 6. Many pairs, each at its own speed
- Real q, k have d dimensions. Split them into ==d/2 pairs== (d0,d1), (d2,d3), … and rotate **each pair in its own 2-D plane**. If d is odd, the leftover dimension isn't rotated.
- Each pair keeps its own length ($x_1'^2 + x_2'^2 = x_1^2 + x_2^2$), so ==|q| is unchanged==. Example: q = [1, 2, 3, 4], m = 1, d = 4: pair (1, 2) turns 1 rad, pair (3, 4) 0.01 rad.

$$\theta_i = \text{base}^{-2i/d}, \quad \text{base} = 10000, \qquad \text{angle of pair } i \text{ at position } m = m\,\theta_i$$

> [!tip] Intuition
> - i = pair index (0 … d/2 − 1). $\theta_0 = 1$ rad per token (fastest), and the speed drops geometrically down to $\approx 1/\text{base}$ (slowest).
> - d = 8: θ = 1, 0.1, 0.01, 0.001. One full turn takes 6.3, 62.8, 628.3 and 6,283 tokens. At m = 100 the pairs have turned 100, 10, 1 and 0.1 rad.
> - Fast pairs wrap around quickly, so they can only tell **nearby** tokens apart. Slow pairs barely move, so they encode **long-range** distance without wrapping. Together they never repeat (a multi-hand clock).
> - Same frequency ladder as sinusoidal embeddings (L9), but used to **rotate** q and k instead of being **added** to x.
> - Memory hook: **second hand, minute hand, hour hand**.

- Llama (head dim 128): ==64 pairs, from one turn every 6.3 tokens to one every ~54,400==. A larger base (Llama 3: 500,000) makes the slow pairs slower still.

![rope alibi 07 many pairs own speed](attachments/rope-alibi-07-many-pairs-own-speed.png)

> [!example] In plain words
> Think of a clock with 64 hands at different speeds. To compare two tokens you read **how far each hand moved between them**, which is the same for any two tokens 3 apart. Fast hands separate "next word" from "two words later", and slow hands separate "same paragraph" from "ten pages ago".

---

# 7. ALiBi: a linear penalty for distance
- No position vectors and nothing rotated: ==just subtract a number from each raw score==.

$$\text{score}(i, j) = q_i \cdot k_j - \text{slope}_h \times (i - j), \qquad \text{slope}_h = 2^{-8h/H}$$

> [!tip] Intuition
> - $i - j \ge 0$: how many tokens back key j is from query i (future keys are masked anyway). Itself gets 0 penalty, the previous token gets −slope, two back gets −2·slope, and so on, **linear** in distance.
> - $\text{slope}_h$: fixed, not learned, and different per head. With H = 8 heads: 1/2, 1/4, …, 1/256.
> - Head 1 (slope 1/2) row 6: 0, −0.5, −1, −1.5, −2, −2.5. Head 8 (slope 1/256): penalties of only 0.004 per step.
> - It's L9's T5/Shaw "bias per distance" with the learned table replaced by a straight line.
> - Memory hook: **every step back costs you slope points**.

![rope alibi 08 alibi bias matrix](attachments/rope-alibi-08-alibi-bias-matrix.png)

> Note: in the video the lecturer says i − j is always negative. It's always **≥ 0** (keys sit behind the query). The **bias** −slope × (i − j) is what's always ≤ 0.

# 8. What ALiBi does to the weights
- Query 6 with six equal raw scores: flat 0.167 each.
- **Head 1 (1/2):** 0.034, 0.056, 0.092, 0.152, 0.251, **0.414**. ==A steep slope makes a local head== (it attends to itself and recent tokens).
- **Head 8 (1/256):** 0.165 … 0.168, almost flat. ==A gentle slope makes a global head==.
- ALiBi hard-codes ==a spectrum of attention ranges across heads== (a recency bias).

![rope alibi 09 alibi effect on weights](attachments/rope-alibi-09-alibi-effect-on-weights.png)

---

# 9. Longer context: why a 4,096-token model fails at 16,384
- Trained on positions 0–4,095 only, so the model is tuned to the **angles** $m\theta_i$ it saw.
- **Fastest pair** (θ = 1): about 652 full turns inside 4,096 positions, so ==every angle was seen==. No problem.
- **Slowest pair** (θ ≈ 0.000115, one turn per ~54,410 tokens): reaches only 0.47 rad by 4,096 but 1.89 rad at 16,384. ==Those angles were never seen in training==, so attention behaves unpredictably (out of distribution).

![rope alibi 10 why long context fails](attachments/rope-alibi-10-why-long-context-fails.png)

# 10. Fix 1: Position Interpolation (PI, Chen et al., Meta, 2023)

$$m' = \frac{m}{s}, \qquad s = \frac{L_{\text{new}}}{L_{\text{train}}} = \frac{16384}{4096} = 4$$

> [!tip] Intuition
> - Squeeze the new, longer range back into the trained range: position 16,000 is rotated as if it were 4,000, and 100 as if it were 25.
> - Equivalent to multiplying **every** $\theta_i$ by 1/s, so ==no angle leaves the trained range==.
> - The cost: neighbours 100 and 101 become 25 and 25.25, only 0.25 apart. For the fastest pair the neighbour angle drops from 1 rad to 0.25 rad, a gap the model never saw, so ==nearby tokens get harder to tell apart==.
> - Memory hook: **zoom out the whole ruler, and the fine ticks blur**.

![rope alibi 11 position interpolation](attachments/rope-alibi-11-position-interpolation.png)

# 11. Fix 2: NTK-aware scaling and YaRN (2023)
- Idea: ==fast pairs were fine all along, so don't touch them; only the slow pairs need stretching==.
- **NTK-aware** (proposed online by bloc97, motivated by Neural Tangent Kernel theory): don't change positions, ==raise the base== instead. Slow pairs slow down by about s, fast pairs barely change.

$$\text{base}' = \text{base}\cdot s^{\,d/(d-2)} = 10000 \cdot 4^{128/126} \approx 40{,}890$$

> [!tip] Intuition
> - θ_i = base^(−2i/d), so a bigger base hits high-i (slow) pairs hardest, while θ_0 = 1 stays exactly 1.
> - The exponent d/(d−2) makes the **slowest** pair slow down by exactly s (like PI), so the ratio new θ / old θ glides from 1 (pair 0) to 1/4 (pair 63).
> - Memory hook: **NTK = change the base, not the positions**.

- **YaRN** (Yet another RoPE extensioN; Peng, Quesnelle, Fan, Shippole, ICLR 2024): piecewise per pair. ==Pairs that turned many times in training stay unchanged==, pairs that turned less than once get the full × 1/s, with a ramp in between. It also rescales the attention logits a little (a temperature), and needs only a short fine-tune.
- ==Qwen2.5 and DeepSeek-V3 reach 128K with YaRN==. Llama 3.1 uses its own frequency-based scaling, Code Llama a larger base.

![rope alibi 12 ntk yarn slow pairs](attachments/rope-alibi-12-ntk-yarn-slow-pairs.png)

> Note: in the video, NTK/YaRN are described as "leave the first positions alone, compress the later positions". The slide is the correct version: the scaling is **per frequency pair** (dimension), and every position is treated the same way.

# 12. In practice
| Model | Method | RoPE base | Trained | Extended |
|---|---|---|---|---|
| BLOOM (2022) | ALiBi | – | 2,048 | no |
| Llama 2 (2023) | RoPE | 10,000 | 4,096 | no |
| Llama 3 (2024) | RoPE | 500,000 | 8,192 | no |
| Llama 3.1 | RoPE | 500,000 | 8,192 | 128K, frequency-based |
| Qwen2.5 | RoPE | 1,000,000 | 32,768 | 128K, YaRN |
| DeepSeek-V3 | RoPE (in MLA) | 10,000 | 4,096 | 128K, YaRN |

![rope alibi 13 real models table](attachments/rope-alibi-13-real-models-table.png)

---

> [!question] Interview questions
> - **Why rotate q and k but not v?** Position only needs to shape *who attends to whom* (the score). Rotating v would mix position into the content that gets averaged, with no benefit.
> - **Prove RoPE is relative.** $(R_m q)^\top(R_n k) = q^\top R_{n-m} k$, because rotations are orthogonal and compose additively. So the score is a function of (q, k, n − m) only.
> - **RoPE and the KV cache?** Keys are rotated once at their own position and cached already rotated. A new token only rotates its own q and k. No re-computation, and no extra parameters (unlike learned tables).
> - **Interleaved vs half-split pairs?** The paper pairs (0,1), (2,3), …. Many codebases (e.g. HF Llama's `rotate_half`) pair dim i with i + d/2. It's equivalent up to a fixed permutation of the weights, but checkpoints must match the convention.
> - **Why did RoPE beat ALiBi in modern LLMs?** ALiBi's linear penalty imposes a fixed recency bias that can hurt long-range retrieval. RoPE keeps content-dependent long-range attention, and it is cheap to extend afterwards (base change, YaRN).
> - **PI vs NTK vs YaRN trade-off?** PI compresses every pair, which hurts local resolution. NTK changes the base, smoothly and mostly on slow pairs. YaRN goes per-pair (keep fast, interpolate slow) plus a temperature, and gives the best quality after a short fine-tune.

# Recap
- RoPE rotates each pair of q by $m\theta_i$ and of k by $n\theta_i$, so the score is $q^\top R((n-m)\theta)k$ and ==only distance survives==. v untouched.
- $\theta_i = 10000^{-2i/d}$: fast pairs (6.3 tokens per turn) for local order, slow pairs (~54K tokens per turn at d = 128) for long range.
- ALiBi: score $-$ slope × (i − j), with fixed geometric slopes 1/2 … 1/256 per head, giving local heads and global heads with no position vectors.
- Beyond the training length, the slow pairs hit unseen angles (0.47 rad at 4K vs 1.89 rad at 16K).
- PI: divide positions by s (cheap, but blurs neighbours). NTK: raise the base (10,000 → ~40,890 for 4×). YaRN: keep fast pairs, squeeze slow pairs, plus a temperature.

**Next:** [KV Cache](11-kv-cache.md). Why generation stores keys and values (and not queries), and how much memory that cache needs.

# Resources:
1. Video: https://www.youtube.com/watch?v=sWyJ0L-cfMw (Vizuara, The Attention Family, Lecture 10)
2. Slides: https://lecture10-attention-mechanisms.vercel.app
3. Interactive RoPE visualisation: https://rope-interactive-vizuara.vercel.app
4. RoFormer (Su et al., 2021): https://arxiv.org/abs/2104.09864
5. ALiBi, "Train Short, Test Long" (Press et al., 2021): https://arxiv.org/abs/2108.12409
6. Position Interpolation (Chen et al., 2023): https://arxiv.org/abs/2306.15595
7. YaRN (Peng et al., 2023): https://arxiv.org/abs/2309.00071
