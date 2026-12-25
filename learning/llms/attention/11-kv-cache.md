The KV cache: during generation, store every earlier token's keys and values (never queries) so each new token costs one row instead of a full recompute, and pay for it in GPU memory
Previous: [RoPE and ALiBi](10-rope-alibi.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - A new token's context vector needs **its own query** plus **all keys and values up to now**. Old queries are never used again, so we cache **K and V, not Q**.
> - Causal masking makes old K and V **frozen**: caching them gives **exactly the same output** as recomputing.
> - Without a cache, generating n tokens computes K and V $n(n+1)$ times instead of $2n$: **(n + 1)/2 times more work** (500.5× at n = 1,000).
> - **KV bytes per token = 2 × layers × kv_heads × head_dim × bytes.** Llama 2 7B in FP16: **0.52 MB/token**, 2.15 GB for 4,096 tokens.
> - The cost moves from compute to memory: each decode step must **stream the weights and the whole cache from HBM**, so decoding is **memory-bound**.

# 0. Recap: lecture 10
- **RoPE** rotates q and k by position so the score sees only distance; **ALiBi** subtracts a distance penalty; **PI / NTK / YaRN** stretch RoPE past the training length.
- Planned as one lecture with PagedAttention, but split in two: ==today is only the KV cache==.

# 1. Where it sits on the map
Back to **category 3: Heads and KV** (how heads are arranged, and how big the KV cache is). L8 opened it with multi-head attention. Coming next in this bucket: ==PagedAttention, then MQA, GQA and MLA==, all of which shrink or reorganize this cache.

![kv cache 01 attention map](attachments/kv-cache-01-attention-map.png)

- The cache has been used since the first Transformers (2017) and is in every decoder LLM at generation time (GPT-2, Llama, Mistral, Qwen, DeepSeek) and every serving stack (HF Transformers, vLLM, SGLang).
- Questions for today: why K and V but not Q? Does the cache change the output? How much work does it save? How many GB for Llama 2 7B? Why does it make generation memory-limited?

---

# 2. Setup: one sentence, three tokens
- *"cat sat on ___"*: predict the next token. Tokens become embeddings $x_1, x_2, x_3$ (position information added, e.g. a learned position vector).
- Each $x_i$ is projected by $W_q, W_k, W_v$ into $q_i, k_i, v_i$. Goal: turn each $x_i$ into a context vector $CV_i$.

$$CV = \text{softmax}\!\left(\frac{QK^\top}{\sqrt{d_k}} + M\right)V$$

> [!tip] Intuition
> - $QK^\top$: every query against every key, giving the raw scores. $\sqrt{d_k}$ keeps them in softmax's soft range (L4).
> - $M$: the causal mask, $-\infty$ above the diagonal, so a token never attends to the future (L7).
> - $\times V$: each output row is an ==attention-weighted sum of value vectors==.
> - Memory hook: **queries ask, keys answer "how relevant am I?", values are what gets handed over**. Only the asking is tied to the current token.

> Note: the video says RoPE is applied "to the keys and values". RoPE rotates **queries and keys**; values are never rotated ([RoPE and ALiBi](10-rope-alibi.md)).

# 3. The causal weight matrix, written out
- After score → scale → mask → softmax, the 3×3 weights are lower-triangular, with each row summing to 1:
  - row 1: [1, 0, 0] (token 1 can only see itself)
  - row 2: [0.8, 0.2, 0]
  - row 3: [0.7, 0.1, 0.2]
- So $CV_1 = 1\,v_1$, $CV_2 = 0.8\,v_1 + 0.2\,v_2$, $CV_3 = 0.7\,v_1 + 0.1\,v_2 + 0.2\,v_3$.

![kv cache 03 weights and context vectors](attachments/kv-cache-03-weights-and-context-vectors.png)

> Note: the board's matrix shows 0.3 in row 3, column 3 (the row would sum to 1.1). The context-vector line uses the correct 0.2.

# 4. What each context vector actually needs
- **Values:** $CV_t$ uses ==every value up to t==: $CV_1$ needs $v_1$; $CV_2$ needs $v_1, v_2$; $CV_3$ needs $v_1, v_2, v_3$.
- **Weights:** row t comes from raw scores $q_t \cdot k_1, \dots, q_t \cdot k_t$. So it needs **all keys up to t**, but **only the current query** $q_t$. $q_1$ plays no part in the 0.8 and 0.2 of row 2.
- Pattern: $CV_{100}$ needs $q_{100}$ and $k_{1..100}$, $v_{1..100}$. Once $CV_{100}$ is done, ==the query can be thrown away==, but $k_{100}, v_{100}$ must be kept for every later token.

![kv cache 04 what each cv needs](attachments/kv-cache-04-what-each-cv-needs.png)

- That's the name: ==a cache of **keys and values**==, not QK, QV or QKV. One decode step: the new token is projected three ways, its query is used once, and **one new row** is appended to the K cache and the V cache.

![kv cache 02 why store k and v](attachments/kv-cache-02-why-store-k-and-v.png)

> [!example] In plain words
> Think of a meeting where each person who arrives asks one question to everyone already in the room. The question (query) is asked once, answered, and forgotten. But each person's name tag (key) and notes (value) have to stay in the room, because every later arrival will consult them. The cache is the room's stack of name tags and notes.

- **Why it's exact:** with a causal mask, token j's hidden state in every layer depends only on tokens ≤ j. Adding tokens later can't change it, so ==cached K and V equal what a full recompute would give==. (Checked in NumPy: cached vs full causal attention differ by 4e-16, i.e. float noise.)
- **Prefill vs decode:** the prompt is processed in **one parallel pass** that fills the cache (prefill). Then **one token per step**, each adding one row (decode).

---

# 5. How much work the cache saves
Count K and V computations for one head in one layer, generating n tokens.
- **With cache:** each $k_i, v_i$ is computed once: 2 per token, **2n** total.
- **Without cache:** step t recomputes $k_1..k_t$ and $v_1..v_t$: 2 + 4 + 6 + … + 2n.

![kv cache 05 with vs without cache](attachments/kv-cache-05-with-vs-without-cache.png)

$$\sum_{t=1}^{n} 2t = (2 + 2n)\cdot\frac{n}{2} = n(n+1), \qquad \frac{n(n+1)}{2n} = \frac{n+1}{2}$$

> [!tip] Intuition
> - $2t$: at step t you rebuild t keys and t values from scratch.
> - $(2 + 2n)\cdot n/2$: Gauss's trick. Pair the first and last terms (2 and 2n); there are n/2 such pairs.
> - $(n+1)/2$: the waste factor. It grows **linearly with length**, so the longer the answer, the more the cache saves: 50× at n = 99, 500.5× at n = 1,000.
> - Without the cache, the whole prefix also goes through every layer again (MLPs included): 1,000 tokens means $1{,}000 \cdot 1{,}001 / 2 = 500{,}500$ token passes vs 1,000. Same ratio.
> - Memory hook: **no cache = quadratic total work for generation; cache = linear**.

![kv cache 06 ratio n plus 1 over 2](attachments/kv-cache-06-ratio-n-plus-1-over-2.png)

- It's a ==ratio (×50), not "+50"==. And the saving isn't free: the price is **storage**.

---

# 6. What the cache costs: Llama 2 7B
- Model from *Llama 2* (Touvron et al., Meta, 2023): ==32 layers, 32 heads per layer, head size 128==, every head has its own K and V (plain MHA). Trained on up to 4,096 tokens.
- Per token **0.52 MB** → one 4,096-token request **2.15 GB** → 30 requests **64.4 GB**. Add **13.5 GB** of FP16 weights and you're at ~78 GB of an **80 GB** GPU.

![kv cache 07 llama2 cache cost](attachments/kv-cache-07-llama2-cache-cost.png)

# 7. The KV-memory formula
$$\text{KV bytes} = 2 \times n_{\text{layers}} \times n_{\text{kv heads}} \times d_{\text{head}} \times n_{\text{tokens}} \times \text{bytes per number}$$

> [!tip] Intuition
> - **2**: one K and one V vector per token.
> - $n_{\text{layers}}$: every transformer block has its own attention, so its own cache.
> - $n_{\text{kv heads}}$: every head that owns a K/V keeps its own copy (= all 32 heads in Llama 2 7B; GQA/MQA lower this).
> - $d_{\text{head}}$: each K or V is a vector of 128 numbers, not one number.
> - $n_{\text{tokens}}$: the only term that **grows** at run time (prompt + generated so far).
> - bytes: FP16/BF16 = 2, FP8/INT8 = 1, INT4 = 0.5.
> - Memory hook: **"2 L H D × tokens × bytes"**. Everything except tokens is fixed by the architecture.

**Worked example (verified in Python):**
- Numbers per token: $32 \times 2 \times 32 \times 128 = 262{,}144$.
- Bytes per token: $262{,}144 \times 2 = 524{,}288$ B ==≈ 0.52 MB== (exactly 0.5 MiB).
- 4,096 tokens: 2.15 GB (2.0 GiB). 20,000 tokens: ==10.5 GB for one user== (the board rounds to 10 GB).

![kv cache 09 memory formula](attachments/kv-cache-09-memory-formula.png)

- **Shape:** one row per token, in every head of every layer: [layers, 2, heads, tokens, 128]. Hugging Face keeps ==one K and one V tensor per layer, shape [batch, heads, tokens, head_dim]==, returned as `past_key_values` when `use_cache=True`.

![kv cache 08 cache shape](attachments/kv-cache-08-cache-shape.png)

> [!example] In plain words
> The cache is a notebook with one line per token, and every layer and every head keeps its own notebook. Llama 2 7B has 32 × 32 = 1,024 notebooks, each line holds 2 × 128 numbers, and every number takes 2 bytes. Write 20,000 lines and you've filled about 10 GB, for a single conversation.

# 8. Why decode becomes memory-bound
- GPU in two parts: **VRAM/HBM** (tens of GB, holds weights and the KV cache) and the **SMs** that do the math, with small, very fast on-chip **SRAM**.
- To compute, data has to move HBM → SRAM, and ==that transfer is slow compared with the math==. Each decode step reads **all the weights plus the whole cache** to produce one token per request.
- Rough budget from the board: ~52 GB for KV on an H100 → about **5 users** at 20K tokens each (52 / 10.5 ≈ 4.96). Options: shorter contexts, more GPUs, or bigger GPUs.
- As the cache grows, the GPU slides from ==compute-bound to memory-bound==. Batching more requests per step amortizes the weight reads, so you get more tokens/s, until the caches fill memory.

![kv cache 10 vram sram bottleneck](attachments/kv-cache-10-vram-sram-bottleneck.png)

> Note: the board says on-chip SRAM is "~100–115 MB". On an H100 SXM it's roughly 33 MB of L1/shared memory (256 KB × 132 SMs) plus 50 MB of L2. Same message: tens of MB vs tens of GB.

- **Inference-engineer recipe:** per-user cache (formula above) × number of users → total KV, plus weights → how many GPUs you need.
- **Problem left open:** we don't know in advance how long an answer will be, so servers reserve a max-length slab per request and ==most of it is wasted==. That's next lecture's problem.

---

> [!question] Interview questions
> - **Why cache K and V but not Q?** Query t is only used for output t. Every later token needs all earlier keys (to score) and values (to mix). Caching Q would cost memory and buy nothing.
> - **Is the cached output identical?** Yes, up to floating-point noise, because of the causal mask: earlier tokens' K and V never depend on later tokens. Bidirectional encoders (BERT) can't reuse a cache this way when the text grows.
> - **KV size for Llama 2 70B (GQA, 80 layers, 8 KV heads, d=128, FP16)?** $2·80·8·128·2$ = 0.33 MB/token, vs 2.6 MB if all 64 heads kept K/V. GQA/MQA cut the cache by H / kv_heads (8× here).
> - **Prefill vs decode bottleneck?** Prefill processes many tokens per weight read: compute-bound, sets time-to-first-token. Decode does one token per request per step: memory-bandwidth-bound, sets time per output token. Batching raises decode throughput.
> - **Other ways to shrink the cache?** Fewer KV heads (MQA/GQA: Llama 2 70B, Llama 3, Qwen), a compressed latent instead of per-head K/V (DeepSeek MLA), FP8/INT8 KV quantization (halves FP16), sliding-window layers, and paging to stop waste (vLLM).
> - **RoPE and the cache?** Keys are stored already rotated at their own position, and only the new q and k get rotated. Learned absolute positions add the position at the input, so nothing changes there either.

# Recap
- $CV_t$ needs $q_t$ and all of $k_{1..t}, v_{1..t}$. Queries are used once, so ==store K and V only==.
- Causal attention makes cached K/V exact. Prefill fills the cache in one pass; each decode step adds one row per head per layer.
- Without cache: $n(n+1)$ K/V computations vs $2n$, a waste factor of $(n+1)/2$ (500.5× at 1,000 tokens).
- KV bytes = 2 × layers × kv_heads × head_dim × tokens × bytes. Llama 2 7B FP16: 0.52 MB/token, 2.15 GB per 4K request, 10.5 GB per 20K request.
- Big caches make decode memory-bound (HBM → SRAM traffic), which limits users per GPU and drives GQA, MLA, quantization and paging.

![kv cache 11 summary card](attachments/kv-cache-11-summary-card.png)

**Next:** Lecture 12, PagedAttention. How vLLM stores the KV cache in small blocks (like OS virtual-memory pages) so almost no reserved memory is wasted and more users fit on one GPU.

# Resources:
1. Video: https://www.youtube.com/watch?v=-rQT4AaZXKI (Vizuara, The Attention Family, Lecture 11)
2. Slides: https://lecture11-attention-mechanisms.vercel.app (password-protected at the time of writing)
3. https://outcomeschool.com/blog/prefill-vs-decode-llm-inference-optimization
4. https://outcomeschool.com/blog/kv-cache-in-llms
5. Llama 2: Open Foundation and Fine-Tuned Chat Models (Touvron et al., 2023): https://arxiv.org/abs/2307.09288
6. Efficiently Scaling Transformer Inference (Pope et al., 2022/2023), the source of the slide's cost analysis: https://arxiv.org/abs/2211.05102
7. PagedAttention / vLLM (Kwon et al., 2023), for next lecture: https://arxiv.org/abs/2309.06180
8. Attention Is All You Need (Vaswani et al., 2017): https://arxiv.org/abs/1706.03762
