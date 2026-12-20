Before Attention: The bottleneck of a single context vector

Previous: [The Attention Family](1-the-attention-family.md)

Why RNNs were breaking?
![before attention 00a three parts](attachments/before-attention-00a-three-parts.png)

> [!important] Remember
> - seq2seq = encoder RNN reads the sentence, decoder RNN writes the translation.
> - The **context vector** is just the encoder's last hidden state: one fixed-size vector.
> - The decoder sees **only** that vector. That is the bottleneck.
> - 3 failures: fixed capacity, fading memory, long-range dependencies. Quality collapses after ~20 words.
> - Fix: keep all encoder states and let the decoder look back at them (attention).


# 1. The Machine
Translation in 2014: a Network that reads a sentence and writes a sentence

![before attention 00b sentence in sentence out](attachments/before-attention-00b-sentence-in-sentence-out.png)

- **Neural Machine Translation (NMT)** = a **sequence-to-sequence (seq2seq)** model: ==sentence in → sentence out==.
- ==Input and output lengths **don't have to match**== (4 words in, 3 words out).
- Word order **doesn't map 1:1** either (e.g. "European economic zone" → the French word for "zone" comes first).
- For simplicity: **1 word = 1 token** (real tokenizers usually split into sub-words).

## A word, to a network, is a vector
![before attention 01 word vectors](attachments/before-attention-01-word-vectors.png)

- Every token is turned into an **embedding vector** (e.g. Word2Vec). Real models use 768+ dimensions; shown here in 2D.
- ==Words with **similar meaning point in similar directions**== → they cluster (fruits together, animals together).
- Similarity is measured with **cosine similarity**: ==small angle → cos ≈ 1 → very similar==.

> [!tip] Intuition: cosine similarity
> $$\cos\theta = \frac{a \cdot b}{\lVert a \rVert\, \lVert b \rVert}$$
> - $a \cdot b$ (dot product): large when the two vectors point the same way, so it measures agreement.
> - Dividing by the lengths removes size, so only the **direction** (the meaning) counts. A long vector and a short one pointing the same way still score 1.
> - Range: 1 = same direction (0°), 0 = unrelated (90°), −1 = opposite (180°).
> - Memory hook: "are the two arrows pointing the same way?", not "how long are they?".

## Encoder → Context Vector → Decoder
![before attention 02 encoder decoder](attachments/before-attention-02-encoder-decoder.png)

- **Encoder** reads the English sentence and ==squeezes it into **one vector**== = the **context vector**.
- **Decoder** uses only that vector to write the French sentence, one token at a time.
- ⚠️ ==The decoder **never sees the original sentence**, only this one vector.==


# 2. The Context Vector
![before attention 04 context vector](attachments/before-attention-04-context-vector.png)

- ==**Context vector** = the encoder's **final hidden state**== (h4 here).
- **Fixed size** (a few hundred numbers), ==whether the sentence has 4 words or 50==.

## How it's built: the encoder, unrolled
![before attention 03 encoder unrolled](attachments/before-attention-03-encoder-unrolled.png)

- ==It's **one RNN**, drawn once per **time step**==. It is not 4 separate networks.
- At each step, the RNN takes **2 inputs**:
	1. Previous hidden state `h(t-1)` (h0 starts random/zero)
	2. Embedding of the current word
- It outputs a new hidden state `h(t)`, ==a **running summary** of the sentence so far==.
- `h0 → h1 → h2 → h3 → h4`. The **last state (h4) = context vector**, and it lives in the same space as the other h's.

> [!tip] Intuition: the RNN update (a standard vanilla RNN)
> $$h_t = \tanh\left(W_h\, h_{t-1} + W_x\, x_t + b\right)$$
> - $W_h h_{t-1}$: carries forward **what was read so far** (memory).
> - $W_x x_t$: brings in the **new word** $x_t$ (its embedding).
> - **+**: memory and new word are mixed into one vector of the same size.
> - **tanh**: squashes every number into (−1, 1), so the state cannot blow up after many steps.
> - The **same** $W_h, W_x$ are reused at every step. That is why it is "one RNN, drawn once per time step".
> - Memory hook: new summary = squash(old summary + new word).

## How it's used: the decoder, the same trick in reverse
![before attention 05 decoder](attachments/before-attention-05-decoder.png)

- The decoder is **another RNN**. ==Its first input is the **context vector**==.
- Each step outputs:
	1. An **output vector** → mapped to the nearest word in the vocabulary (C'est, une, voiture)
	2. A new decoder hidden state `s1, s2, …`
- Next step's inputs = ==**previous state `s(t)` + embedding of the word just written**==.
- It stops when it produces an **end-of-sequence (EOS)** token.

> [!important] The bottleneck
> The decoder depends **only** on the context vector. Everything about the input sentence has to fit inside one fixed-size vector.


# 3. Why It Breaks

## Flaw 1: Fixed capacity
![before attention 06 fixed capacity](attachments/before-attention-06-fixed-capacity.png)

- ==The vector size stays the same, but sentences get longer.==
- Rough intuition: 800 dims / 8 words ≈ **100 dims per word**, while 800 dims / 40 words ≈ **20 dims per word**.
- That's not literally how dimensions are assigned, but ==**more words means more info packed into the same space**==, so quality drops.

> [!example] In plain words
> It's one suitcase of fixed size for every trip. A weekend trip fits easily. For a month-long trip you have to leave things behind, and the decoder can only unpack what made it into the suitcase.

## Flaw 2: Fading memory (recency bias)
![before attention 07 fading memory](attachments/before-attention-07-fading-memory.png)

- ==Every new word **overwrites a little** of the hidden state.==
- By the end, ==the **early words are almost erased**==, and the final state mostly remembers the **last few words**.

> [!example] In plain words
> Toy example: suppose each step keeps 90% of what the state held before. After 4 more words the first word keeps $0.9^4 \approx 0.66$ of its signal, but after 20 more words only $0.9^{20} \approx 0.12$. It's like a photocopy of a photocopy: each copy is a bit fainter, and the first page fades most.

## Flaw 3: Long-range dependencies
![before attention 08 long range dependency](attachments/before-attention-08-long-range-dependency.png)

- *"The teacher who was teaching a difficult concept to the students, smiled."*
- Who smiled? The **teacher**. But "teacher" is at the **start**, and "students" is the **nearest noun** to "smiled".
- An RNN reads word by word, so ==linking words that sit **far apart** is very hard==.
- **LSTMs** helped somewhat, but didn't fully solve this.

## The evidence
![before attention 09 quality vs length](attachments/before-attention-09-quality-vs-length.png)

- **Single context vector**: ==translation quality **collapses after ~20 words**==.
- **With attention**: quality **stays flat** as sentences get longer.


# The Fix (next lecture): Let the decoder look back
![before attention 10 the fix look back](attachments/before-attention-10-the-fix-look-back.png)

- The encoder already computed `h1, h2, h3…`, which are good summaries of each part of the sentence, and **we threw them away**.
- Idea: at **every output word**, ==let the decoder **look back at ALL encoder states** and decide which matter **right now**==.
- Example: while writing **"chat"**, the decoder puts **0.75** of its attention on **"cat"** and a little on the rest. These weights are **attention scores** and ==they sum to 1==.
- ==The weights **change for every output word**.==
- Timeline: **Bahdanau (additive) attention, 2014** → **dot-product attention, 2015** → **scaled dot-product attention, 2017** (*Attention Is All You Need*).

> [!tip] Intuition: the look-back as a formula (details in [Additive Attention](3-additive-attention.md))
> $$c_i = \sum_j \alpha_{ij}\, h_j, \qquad \sum_j \alpha_{ij} = 1$$
> - $h_j$: the kept encoder states, one per input word.
> - $\alpha_{ij}$: how much output word $i$ cares about input word $j$ right now.
> - Weights summing to 1 make $c_i$ a **weighted average**, so it stays the same size and scale as an $h$.
> - New $i$ → new weights → a new context vector at every step.
> - Memory hook: a blend of all the states, with the recipe changing for each word you write.

> [!note] The context vector isn't the problem
> Context vectors remain central in every later lecture. What was wrong was **how** the vector was built: one sequential RNN pass with no way to look back.


# Key Takeaways
1. Translation = seq2seq: a sentence in and a sentence out, where lengths and word order can differ.
2. Encoder RNN reads word by word and builds a running summary (h1…h4).
3. The context vector is just the final state h4: **one fixed-size vector**.
4. The decoder RNN writes word by word using only that vector (s1, s2, s3).
5. It breaks in 3 ways: **fixed capacity, fading memory, long-range dependencies**, so quality drops after ~20 words.
6. Fix: **attention**, which lets the decoder look back at every encoder state.


> [!question] Interview questions
> **Q1. Why is a single context vector a bottleneck, and how does attention remove it?**
> The encoder must compress an input of any length $n$ into a fixed $d$ numbers, so ==capacity is constant while the information grows with $n$==, and the decoder can never re-read the source. Attention keeps all $n$ states and builds a fresh $c_i = \sum_j \alpha_{ij} h_j$ per output word, so capacity scales with $n$.
>
> **Q2. Derive why early words fade in a vanilla RNN.**
> $\frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \mathrm{diag}(1 - h_k^2)\, W_h$, and since $\tanh' \le 1$, its norm is at most $\sigma_{\max}(W_h)^{T-t}$. If $\sigma_{\max} < 1$ the signal ==decays exponentially with distance==: $0.9^{20} \approx 0.12$, $0.9^{50} \approx 0.005$ (if $> 1$ it can explode instead).
>
> **Q3. Did LSTMs solve the bottleneck?**
> No. The additive cell state and gates fix ==gradient flow, not capacity==: the decoder still gets one fixed-size vector. Sutskever et al. (2014) even reversed the source sentence so its first words sat closer to the decoder, a hack that shortens distances without removing the bottleneck.
>
> **Q4. Compute and memory trade-off: fixed state vs attention?**
> A fixed state gives ==$O(d)$ memory per step, independent of $n$==, but $n$ strictly sequential steps. Attention costs $O(n \cdot d)$ memory and $O(n)$ work per output token, and in exchange gives an $O(1)$ path from any output to any input. Self-attention in a Transformer is $O(n^2)$ but fully parallel across tokens in training.
>
> **Q5. What decoder failure mode does feeding back the previous word cause?**
> In training, the decoder is fed the ground-truth previous word (teacher forcing). At inference it is fed its own predictions, so one early mistake shifts its inputs off the training distribution and ==errors compound== (exposure bias). Beam search reduces this but does not remove it.
>
> **Q6. How do modern LLMs (GPT / Llama / Qwen / DeepSeek) handle "context" today?**
> They are decoder-only Transformers with causal self-attention, and there is no single summary vector: ==the KV cache *is* the context==, and it grows linearly with length. For example, Llama-2-7B in fp16 stores $2 \times 32 \text{ layers} \times 4096 \times 2$ bytes = 0.5 MB per token, which comes to about 2 GB at 4K tokens.
>
> **Q7. Is the fixed-size state idea dead?**
> No. SSMs (Mamba), linear attention and RWKV bring back a constant-size recurrent state for $O(1)$ memory per generated token. The cost is the same old one: ==weaker exact recall and copying over long contexts==, which is why many recent long-context models are hybrids that mix in some full-attention layers.

# Resources:
1. Video: [Before Attention: The bottleneck of a single context vector (Lecture 2)](https://www.youtube.com/watch?v=IG2gl6sKj_c)
2. Slides: https://lecture2-attention-mechanisms.vercel.app

**Next:** [Additive Attention](3-additive-attention.md)
