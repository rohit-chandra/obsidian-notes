Additive Attention (Bahdanau Attention, 2014): the fix for the single-context-vector bottleneck
Previous: [Before Attention](2-before-attention.md) · Map: [The Attention Family](1-the-attention-family.md)

> [!important] Remember
> - Keep **all** encoder states $h_j$, and at every output word blend them with weights $\alpha_{ij}$ that sum to 1.
> - Attention is always **score → softmax → weighted average**, and the result is a fresh context vector per output word.
> - The **decoder state** $s$ is the asker. As it changes, the attention moves.
> - Additive score: $v^\top \tanh(W_1 s + W_2 h)$, a tiny network per (output, input) pair. Accurate, but costly.
> - The alignment is **learned**, not programmed.

# 0. Recap: the problem
- 2014 seq2seq translation: the encoder RNN reads English into states h1…h4, and the decoder RNN writes French.
- The decoder only saw ==**one context vector**: the encoder's final state==. It was fixed-size, its memory faded, and quality collapsed beyond ~20 words.
- The encoder already computed good summaries (h1, h2, h3…) along the way and ==**threw them away**==.

# 1. Where it sits on the map
**Category 1 – Scoring** (how the attention score is computed). ==Additive attention is the *first* member==. Dot product and scaled dot product come next.

![additive attention 01 attention map](attachments/additive-attention-01-attention-map.png)

---

# 2. The core idea: look back, with weights
At **every output word**, ==the decoder looks back at **all** encoder states==. Each state gets a weight, and ==the weights sum to 1==.
- Writing "chat" (French for cat), the decoder gives "cat" 0.75 and spreads the rest across the other words.
- This looking-with-weights is what got the name *attention*.

![additive attention 02 look back idea](attachments/additive-attention-02-look-back-idea.png)

# 3. Weighted average → context vector
- ==Multiply each encoder state by its weight and add them up==. The result is one vector that's "75% cat".
- $c = 0.05\,h_1 + 0.75\,h_2 + 0.15\,h_3 + 0.05\,h_4$

> [!tip] Intuition
> - Each $h_j$ is the encoder's summary around word $j$. Each number in front of it is how much that word matters **for this output word**.
> - The weights add to $0.05 + 0.75 + 0.15 + 0.05 = 1$, so $c$ is an **average**: it stays on the same scale as an $h$, just pulled toward $h_2$.
> - Weights are soft (no hard 0/1 pick), so every word still contributes a little, and the whole thing stays differentiable and trainable.
> - Memory hook: a smoothie recipe. Same ingredients every time, but a different recipe for every output word.

![additive attention 03 weighted average](attachments/additive-attention-03-weighted-average.png)

- **Key shift:** the old model also had a context vector, but it was computed **once** and reused at every step. ==Attention builds a **fresh context vector per output word**== (c1, c2, c3…).

![additive attention 04 context vector per step](attachments/additive-attention-04-context-vector-per-step.png)

# 4. So what *is* attention?
> Build a fresh summary of a set of vectors for whoever is asking. It's always the same three moves: ==**score → softmax → weighted average**==. The output is the context vector.

- **Scores** are raw numbers of any size. ==**Weights** = softmax(scores)==, so they're positive and sum to 1.
- ==The scores depend on **who is asking**==, so a different asker gets a different mixture of the same vectors. That's what makes it attention rather than a fixed average.
- Here the asker is the **decoder state s** and the vectors are the **encoder states h**. The rest of the series keeps the three moves and changes only *who asks*, *who is asked*, and *how the score is computed*.

> [!example] In plain words
> Think of a librarian (the encoder states) and a reader (the decoder state). The shelves never change, but each new question pulls a different mix of books off them. **Score** = how relevant each book looks to this question, **softmax** = turn that into "spend 75% of your time on this one", **weighted average** = the summary you walk away with.

---

# 5. The Bahdanau machine: one decoding step
- **Encoder (left):** the RNN chain from lecture 2, with *all* the states h1…h4 kept. (The paper uses a bidirectional RNN, so ==each h also knows the words that come after it==.)
- **Decoder (right):** **2 inputs** are the previous state s1 (it knows "Le" has been written) and the context vector c2. **2 outputs** are the next word ("chat") and the next state s2.

![additive attention 05 bahdanau architecture](attachments/additive-attention-05-bahdanau-architecture.png)

# 6. The same step, in full detail
1. **Scores:** each score is $f(s_1, h_j)$, ==a small neural network that compares s1 with one h==.
2. **Softmax:** the scores 0.3, 3.0, 1.4, 0.3 become the weights 0.05, 0.75, 0.15, 0.05.
3. **Context:** $c_2 = \sum_j \alpha_j h_j$, which is mostly h2 (the "cat" state).
4. **Predict:** concatenate [c2 ; s1] (e.g. 768 + 768 = 1536 dims), apply a linear layer to get one logit per vocab token (e.g. 50K), then softmax gives "chat" 0.81. Pick the token by **greedy** or **top-k** sampling.

> [!tip] Intuition
> - $f(s_1, h_j)$ uses $s_1$, the state **before** this word, because $s_2$ doesn't exist yet. You decide where to look before you speak.
> - Softmax check: $3.0$ vs $0.3$ is a gap of $2.7$, and $e^{2.7} \approx 14.9$, so "cat" gets about 15× the weight of each word that scored $0.3$ ($0.75$ vs $0.05$).
> - $c_2 = \sum_j \alpha_j h_j$ is the same weighted average as in §3, now written for any length.
> - Why concatenate $[c_2 ; s_1]$: $c_2$ says **what to translate now**, $s_1$ says **what has been written so far**. Both are needed to choose the next word.
> - Memory hook: look (scores) → focus (softmax) → gather (context) → speak (predict).

![additive attention 06 one step full detail](attachments/additive-attention-06-one-step-full-detail.png)

### How one decoding step is processed, in detail
**Setting:** translating "The cat sat today". The encoder has already produced $h_1 \dots h_4$ (computed ==once per sentence==). The decoder has written "Le", so its state $s_1$ "knows Le". Goal of this step: write word 2.

| Thing | Shape (lecture-style sizes) | What it is |
|---|---|---|
| $h_j$ | $d_h$ (e.g. 768) | encoder state of English word $j$ |
| $s_1$ | $d_s$ (e.g. 768) | decoder state: "what I've written so far" |
| $W_1,\ W_2$ | $d_a \times d_s$, $d_a \times d_h$ | project the state and each $h_j$ into one shared "comparison space" |
| $v$ | $d_a$ | turns a comparison vector into one number |
| $e_j,\ \alpha_j$ | 4 scalars | score and weight per English word |
| $c_2$ | $d_h$ | context vector for this step |
| $W_o$ | $V \times (d_s{+}d_h)$, e.g. $50\text{K} \times 1536$ | output layer over the French vocabulary |

1. **Project the encoder states.** Compute $W_2 h_j$ for every $j$. These don't depend on the decoder step, so they're ==computed once and reused at every output word==.
2. **Project the decoder state.** Compute $W_1 s_1$ once and compare it against all four projected $h_j$.
3. **Score.** $e_j = v^\top \tanh(W_1 s_1 + W_2 h_j)$ gives $e = [0.3,\ 3.0,\ 1.4,\ 0.3]$: one relevance number per English word.
4. **Softmax.** $\exp(e) = [1.35,\ 20.09,\ 4.06,\ 1.35]$, which sum to $26.84$. Dividing gives $\alpha = [0.05,\ 0.75,\ 0.15,\ 0.05]$. These are ==positive and sum to 1==.
5. **Context.** $c_2 = 0.05\,h_1 + 0.75\,h_2 + 0.15\,h_3 + 0.05\,h_4$: one $d_h$-sized vector that is ==75% "cat"==.
6. **Predict.** Stack $z = [c_2 ;\ s_1]$ (1536 numbers). Then $W_o z + b$ gives one logit per French word (50K). Softmax gives $p(\text{chat}) = 0.81$, chien 0.06, noir 0.05. Take the argmax (greedy), or sample with top-k / top-p, to get **"chat"**.
7. **Update the state.** $s_2 = \text{RNN}(s_1,\ \text{embed}(\text{"chat"}),\ c_2)$. Now the state "knows Le chat". The next step repeats steps 2–7 with $s_2$. Step 1 is ==never redone==.

```mermaid
%%{init: {"themeVariables": {"fontSize": "22px"}, "flowchart": {"nodeSpacing": 30, "rankSpacing": 40}}}%%
flowchart TD
  H["h1 ... h4<br/>encoder states (computed once)"]
  S["s1<br/>decoder state, knows 'Le'"]
  H --> F
  S --> F
  F["1-3 · SCORE each word<br/>e_j = v · tanh(W1 s1 + W2 h_j)<br/>e = 0.3, 3.0, 1.4, 0.3"]
  F --> A["4 · SOFTMAX<br/>α = 0.05, 0.75, 0.15, 0.05"]
  A --> C["5 · CONTEXT<br/>c2 = Σ α_j h_j  (75% 'cat')"]
  C --> P["6 · PREDICT<br/>[c2 ; s1] → linear → softmax over 50K words"]
  P --> Y["'chat' (p = 0.81)"]
  Y --> U["7 · UPDATE<br/>s2 = RNN(s1, 'chat', c2)<br/>knows 'Le chat'"]
  U -. next step: repeat from SCORE .-> F
```

```python
# once per source sentence
Hp = H @ W2.T                          # (T_x, d_a)  projected encoder states
# one decoding step (s_prev = s1)
q   = W1 @ s_prev                      # (d_a,)      projected decoder state
e   = np.tanh(Hp + q) @ v              # (T_x,)      scores  [0.3, 3.0, 1.4, 0.3]
a   = np.exp(e) / np.exp(e).sum()      # (T_x,)      weights [0.05, 0.75, 0.15, 0.05]
c   = a @ H                            # (d_h,)      context vector c2
p   = softmax(W_o @ np.concatenate([c, s_prev]) + b)   # (V,) next-word probabilities
y   = p.argmax()                       # "chat"
s_new = rnn_cell(s_prev, embed(y), c)  # s2, ready for the next step
```

> [!tip] Intuition
> - **Why project with $W_1$, $W_2$ first:** $s$ and $h$ live in different spaces (decoder vs encoder) and can have different sizes. The projections map both into ==one shared space where they can be compared==.
> - **Why the scoring network is cheap:** at 768 dims it has only about 1.2M parameters ($W_1$, $W_2$, $v$), while the output layer $W_o$ has about 77M ($1536 \times 50\text{K}$). Attention adds little to the size of the model. ==Its real cost is running it $T_x$ times for every output word==.
> - **Why $s_1$ and not $s_2$ asks the question:** you decide where to look before you write the word. $s_2$ only exists after "chat" is chosen.
> - **Memory hook:** ==project → score → softmax → mix → predict → update==. Only the decoder state changes between steps, and that's what moves the attention.

> [!example] In plain words
> Picture a translator with a highlighter. Before writing each French word, they glance at their own notes ("I've written *Le*"), rate how useful each English word is right now (scores), turn the ratings into percentages (softmax), and blend the highlighted words into one summary (context). They write the most likely French word from summary + notes, then update their notes. The English sentence is underlined once, at the start, and never re-read from scratch.

> Note: the 2014 paper wires one step slightly differently. It builds $c_i$ from $s_{i-1}$, then the new state $s_i = f(s_{i-1}, y_{i-1}, c_i)$, then predicts $y_i$ from $(s_i, y_{i-1}, c_i)$. The lecture predicts from $[c_2; s_1]$ and then updates. The idea is the same; only the order of the last two boxes differs.


- **Decoder state update:** the new state is built from the *previous state + the word just written + the context just used*. So ==s2 "knows" it has written "Le chat"==. **s is the "me"** in =="how relevant is this input word to me, right now?"==

![additive attention 14 decoder state update](attachments/additive-attention-14-decoder-state-update.png)

- Same RNN as lecture 2, with ==one upgrade: the context vector is now a third input==. Each new state is built from the previous state, the word just written, and the context just used ($s_0 \to s_1$ uses "Le" and $c_1$; $s_1 \to s_2$ uses "chat" and $c_2$).

$$s_i = \tanh\!\big(W_s\, s_{i-1} + W_y\, E[y_i] + W_c\, c_i\big)$$

> [!tip] Intuition
> - $W_s s_{i-1}$: carry forward ==what I've written so far==, the running memory.
> - $W_y E[y_i]$: add the word I just wrote, as its embedding, so the state knows that word has been said.
> - $W_c c_i$: add what I was looking at when I wrote it, so ==the state remembers where the attention just was==. That helps the next step move on, e.g. from "cat" to "black".
> - tanh keeps the state bounded, as in any vanilla RNN. Real systems use a GRU or LSTM cell with the same three inputs.
> - Memory hook: ==new state = old state + word said + where I looked==.

> Note: the formula is a generic vanilla-RNN form of the slide's rule. The 2014 paper uses a GRU-style cell and orders the inputs slightly differently (see the Note above).

> [!example] In plain words
> The encoder states $h_1 \dots h_4$ are the source sentence with notes in the margin. They are written once and never change. The decoder state $s$ is the translator's own notepad: "I've written *Le chat*, an adjective is probably next." Only the notepad changes, and because the question comes from the notepad, a new notepad means new attention.

# 7. The loop, and when it stops
- The same step repeats. ==Only the decoder state changes==, and a fresh state gives fresh scores and fresh weights.
- The decoder **stops itself** by writing a special end-of-sequence token.
- ==**Input and output lengths don't need to match**== ("I am hungry" → "J'ai faim"). The English sentence is encoded once, and every step looks at all of it.

![additive attention 07 loop until end](attachments/additive-attention-07-loop-until-end.png)

# 8. Steps 2 and 3 in numbers: the state moves the attention
- Step 2: s1 (knows "Le") gives cat 0.75, so c2 is mostly cat and the decoder writes **chat**.
- Step 3: s2 (knows "Le chat") gives black 0.80, so c3 is mostly black and the decoder writes **noir**.

![additive attention 08 steps 2 and 3](attachments/additive-attention-08-steps-2-and-3.png)

- French puts the adjective *after* the noun, so ==the **attention lines cross**==. ==A fixed word-by-word rule could never do this.==

![additive attention 09 attention crosses](attachments/additive-attention-09-attention-crosses.png)

# 9. The alignment (attention weights) matrix
- **Rows** = the output (French) word being written, **columns** = the input (English) words. ==**Each row sums to 1.**==
- Bright cells **don't follow the diagonal**: the crossing shows up as a broken diagonal.
- This is ==**not self-attention**==. One sequence (French) attends to *another* (English), so in general ==the matrix is **rectangular**==. In self-attention a sentence attends to itself, so the matrix is square.
- You'll keep seeing this matrix for as long as you work with Transformers.

![additive attention 10 alignment matrix](attachments/additive-attention-10-alignment-matrix.png)

# 10. The paper: "Jointly Learning to Align and Translate"
- *Neural Machine Translation by Jointly Learning to Align and Translate* (Bahdanau, Cho, Bengio, 2014). The weights are written $\alpha_{ij}$ (output word i, input word j).
- "European Economic Area" → "zone économique européenne": French reverses the order, and the learned weights reverse with it, **off the diagonal**.
- ==Nobody programmed the alignment. **It falls out of training**==, which is the "jointly learning to align" in the title.

![additive attention 11 paper heatmap](attachments/additive-attention-11-paper-heatmap.png)

---

# 11. From scores to weights: softmax
$$\alpha_{ij} = \frac{\exp(e_{ij})}{\sum_k \exp(e_{ik})}$$

> [!tip] Intuition
> - $e_{ij}$: the raw score for output word $i$ looking at input word $j$. It can be any number, even negative.
> - **Why exp:** it makes every score positive, so there are no negative weights, and it **stretches the gaps**: each +1 in score multiplies the weight by $e \approx 2.7$, so the best match clearly wins.
> - **Why divide by the sum over $k$:** it rescales so the row adds to exactly 1. The sum runs over the input words only, which is why each row of the alignment matrix sums to 1.
> - Order is preserved, so a bigger score always means a bigger weight, but nothing gets a hard 0. The softmax stays smooth and trainable.
> - Memory hook: "exponentiate, then share out the pie."

- Softmax turns ==any list of scores into positive weights that sum to 1==, and big scores become big weights.
- The pipeline ==**score → softmax → weighted average has not changed since 2014**==. Everything that changed since then is ==*how the score is computed*== (category 1).

![additive attention 12 scores to weights](attachments/additive-attention-12-scores-to-weights.png)

> Note: the numbers on this slide are illustrative. The exact softmax of [2, 4, 1, 3] is ≈ [0.09, 0.64, 0.03, 0.24].

# 12. Why it's called *additive* attention
Bahdanau's scoring function f is ==a tiny one-layer network==:
$$e_{ij} = v^\top \tanh\!\left(W_1\, s_{i-1} + W_2\, h_j\right)$$

> [!tip] Intuition
> - $s_{i-1}$: the decoder state **before** writing word $i$ (the asker). $h_j$: one encoder state (the one being asked).
> - $W_1, W_2$: $s$ and $h$ can have different sizes and live in different spaces. The two matrices map both into one shared space of size $d_a$, so adding them makes sense.
> - **+** then **tanh**: $W_1 s + W_2 h$ equals one matrix applied to $[s ; h]$, so this is just a one-hidden-layer MLP on the pair. tanh is the non-linearity, which lets the score capture "this word matters *given* what I've written". It also keeps each feature in (−1, 1).
> - $v^\top$: a learned direction that says which combined features mean "relevant". The dot product collapses the $d_a$-vector to **one number**.
> - Memory hook: **project, add, squash, read out**.

- **W1, W2:** project s and h into the *same* dimension so they can be added element-wise.
- **+ :** ==the two vectors meet through an **addition**, hence the name *additive*==.
- **tanh:** adds non-linearity (range −1 to 1). Without it the whole thing would be linear.
- **v (learned):** a dot product with v ==collapses the vector into **one scalar**==, which is the score.

![additive attention 13 additive score](attachments/additive-attention-13-additive-score.png)

- **Cost:** it's ==a whole extra network run once **per (output, input) pair**==, which means extra parameters and extra compute.

> [!example] In plain words
> For a 20-word source and a 20-word translation, that tiny network runs $20 \times 20 = 400$ times, each run with its own add, tanh and dot product with $v$. The next lecture swaps the whole network for a single dot product $s \cdot h$, which a GPU computes for all pairs at once as one matrix multiply.

---

> [!question] Interview questions
> **Q1. Why did attention fix the seq2seq bottleneck, beyond "more memory"?**
> The decoder gets ==direct, content-addressed access to every encoder state== at every step. Information no longer has to survive a fixed-size vector, and gradients reach each $h_j$ through one hop instead of backpropagating through the whole recurrent chain.
>
> **Q2. Show the additive score is just a one-hidden-layer MLP, and count its parameters.**
> $W_1 s + W_2 h = [W_1\ W_2]\,[s;h]$, so $e = v^\top \tanh(W[s;h])$ ==is an MLP on the concatenated pair==. Parameters: $d_a(d_s + d_h) + d_a$. E.g. $d_s = 1000$, $d_h = 2000$ (bi-RNN), $d_a = 1000$ gives about 3.0M.
>
> **Q3. Additive vs dot-product: compute and memory?**
> Both are $O(T_{out}\,T_{in}\,d)$ FLOPs, but additive must materialise a $T_{out} \times T_{in} \times d_a$ tensor for the tanh, which is not one matmul. Dot-product is ==a single GEMM $QK^\top$ with only a $T_{out} \times T_{in}$ score matrix==, which is why the Transformer paper calls it much faster and more space-efficient in practice. Trick: $W_2 h_j$ doesn't depend on $i$, so precompute it once per sentence.
>
> **Q4. Why does scaled dot-product need $1/\sqrt{d_k}$ while additive doesn't?**
> With unit-variance components, $q \cdot k$ has ==variance $d_k$== (64 at $d_k = 64$), so large scores saturate the softmax and kill gradients; dividing by $\sqrt{d_k}$ restores variance 1. Additive scores are bounded by $\|v\|_1$ because tanh lives in $(-1, 1)$. Vaswani et al. note additive beat *unscaled* dot-product at large $d_k$.
>
> **Q5. Misconception: "the attention weights explain the model's decision."**
> ==Attention weights are not faithful explanations== (Jain and Wallace, 2019: different weight patterns can give the same output). Also, soft attention has no memory of what was already covered, so classic NMT could repeat or skip source words, which coverage models (Tu et al., 2016) addressed.
>
> **Q6. Why softmax (soft) rather than picking the single best source word (hard)?**
> Soft attention is ==a convex combination, so it is fully differentiable== and trains with plain backprop. Hard selection is a discrete sample and needs high-variance estimators like REINFORCE (as in the hard-attention variant of Show, Attend and Tell).
>
> **Q7. Where does Bahdanau attention live in today's GPT / Llama / DeepSeek / Qwen-style models?**
> The pattern survives, the score doesn't: they use ==scaled dot-product attention== (with GQA, or MLA in DeepSeek) inside fused kernels like FlashAttention. Bahdanau is cross-attention with $Q = s_{i-1}$ and $K = V = h_j$; decoder-only LLMs use causal self-attention, while encoder-decoder models (T5, Whisper) keep cross-attention.

# Recap
- **Fix:** keep **all** the encoder states, and at every output word look back at them with weights α that sum to 1.
- **Attention = score → softmax → weighted average.** The average is the context vector, **rebuilt fresh at every output word**.
- **Decoder state s** is the asker. Updating it with each word written is what moves the attention from step to step.
- **Additive score:** $v^\top \tanh(W_1 s + W_2 h)$. The two vectors meet through **addition**.
- The alignment is **learned**, and shows up in the heatmap as bright cells off the diagonal.

**Next ([Dot-Product Attention](4-dot-product-attention.md)):** Luong (2015) asks what happens if the score is *just a multiplication*. That leads to dot-product attention, then **scaled dot-product attention** (Attention Is All You Need, 2017), the score used inside Llama, DeepSeek and Kimi.

# Resources:
1. Video: https://www.youtube.com/watch?v=6yIe4ekER14 (Vizuara, The Attention Family, Lecture 3)
2. Slides: https://lecture3-attention-mechanisms.vercel.app
3. Paper: https://arxiv.org/abs/1409.0473
