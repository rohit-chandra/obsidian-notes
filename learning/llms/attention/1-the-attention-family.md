
> [!important] Remember
> - Every attention variant changes one of **7 knobs**: scoring, connectivity, heads/KV cache, sub-quadratic, implementation, position, domain.
> - The knobs serve 4 goals: better computation, lower cost, faster hardware execution, order/input awareness.
> - Standard attention costs $O(n^2)$, and much of the family exists to cut that cost.

Here are different categories:

1. **Scoring:** ==How the raw attention score is calculated.==
2. **Connectivity:** ==Which tokens are permitted to attend to others== (e.g., causal masking).
3. **Heads & KV Cache:** How attention heads are arranged and how the KV cache is utilized.
4. **Sub-quadratic:** ==Techniques used to reduce the computational complexity from the standard O(n2)==
5. **Implementation:** The actual kernel implementation on a GPU (e.g., _FlashAttention_).
6. **Position:** How the model injects information about the order of tokens (e.g., _RoPE_, _Sinusoidal_).
7. **Domain:** The input domain being handled (e.g., text, image, video, or graph).

> [!tip] Intuition: why attention is $O(n^2)$
> - Each of the $n$ tokens scores itself against all $n$ tokens, which gives an $n \times n$ grid of scores.
> - Double the sequence length and the grid gets 4× bigger, in both compute and memory.
> - Memory hook: a room of $n$ people where everyone shakes everyone's hand.

![attention family 01 seven categories map](attachments/attention-family-01-seven-categories-map.png)


# What attention Mechanism is trying to improve

- **Computation:** Researchers aim to improve the raw mathematical operations, specifically how the attention score is calculated. This directly relates to the Scoring and Connectivity categories.

- **Cost:** This focuses on ==reducing both compute and memory requirements==. This is addressed by the Heads & KV Cache and Sub-quadratic categories, which seek to move away from the standard quadratic complexity.

- **Implementation:** This area targets ==how the architecture is executed on hardware (GPUs)==, focusing on efficiency and speed. Innovations here fall into the Implementation category, with _FlashAttention_ being a prime example.

- **Order and Input:** This involves ==how the model understands sequence or spatial structure==. This relates to the Position and Domain categories.

![attention family 02 four things to improve](attachments/attention-family-02-four-things-to-improve.png)


# Example: Llama3

![attention family 03 llama3 five choices](attachments/attention-family-03-llama3-five-choices.png)


![attention family 04 model card table](attachments/attention-family-04-model-card-table.png)



> [!question] Interview questions
> **Q1. Where exactly does the $O(n^2)$ come from, and when does it actually dominate?**
> The $QK^\top$ score matrix is $n \times n$, so scores plus the weighted sum of V cost $\approx 4n^2d$ FLOPs per layer. The projections and MLP of a classic block cost $\approx 24nd^2$, so ==attention only dominates once $n \gtrsim 6d$== (about 24K tokens at $d = 4096$).
>
> **Q2. Why divide the score by $\sqrt{d_k}$? (scoring knob)**
> If the entries of q and k have unit variance, $q \cdot k$ is a sum of $d_k$ terms, so $\mathrm{Var}(q \cdot k) = d_k$. Dividing by $\sqrt{d_k}$ ==brings the variance back to 1==, so the softmax doesn't saturate into a near one-hot output with vanishing gradients.
>
> **Q3. Does FlashAttention make attention sub-quadratic?**
> No, a common misconception. It is ==exact attention with the same $O(n^2)$ FLOPs==, and it belongs to the implementation knob. Tiling plus an online softmax means the $n \times n$ matrix never reaches HBM, so memory drops to $O(n)$ and speed comes from fewer memory reads and writes. For scale: one fp16 score matrix at 128K tokens is 32 GiB per head.
>
> **Q4. Size the KV cache for Llama 3 8B and show why the heads knob matters.**
> Per token it is $2 \times 32 \text{ layers} \times 8 \text{ KV heads} \times 128 \times 2\,\text{B} = 128$ KiB. That is 16 GiB for one 128K-token sequence, against 64 GiB with 32 KV heads (MHA). ==GQA gives a 4× smaller cache== for little quality loss.
>
> **Q5. During decoding, is attention still quadratic? What is the real bottleneck?**
> Each new token's query attends to $n$ cached keys, so the cost is $O(nd)$ per token and $O(n^2)$ only over the whole generation. The step is ==bound by memory bandwidth (reading the KV cache), not by compute==, which is why inference work targets the heads/KV knob (GQA, MQA, MLA, quantised KV).
>
> **Q6. How does causal masking (connectivity knob) make the KV cache possible?**
> A past token can never see future tokens, so ==its K and V never change once computed==, and they can be cached and reused. Masking also lets kernels skip fully masked tiles, which saves about half of the prefill compute. Masking alone (computing everything, then setting scores to $-\infty$) saves nothing.
>
> **Q7. Place a modern LLM on the 7 knobs.**
> Llama 3: scaled dot-product scoring, causal connectivity, GQA with 8 KV heads, full quadratic attention, FlashAttention-style kernels, RoPE with base 500,000, and text input. DeepSeek-V2/V3 change the heads knob with MLA (a compressed latent KV), and Mistral 7B changes connectivity with a sliding window. ==Most frontier models still use full quadratic attention== and make long context affordable through the KV cache, kernels and position scaling.

# Resources:

1. https://lecture1-attention-mechanisms.vercel.app/#/1

**Next:** [Before Attention](2-before-attention.md)
