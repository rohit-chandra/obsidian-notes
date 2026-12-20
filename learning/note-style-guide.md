Note Style Guide: how lecture/study notes in this vault are written (reference for me and for Claude)
Example notes: [Additive Attention](llms/attention/3-additive-attention.md) · [RoPE and ALiBi](llms/attention/10-rope-alibi.md) · [KV Cache](llms/attention/11-kv-cache.md)

> [!important] Remember
> - Purpose: ==concise notes for staff-level AI Engineer interviews== (OpenAI / Anthropic / Google DeepMind).
> - Every note: ==highlights + intuition for every formula + interview questions==.
> - Images: ==hi-res (≥ ~2,000 px wide), full slide with all its info==, never a low-res screenshot or a cropped "overview".

# 1. Structure of a note (in this order)
1. **Header:** a one-line description, then `Previous: [Before Attention](2-before-attention.md) · Map: [The Attention Family](1-the-attention-family.md)` (or the series map).
2. **`> [!important] Remember`:** the 3–5 one-line takeaways of the lecture.
3. **Numbered `#` sections** in lecture order (0. Recap of the previous lecture, 1. Where it sits on the map, …), with `---` between big parts.
4. **`> [!question] Interview questions`:** 5–7 frontier-lab-level Q&As, placed before the Recap.
5. **`# Recap`:** 5–7 bullets.
6. `**Next:** [Additive Attention](3-additive-attention.md)`: one line on what comes next.
7. **`# Resources:`** video, slides, lab/Colab, papers (arXiv links).

# 2. Writing rules
- **Concise bullets**, in my own words. Cover every concept in the video, with the lecture's key numbers and examples.
- **`==highlight==`** the must-remember phrases, about 2–4 per section. Never highlight whole paragraphs, and never inside LaTeX.
- **Formulas in LaTeX** (`$…$`, `$$…$$`).
- **Under every important formula:**
  ```
  > [!tip] Intuition
  > - what each piece is and WHY it is there (the problem it solves)
  > - a one-line memory hook or analogy
  ```
- **For genuinely hard topics:**
  ```
  > [!example] In plain words
  > 2–4 sentences with an everyday analogy or a tiny concrete example
  ```
- **Check every number** (run it in Python). If the lecture or slides are wrong, add a one-line `> Note:` with the correction instead of copying the mistake.
- **Interview questions** mix: a "why" question, a derivation/math question, a cost trade-off (compute / memory / KV cache), a misconception or failure mode, and "what do modern models (Llama / DeepSeek / Qwen / GPT) actually do". Answers take 1–3 lines with the key phrase `==highlighted==`.
- **Length:** about 1,500–2,200 words per lecture, callouts included.

# 3. Image rules
- Put each image **right under the bullets it illustrates**: one per distinct diagram or concept, about 10–14 per lecture. Skip title, plan and divider slides.
- **Use the full slide with all its information:** title, diagram, bullet points, and the takeaway box with every click revealed. Don't crop to just the diagram (the "overview").
- **Hi-res and clean:** render from the lecture's slide deck (the vercel app), not from video frames, so there are no pen marks or webcam corner. Target about 2,000–2,750 px wide. Drop only the deck's footer.
- **Store** in the folder's `attachments/` as `<topic-prefix>-NN-<short-desc>.png`. Embed with `![Description](attachments/filename.png)`.
- **Fallback:** if the deck is unavailable (for example, password-protected), use the highest-quality video frame and say so in the note.

# 4. File & naming conventions
- Lecture notes: `learning/llms/<series>/<n>-<short-name>.md`, e.g. `learning/llms/attention/10-rope-alibi.md`.
- Link notes in a chain: Previous → Next.
