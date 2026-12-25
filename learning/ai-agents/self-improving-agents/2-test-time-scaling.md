Make a fixed model better without training it: let it try many times, revise, or search, and spend compute at the moment of answering
Previous: [The Self-Improvement Map](1-the-self-improvement-map.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - Models ==know more than they show on the first try==. Sampling many answers reveals it.
> - **Coverage (pass@k)** = share of problems solved by at least one of k tries. Plotted against the log of k, it keeps climbing.
> - Two ways to spend extra compute: **parallel** (many fresh tries) and **sequential** (revise one try). Mixing them usually wins.
> - Extra thinking helps most on easy and medium problems. ==For the hardest ones, a better-trained model still wins.==
> - None of this matters without a way to pick the right try. That is the next note.

# 1. Three places to spend compute
| Stage | What happens | Analogy |
|---|---|---|
| **Pre-training** | read the internet, months of GPUs | going to school |
| **Fine-tuning / RL** | learn to follow instructions and reason | job training |
| **Test time (inference)** | think longer or try more often on *this* question | taking your time in the exam |

- For years nearly all the money went into the first stage. Since about 2024, ==test time is a real scaling knob too==.

# 2. Large Language Monkeys: just ask again
- Named after the "infinite monkeys with typewriters" idea. Ask the same model the same question k times, then let a verifier pick a correct answer.
- Result from the paper: a small Llama 3 8B, sampled many times, ==overtakes one try from GPT-4o== on several math and coding benchmarks.

![One hundred tries at a problem with a 5% success rate](attachments/self-improving-agents-anim-03-sampling.gif)

**The math for one problem.** If each try is right with probability $p$:

$$\text{pass@}k = 1-(1-p)^k$$

> [!tip] Intuition
> - $(1-p)$: chance that one try fails. $(1-p)^k$: chance that **all** k tries fail (independent tries multiply).
> - $1 - \dots$: so at least one works.
> - With $p = 0.05$: 14 tries give 51%, 45 tries give 90%.
> - Memory hook: ==one key in twenty opens the door; bring a big key ring.==

![Coverage climbs with the number of samples; the dashed line is one GPT-4o try](attachments/self-improving-agents-shot-02-repeated-sampling-coverage.png)
*Coverage climbs with the number of samples; the dashed line is one GPT-4o try. Source: CS329A Part 2, 2:18. Llama-3-8B and 70B on four benchmarks.*

## Why a whole benchmark follows a power law
- One problem approaches 100% exponentially fast. But a **benchmark** improves much more slowly, following roughly:

$$1-\text{pass@}k \;\approx\; a\,k^{-b}$$

> [!tip] Intuition
> - Left side: the share of problems still **unsolved** after k tries.
> - $a$ and $b$ are fitted numbers. Bigger $b$ = the model benefits more from extra tries.
> - Why not exponential? Because of a ==long tail of very hard problems==: easy ones are solved at once, and then only problems with tiny $p$ (one in 1,000, one in 10,000) are left.
> - Memory hook: picking cherries. The low branches empty fast; each further cherry needs a taller ladder.

- Practical use: fit $a$ and $b$ on a few samples, then ==predict how many tries you need== for a target coverage before you pay for them.

---

# 3. Parallel or sequential?

```mermaid
graph LR
    Q1[Question] --> A1[Try 1] & A2[Try 2] & A3[Try 3] --> P[Pick the best]
    Q2[Question] --> B1[Draft] --> B2[Revise] --> B3[Revise again] --> F[Final]
```

| | Parallel sampling | Sequential revision |
|---|---|---|
| Analogy | ask 10 friends separately | one friend rewrites the draft 10 times |
| Good at | exploring different approaches | fixing small mistakes |
| Speed | fast (run together) | slow (must wait) |
| Risk | needs a good picker | can get stuck in its first bad idea |

- Google DeepMind's study (*Scaling LLM Test-Time Compute Optimally*): **easier problems prefer more sequential** revision. Harder ones need a mix, and the best ratio is less clear.
- Compared with training a bigger model, extra test-time compute was ==the better deal on easy and medium questions, and the worse deal on the hardest==.

> [!example] In plain words
> If you nearly know the answer, checking your working helps. If you have no idea how to start, re-reading your blank page does not help. You need a different approach, or you need to have studied more.

## Beam search with a step scorer
- Do not wait for the end: at every reasoning step, sample a few next steps, score them, ==keep the best two and drop the rest==. The scorer is a *process reward model* ([note 3](3-verifiers-and-reward-models.md)).

---

# 4. Archon: let a search design the recipe
Many inference tricks exist. Archon treats each as a building block and searches for the best stack.

| Block | What it does |
|---|---|
| Generator | sample answers, maybe from several models |
| **Fuser** | read all k answers and write one better answer |
| Critic | list strengths and weaknesses |
| Ranker | sort the answers |
| Unit-test writer + evaluator | make checks, then judge answers against them |

![Fusing answers (red, purple) beats even an oracle that picks the single best one (blue)](attachments/self-improving-agents-shot-03-fusion-vs-oracle.png)
*Fusing answers (red, purple) beats even an oracle that picks the single best one (blue). Source: CS329A Part 2, 52:23.*

- Surprise in that chart: **fusion beats a perfect picker**. An oracle can only choose one of the existing answers. ==A fuser can combine the good half of one with the good half of another.==
- Stacking layers (generate → critique → rank → fuse → repeat) kept helping, a bit like adding layers to a neural network.
- The recipe is found with **Bayesian optimization** (a smart search that uses past results to choose the next recipe to test), under a budget of model calls.
- Reported gain: +14.1% on average over a single call to GPT-4o or Claude 3.5 Sonnet, using open models.

---

# 5. AlphaCode: sampling at industrial scale

![AlphaCode: sample a huge number of programs, filter and cluster them, submit only ten](attachments/self-improving-agents-shot-04-alphacode-pipeline.png)
*AlphaCode: sample a huge number of programs, filter and cluster them, submit only ten. Source: CS329A Part 7, 4:23.*

- Problem: programming contests. You may submit only about 10 answers, so ==selection matters as much as generation==.
- **Recipe:** up to 1 million programs per problem → drop those failing the example tests → **cluster** programs that behave the same on new inputs → submit one from each of the biggest clusters.
- Why cluster? Ten copies of the same idea waste ten submissions. Clustering forces variety.

| | AlphaCode (2022) | AlphaCode 2 (2023) |
|---|---|---|
| Base model | trained from scratch | fine-tuned Gemini Pro family |
| Picker | filter + cluster | filter + cluster + **learned scoring model** |
| Problems solved | 25% | 43% |
| Ranking | about the median contestant | better than 85% of contestants |
| Samples needed | 1,000,000 | ==about 100 to match AlphaCode== |

- Lesson: a better model and a better picker beat brute force by a factor of 10,000 in samples.

# 6. Costs to say out loud in an interview
- **Money** grows linearly with k. Coverage grows roughly with log k. So ==each extra point costs more than the last==.
- **Latency:** parallel tries barely add waiting time. Sequential ones do.
- **Diversity:** near-identical samples add nothing. Raise temperature moderately (too high gives gibberish), vary prompts, or mix models.

> [!question] Interview questions
> 1. **Per-problem success is exponential in k, but benchmark coverage is a power law. Why?** ==A heavy tail of problems with tiny per-try success.== Averaging many exponentials with very different rates gives a power law.
> 2. **You have 100 model calls per question. How do you spend them?** Measure difficulty first. Easy: few samples plus revision. Hard: more parallel variety, step scoring, then fuse the top 5. Always ==reserve budget for verification==.
> 3. **pass@k is up but pass@1 is flat. What does that tell you?** The knowledge is there but the model does not rank it first. That gap is ==exactly what RL or distillation can close== ([note 5](5-train-time-self-improvement.md)).
> 4. **Why can fusion beat an oracle selector?** The oracle is limited to existing answers; ==fusion can build a new one==.
> 5. **When is test-time compute the wrong tool?** When $p \approx 0$: no number of tries finds an answer the model cannot produce. Also when verification is impossible or latency is tight.
> 6. **What do modern reasoning models do?** They internalize this: long thinking traces with self-checking and backtracking are ==sequential search trained into the weights==.

# Recap
- Try many times: $1-(1-p)^k$ for one problem, a power law across a benchmark.
- Parallel explores, sequential polishes, fusion combines.
- Easy and medium problems: spend at test time. Hardest: train a better model.
- Sampling fills the pile. Selection decides whether you profit from it.

**Next:** [Verifiers and Reward Models](3-verifiers-and-reward-models.md). The right answer is somewhere in the pile. How do we find it automatically?

# Resources:
1. CS329A Part 2, Test-Time Compute Scaling: https://www.youtube.com/watch?v=-Ggc37xLj_Y
2. CS329A Part 7 (AlphaCode section): https://www.youtube.com/watch?v=Uni9dqyuuDM
3. Large Language Monkeys (Brown et al., 2024): https://arxiv.org/abs/2407.21787
4. How Do Large Language Monkeys Get Their Power (Laws)? (2025): https://arxiv.org/abs/2502.17578
5. Scaling LLM Test-Time Compute Optimally (Snell et al., 2024): https://arxiv.org/abs/2408.03314
6. Archon (Saad-Falcon et al., 2024): https://arxiv.org/abs/2409.15254
7. AlphaCode: https://arxiv.org/abs/2203.07814 and AlphaCode 2 report: https://storage.googleapis.com/deepmind-media/AlphaCode2/AlphaCode2_Tech_Report.pdf
