Turn a model's own best work into its next training data: STaR, GRPO, DAPO, self-made homework, and why diversity runs out
Previous: [Feedback, Tools and Planning](4-feedback-tools-and-planning.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - The master loop: ==sample many answers → keep or reward the good ones → train on them → repeat==.
> - **STaR**: keep correct reasoning, and rescue failures by showing the answer as a hint.
> - **GRPO**: score each answer against the average of its own group. No separate critic model.
> - **DAPO**: fixes that make long-reasoning RL stable. ==Skip questions that are all right or all wrong==, because they teach nothing.
> - RL mostly makes the model **more reliable at what it can already do** (majority@k rises). New abilities (pass@k) are much harder to get.

# 1. Close the loop
- [Note 2](2-test-time-scaling.md) showed that the right answer is often in the pile. Train-time scaling teaches the model to ==say it first==.

```mermaid
graph LR
    M[Model] --> S[Sample many answers]
    S --> V[Verifier scores them]
    V --> T[Train on the good ones]
    T --> M
```

> [!example] In plain words
> You solve 100 practice problems, check the answer key, and re-study only the ones you got right *and understood*. Next week you solve problems of that kind on the first go.

- Why it matters: compute spent on the model's own outputs can replace model size. DAPO took a 32B model to 50% on AIME 2024 (a hard math contest).

# 2. STaR: the Self-Taught Reasoner

![STaR keeps correct reasoning, rescues failures with a hint, and fine-tunes](attachments/self-improving-agents-anim-08-star.gif)

![The full STaR algorithm, including the hint path at the bottom](attachments/self-improving-agents-shot-09-star-method.png)
*The full STaR algorithm, including the hint path at the bottom. Source: CS329A Part 6, 27:13.*

1. Start with a few worked examples and a big set of questions with known answers.
2. The model writes reasoning plus an answer for each question.
3. **Right answer?** Keep the reasoning. **Wrong?** Show it the correct answer as a hint and ask it to explain why. This is ==rationalization==.
4. Fine-tune on all of it, with the hint removed. Repeat.

- **Why bother with the hint?** Training only on successes teaches nothing about problems it cannot solve yet.
- Result: on CommonsenseQA it matched a much larger setup at 72.5% using about 87% of the training data. On grade-school math (GSM8K), rationalization did not add much.
- **Weak spots:** a right answer can come from wrong reasoning, and gains flatten after a few rounds.
- Relatives: **V-STaR** adds a verifier to the loop. **Quiet-STaR** moves the thinking inside the model instead of writing it out.

---

# 3. GRPO: reinforcement learning without the critic
**Background.** In RL, the model tries, gets a reward, and becomes more likely to repeat what worked. The classic algorithm, PPO, holds up to four large models in memory: old policy, new policy, reward model and a **critic** that guesses "how well do we normally do here?"

**GRPO's idea** (from DeepSeekMath): do not train a critic. ==Sample a group of answers to the same question and use the group's average as "normal".==

![Rewards for eight answers become positive and negative advantages](attachments/self-improving-agents-anim-09-grpo.gif)

$$\hat{A}_i=\frac{r_i-\text{mean}(r_1,\dots,r_G)}{\text{std}(r_1,\dots,r_G)}$$

> [!tip] Intuition
> - $r_i$: the reward for answer i. $G$: how many answers you sampled (the lecture uses 64).
> - Subtract the mean: ==are you better than your classmates?== Above average is pushed up, below average is pushed down.
> - Divide by the spread: keeps the size of the push similar for easy and hard questions.
> - Worked example: rewards 1,0,0,1,0,0,0,1. Mean 0.375, std 0.484. Right answers get +1.29, wrong ones get −0.77.
> - Memory hook: **grading on a curve**.

- Starting point mattered as much as the algorithm: DeepSeekMath began from a **code** model and mined about 120B tokens of good math from the web.
- GRPO lifted the 7B model on the MATH benchmark from 46.8% to 51.7%.

> Note: one lecture slide compares that 51.7% with GPT-3.5's score on AIME. The 51.7% is on **MATH**, an easier benchmark.

# 4. DAPO: making it work on long reasoning
Plain GRPO on a 32B model stalled near 30% on AIME. Each fix answers one failure:

| Problem | What goes wrong | Fix | AIME 2024 |
|---|---|---|---|
| (baseline) | | plain GRPO | 30% |
| Answers cut off mid-thought get punished | noisy reward | overlong filtering | 36% |
| Model gets too sure, stops exploring (**entropy collapse**) | clipping holds back rare good tokens | asymmetric clipping ("clip-higher") | 38% |
| Rambling | length explodes | soft penalty near the limit | 41% |
| Long bad answers count too little per token | uneven weighting | loss per token, not per answer | 42% |
| ==All-right or all-wrong groups== | advantage is 0, compute wasted | **dynamic sampling**: skip them, draw more | 50% |

> [!tip] Intuition
> - **Entropy** = how varied the model's choices are. Too low: it repeats itself and stops discovering. Too high: noise.
> - Dynamic sampling is the most reusable idea: ==learning needs contrast==. If everyone passes or everyone fails, the exam told you nothing.

- **Watch three dials while training:** response length, entropy, and the share of samples that are fully correct.

---

# 5. Where does new training data come from?

## Absolute Zero: the model writes its own homework

![The proposer earns most for tasks that are hard but still solvable](attachments/self-improving-agents-anim-10-absolute-zero.gif)

- One model plays two roles. The **proposer** invents small coding tasks. The **solver** tries them. ==Running the code checks both==, so no human data is needed.
- Three task types, all from a (program, input, output) triple: hide the **output** (deduction), hide the **input** (abduction), or hide the **program** (induction).

$$r_{\text{propose}}=\begin{cases}0 & \text{if never solved}\\ 1-\bar{r}_{\text{solve}} & \text{otherwise}\end{cases}$$

> [!tip] Intuition
> - $\bar r_{\text{solve}}$: how often the solver succeeds. Always solved = reward 0 (too easy). Never solved = 0 (maybe impossible).
> - Best reward: ==barely solvable==, the edge of current ability. As the solver improves, the edge moves.
> - Memory hook: a gym partner who adds weight as you get stronger.

- It improved math too, although it trained only on code tasks.

## Diversity runs out
- One model generating its own data ends up with near-copies, and gains stop after a few rounds.
- **Multi-agent fine-tuning:** several generators plus critics, each specialized, debate and then train on the results. Answers stay varied, and accuracy keeps rising where single-agent training stalls.
- Cheap version: use different models or very different prompts.

# 6. What RL does and does not give you
- After GRPO, **majority@k went up, pass@k did not**. Translation: it became ==more consistent, not fundamentally smarter==.
- Whether RL can create really new abilities is still debated. Hedge accordingly in an interview.
- **SFT or RL?** Supervised fine-tuning when you have plenty of high-quality examples: simple and stable. RL when you have a strong checkable reward and few examples: more generalization, harder to get right.
- **Learning from failures** is still an open problem. Most recipes throw the failures away.

> [!question] Interview questions
> 1. **Why does GRPO save memory over PPO?** It drops the critic/value model and uses ==the group mean as the baseline==.
> 2. **What happens in GRPO when all rewards in a group are equal?** Every advantage is 0 (the std is 0 too, so code adds a small ε). No gradient. DAPO's ==dynamic sampling== filters these groups out.
> 3. **Why does STaR need rationalization?** Without it the training set only covers already-solved problems, so there is ==no signal on the frontier==.
> 4. **RL raised pass@1 but not pass@k. Did the model learn?** It moved probability onto answers it could already produce. Useful and real, but ==not new capability==.
> 5. **Design a curriculum with no human prompts.** Proposer/solver self-play, reward tasks near 0 < success < 1, execution as referee, a buffer of past tasks to force variety, and safety checks on proposed programs.
> 6. **Entropy is collapsing at step 200. What do you do?** Loosen the upper clip, raise sampling temperature, check for reward saturation, add harder or more varied prompts.

# Recap
- Sample, score, train, repeat: test-time search becomes train-time skill.
- STaR filters. GRPO compares within a group. DAPO keeps long runs stable.
- Learning needs contrast: aim at tasks the model solves *sometimes*.
- Diversity and verification are the two fuels. Either one running out stops the loop.

**Next:** [Evolving the Harness](6-evolving-the-harness.md). Training weights is slow and costly. What if we improve everything *around* the model instead?

# Resources:
1. CS329A Part 6, Train Time Scaling/Scaling RL: https://www.youtube.com/watch?v=yVnmHSAy3ck
2. CS329A Part 9, Future Research Areas: https://www.youtube.com/watch?v=AyO6wyu4DEg
3. STaR (Zelikman et al., 2022): https://arxiv.org/abs/2203.14465
4. DeepSeekMath / GRPO (2024): https://arxiv.org/abs/2402.03300
5. DAPO (2025): https://arxiv.org/abs/2503.14476
6. Absolute Zero (2025): https://arxiv.org/abs/2505.03335
