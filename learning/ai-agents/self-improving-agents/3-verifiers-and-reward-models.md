How a machine tells a good answer from a bad one: tests, voting, outcome and process reward models, judges, and verifiers that check the verifier
Previous: [Test-Time Scaling](2-test-time-scaling.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - ==Generating is now easier than checking.== The distance between "a right answer is in the pile" and "we picked it" is the **generation-verification gap**.
> - **Majority voting** stops helping after roughly 10 to 50 samples, because on hard problems the right answer is rare.
> - **ORM** (outcome reward model) grades the final answer. **PRM** (process reward model) grades every step: better feedback, costlier labels.
> - Many weak verifiers, ==weighted by how trustworthy each one is==, beat one verifier.
> - The verifier is used twice: to **pick** answers at test time and to **train** the model. Any hole in it will be exploited.

# 1. The generation-verification gap

![Majority vote picks the popular wrong answer, a verifier finds the rare right one](attachments/self-improving-agents-anim-04-majority.gif)

![The blue line is what the model can produce. The others are what we manage to pick. The space between is the gap](attachments/self-improving-agents-shot-05-generation-verification-gap.png)
*The blue line is what the model can produce. The others are what we manage to pick. The space between is the gap. Source: CS329A Part 2, 16:43.*

- On easier problems (GSM8K, grade-school math) the lines are close. On harder ones (MATH) ==the gap is huge==.

> [!example] In plain words
> Ten witnesses describe a robber. Nine saw him from far away and agree on "tall, red jacket". One stood next to him and saw a blue jacket. Voting convicts the wrong man. A verifier checks the camera footage.

# 2. The ladder of verifiers
From most to least trustworthy:

| Verifier | Example | Weak point |
|---|---|---|
| **Formal proof checker** | Lean proves each step | only for formalized problems |
| **Run it** | unit tests, compiler, compare CUDA output with PyTorch | tests may miss cases |
| **Known answer** | the answer is 24 | needs labelled data |
| **Trained reward model** | ORM, PRM | fails on unfamiliar inputs |
| **LLM as judge** | "Is this correct? Score it" | overconfident, likes its own style |
| **Majority vote** | most common answer | fails when the truth is rare |

- Staff-level habit: ==push each check as far up this ladder as you can==, and use a judge only for what is left.

---

# 3. Outcome vs process reward models

![Outcome grading gives one score, process grading finds the broken step](attachments/self-improving-agents-anim-05-prm.gif)

## ORM: grade the ending
- First done in OpenAI's GSM8K paper (2021): sample 100 solutions per problem, label each right or wrong by its final answer, and train a small model to predict that label.
- At test time: sample many, score each, return the top one. Gains peaked near 400 samples and ==then fell==: with enough tries, some wrong answer will fool the verifier.
- With little training data (under about 1,000 examples for their 175B model), plain fine-tuning was better than a verifier.

## PRM: grade each step
- *Let's Verify Step by Step* (OpenAI, 2023): humans labelled about 800,000 reasoning steps (**PRM800K**) as good, bad or neutral.
- Score of a whole solution:

$$\text{score}(S)=\prod_{i=1}^{K} P(\text{step } i \text{ is correct})$$

> [!tip] Intuition
> - Multiplying means ==one bad step sinks the whole solution==, just as one wrong line ruins a proof.
> - Example from the animation: 0.98 × 0.97 × 0.05 × 0.40 = 0.019. The culprit, step 3, is obvious.
> - It solves **credit assignment**: which step deserves the blame?
> - Memory hook: an ORM is a pass/fail stamp. A PRM is a teacher's red pen.

| | ORM | PRM |
|---|---|---|
| Labels | cheap, automatic | expensive, per step |
| Catches "right answer, wrong reasoning" | no | ==yes== |
| Search guidance mid-solution | weak | strong |
| New failure | ignores the working | extra threshold to tune, can reward pretty but useless steps |

- In practice modern systems ==combine both==.

# 4. Math-Shepherd: step labels without humans
Problem: labelling steps by hand is slow. Idea: ==a step is good if you can still reach the right answer from it==.

![From step 1, three continuations are sampled; two reach the golden answer 24](attachments/self-improving-agents-shot-06-math-shepherd-auto-labels.png)
*From step 1, three continuations are sampled; two reach the golden answer 24. Source: CS329A Part 3, 41:12.*

$$y^{\text{soft}}_{s}=\frac{\#\{\text{continuations from } s \text{ that end correctly}\}}{N},\qquad y^{\text{hard}}_{s}=\mathbb{1}[\text{at least one ends correctly}]$$

> [!tip] Intuition
> - From the step, let the model finish the problem N times. In the slide 2 of 3 are right: soft label 2/3, hard label 1.
> - It is like judging a chess position by playing it out many times.
> - Weak spots: on ==hard problems no continuation succeeds==, so a good step gets 0. And a lucky finish can bless a wrong step.

- It matched or beat the human-labelled PRM on MATH. Using it as an RL reward made the generator itself better: the first full self-improvement loop in this series.

---

# 5. Weaver: a crowd of weak verifiers
- No single verifier is good everywhere, so ask 10 to 20 (reward models plus LLM judges) and combine.
- **Recipe:** normalize the scores → throw out the really bad verifiers → learn a weight for each → take the weighted vote.
- The clever part is ==learning the weights with almost no labels==. If independent verifiers often agree, they are probably both good. One that disagrees at random is probably noise. This is *weak supervision*, borrowed from Snorkel.
- Results from the lecture: an 8B model rose from just over 40% to about 70%, close to 70B-class performance with majority voting. With 70B models it reached 86.2%, near o3-mini.
- Running 20 judges is expensive, so they **distilled** the crowd into a 400M-parameter model that keeps about 97% of the accuracy with over 99% less compute.

> [!example] In plain words
> You ask five friends about a restaurant. You have never checked who is reliable, but Ana, Ben and Cho always agree with each other, while Dev's answers look random. You quietly start trusting the first three.

# 6. Who verifies the verifier?
- An LLM judge can **invent** errors in a correct proof, or bless a broken one.
- **DeepSeekMath-V2** adds a ==meta-verifier==: a model that checks whether the problems the verifier reported *really exist* and whether the score follows from them.

```mermaid
graph LR
    G[Generator<br/>writes proof] --> V[Verifier<br/>lists issues, scores 0 / 0.5 / 1]
    V --> M[Meta-verifier<br/>are these issues real?]
    M -->|better judge| V
    V -->|feedback| G
```

- Score rose with each round, to about 42% on the 2024 IMO shortlist when picking the best of 32 proofs. No reference solutions are needed.

> [!question] Interview questions
> 1. **Define the generation-verification gap and how you would shrink it.** pass@k (oracle) minus accuracy after selection. Shrink it with ==executable checks, PRMs, and weighted verifier ensembles==.
> 2. **Why does accuracy drop after 400 samples with an ORM?** You take the max over more and more candidates, so you ==select for the verifier's errors== (an optimizer's curse, a mild form of reward hacking).
> 3. **PRM or ORM for RL?** PRM gives dense signal and better credit assignment but is hackable if it does not demand real reasoning. A common choice is ==outcome reward as the anchor plus process reward as shaping==.
> 4. **How do you get PRM labels cheaply?** Monte Carlo rollouts (Math-Shepherd). Cost: N extra completions per step, and no signal on very hard problems.
> 5. **Your LLM judge agrees with humans 75% of the time. Ship it as an RL reward?** Not alone. Fine for ranking or triage, dangerous as an optimization target. Calibrate it, ensemble it, and ==audit where it disagrees==.
> 6. **Should the judge be the same model as the generator?** Prefer a different one, or at least a fresh context. Models are ==overconfident about their own work==.

# Recap
- Selection, not generation, is the bottleneck on hard problems.
- Climb the ladder: proof, execution, known answer, reward model, judge, vote.
- ORM grades the end, PRM grades the path, Math-Shepherd automates the path labels.
- Ensembles of weak verifiers and a check on the verifier close more of the gap.

**Next:** [Feedback, Tools and Planning](4-feedback-tools-and-planning.md). So far the feedback came after the answer. What if the agent gets feedback *while* it works?

# Resources:
1. CS329A Part 3, Robust Verification: https://www.youtube.com/watch?v=p7TdPUcPoik
2. CS329A Part 9 (meta-verification): https://www.youtube.com/watch?v=AyO6wyu4DEg
3. Training Verifiers to Solve Math Word Problems / GSM8K (Cobbe et al., 2021): https://arxiv.org/abs/2110.14168
4. Let's Verify Step by Step (Lightman et al., 2023): https://arxiv.org/abs/2305.20050
5. Math-Shepherd (Wang et al., 2023): https://arxiv.org/abs/2312.08935
6. Shrinking the Generation-Verification Gap with Weak Verifiers / Weaver (2025): https://arxiv.org/abs/2506.18203
