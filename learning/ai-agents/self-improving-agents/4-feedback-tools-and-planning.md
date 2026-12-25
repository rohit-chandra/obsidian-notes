How an agent improves inside a single task: act and look, learn from failing tests, follow a written constitution, search a tree of plans, and look things up when unsure
Previous: [Verifiers and Reward Models](3-verifiers-and-reward-models.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - ==The question to ask of any method: where does the feedback come from?== A tool, a test run, a rulebook, or a judge.
> - **ReAct** = think → act → observe, repeated. Real observations cut made-up facts.
> - **RLEF** = feed test errors back to the coder, and train on whether the *hidden* tests pass.
> - **Constitutional AI** = the model critiques and rewrites its own answers against written principles.
> - **Planning** = search over sequences of actions. Balance ==exploiting what works with exploring what you have not tried==.

# 1. Where feedback comes from
| Method | Feedback source | What it improves |
|---|---|---|
| ReAct | the outside world (search, tools) | this answer |
| RLEF | running the code | the coding model |
| Constitutional AI | a written set of principles + the model itself | behaviour (harmless, still helpful) |
| LATS | environment result + LLM judge | the plan |
| Search-o1 | retrieved documents | missing knowledge |

# 2. ReAct: think, act, look
- **Reasoning only** (chain of thought) sounds good but can invent facts. **Acting only** collects facts but loses the plot. ReAct ==alternates==.

![The ReAct loop answering whether a bakery is open](attachments/self-improving-agents-anim-06-react.gif)

![The same question answered four ways. Only ReAct gets it right](attachments/self-improving-agents-shot-07-react-worked-example.png)
*The same question answered four ways. Only ReAct gets it right. Source: CS329A Part 4, 10:53. HotpotQA example from the ReAct paper.*

- No training needed: it is a prompting pattern. Today's reasoning models have it built in.
- On WebShop (buy the right product online) it beat agents trained by imitation, but scored 66.6 against 82.1 for human experts.
- **Costs:** more steps, more tokens, and ==early errors cascade==.
- **Gives you for free:** a readable trace of why it did what it did.

# 3. RLEF: let the failing tests teach
RLEF = reinforcement learning from execution feedback.

![Two loops: public tests give feedback while solving, private tests give the reward for training](attachments/self-improving-agents-shot-08-rlef-framework.png)
*Two loops: public tests give feedback while solving, private tests give the reward for training. Source: CS329A Part 4, 29:23.*

- **Inner loop (while solving):** write code → run the **public** tests → paste the error back → try again, up to a turn limit.
- **Outer loop (training):** run the **private** tests → reward 1 or 0 → update the model with PPO (a standard RL algorithm).
- ==Why two sets of tests?== If the model trained on tests it can see, it could memorize the expected outputs. This is the holdout idea again; it returns in [note 8](8-failure-modes-and-guardrails.md).
- After RLEF, later attempts make ==targeted fixes== instead of random rewrites. Before training, showing the error barely helped.

> [!example] In plain words
> Practice questions come with a marking scheme, so you can correct yourself. Your grade comes from the final exam, which you have never seen. If the grade came from the practice sheet, you would just memorize it.

# 4. Constitutional AI: a rulebook as teacher
- Collecting tens of thousands of human ratings is slow. Instead, humans write a short list of principles (the lecture cites 16).
- **Stage 1, supervised:** answer → "critique this answer using principle X" → "rewrite it" → fine-tune on the rewrites.
- **Stage 2, RL:** the model compares pairs of answers using the principles, which trains a preference model, which gives the reward. This is ==RLAIF: RL from AI feedback==.
- Result: a better trade-off between harmless and helpful than human feedback alone. Pushing only one of them hurts the other.
- Generalize it: ==any behaviour you can write as a checkable rule can become a training signal==.

---

# 5. Planning: search a tree of actions
**LATS** (Language Agent Tree Search) brings the game-playing idea of Monte Carlo Tree Search to agents.

![Tree search picks the neglected path B, it pays off, and its value is updated](attachments/self-improving-agents-anim-07-lats.gif)

**The six steps:** select a node → expand (sample a few actions) → evaluate → simulate to the end → back up the result → ==reflect in words== on why it worked or failed.

Which node next? The one with the highest **UCT** score:

$$\text{UCT}(s)=V(s)+w\sqrt{\frac{\ln N(\text{parent})}{N(s)}}$$

> [!tip] Intuition
> - $V(s)$: how good this path has looked so far (**exploit**).
> - The square root: a bonus for paths visited rarely compared with their parent (**explore**). It shrinks as $N(s)$ grows.
> - $w$: how adventurous you are.
> - Worked example (w = 1, parent visited 5 times): A = 0.70 + √(ln 5 / 3) = 1.43. B = 0.50 + √(ln 5 / 1) = **1.77**. B goes first although its value is lower.
> - Memory hook: your favourite restaurant vs the new place you tried only once.

Backing up a result $r$ after the $N$-th visit:

$$V_{\text{new}}=\frac{V_{\text{old}}\,(N-1)+r}{N}$$

> [!tip] Intuition
> - It is only a running average. B had value 0.50 from 1 visit, then succeeded (r = 1): (0.50 × 1 + 1) / 2 = 0.75.

- **Limits:** expensive (many model calls), and it assumes you can ==undo actions==. You cannot tree-search over "send the payment".

# 6. Think in parallel, train on steps
- **SPRINT:** long chains of thought contain steps that do not depend on each other. Fine-tune the model to write several plans at once and run them in parallel. Roughly 40% fewer tokens in sequence on MATH, and accuracy went *up*. Gains are largest on hard problems with long reasoning.
- **SWiRL:** multi-step RL without running tools during training.
  1. Generate tool-using trajectories offline.
  2. Let an LLM judge score each step.
  3. Train on single next steps, given everything before them.
- Two findings worth quoting:
  - Trained only on math with a calculator, it improved question answering **with search** from 65% to 71% (training on that task directly gave 73%). ==It learned how to use tools in steps, not one tool.==
  - Filtering by **good steps** beat filtering by **right final answers**, because right-only data contains just what the model can already do.

# 7. Search-o1: notice what you do not know
- Reasoning models leave clues when unsure: "perhaps", "wait", "alternatively". One bad guess early on spoils everything after it.
- **Classic RAG** searches once at the start. **Agentic RAG** searches whenever needed but dumps whole documents into the prompt. **Search-o1** adds a step: ==read the documents separately and pass on only the useful lines==.
- With more documents, plain RAG stops improving, while Search-o1 keeps getting better.
- **Search-R1** teaches the same behaviour with RL instead of prompting.

> [!question] Interview questions
> 1. **ReAct vs chain of thought: when does ReAct lose?** When no external facts are needed: tool noise and extra steps only add errors. The paper found the best results by ==falling back between the two==.
> 2. **Why hide the private tests in RLEF?** To stop the policy from ==overfitting to visible outputs==. Reward must come from data the inner loop cannot read.
> 3. **Derive why UCT explores.** For fixed parent count, the bonus grows as $1/\sqrt{N(s)}$; an ignored child's bonus also rises slowly with $\ln N(\text{parent})$, so ==every child is eventually revisited==.
> 4. **When is tree search a bad idea for agents?** Irreversible actions, slow or costly environments, or no reliable value signal.
> 5. **SWiRL never runs tools in RL training. Why is that fine?** The judge scores the ==quality of the query==, not its result, and earlier tool outputs are replayed from the offline data.
> 6. **How would you stop a deep-research agent from drowning in documents?** Extract per document in a separate context, keep citations, and re-search on uncertainty.

# Recap
- Every method here is a different answer to "who tells the agent it is wrong?"
- ReAct: the world. RLEF: the tests. Constitutional AI: the rulebook. LATS: the outcome of the plan.
- Keep the training signal separate from what the agent can see.
- Train on good steps, not only on good endings.

**Next:** [Train-Time Self-Improvement](5-train-time-self-improvement.md). These lessons vanish when the task ends. How do we write them into the model itself?

# Resources:
1. CS329A Part 4, Learning from Feedback with Tools/Code: https://www.youtube.com/watch?v=Lxh9RF5S-K0
2. CS329A Part 5, Planning and Multi-Step Reasoning: https://www.youtube.com/watch?v=Ml_fp9XkB8Y
3. CS329A Part 7, Self-Improvement and Deep Research Agents: https://www.youtube.com/watch?v=Uni9dqyuuDM
4. ReAct (2022): https://arxiv.org/abs/2210.03629 · RLEF (2024): https://arxiv.org/abs/2410.02089 · Constitutional AI (2022): https://arxiv.org/abs/2212.08073
5. LATS (2023): https://arxiv.org/abs/2310.04406 · SPRINT (2025): https://arxiv.org/abs/2506.05745 · SWiRL (2025): https://arxiv.org/abs/2504.04736
6. Search-o1 (2025): https://arxiv.org/abs/2501.05366
