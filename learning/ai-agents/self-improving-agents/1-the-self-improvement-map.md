What a self-improving agent is, the four things it can change about itself, and a map of this whole series. Start here: no background needed
Map: this note · Next: [Test-Time Scaling](2-test-time-scaling.md)

> [!important] Remember
> - A self-improving agent runs one loop: ==do the task → check it → propose a change → keep it only if it is better==.
> - Only **four things** can change: **memory, skills/prompts, code/tools, model weights**. The **eval** is not a fifth thing; it is the brake on the other four.
> - ==The ceiling is the eval.== If you cannot tell better from worse, you cannot improve, only change.
> - **RSI (recursive self-improvement)** in the strict sense means an AI that fully designs and builds its own successor. Anthropic says this ==has not happened yet and is not inevitable==.
> - Most real systems today are "bounded" loops: humans set the goal, the test and the limits, and the AI searches inside them.

# 1. The idea in one minute
- A normal agent makes the same mistake every Monday. A ==self-improving agent== makes it once, works out why, changes something about itself, and checks that the change helped.
- An **agent** = a model with a goal, tools and a feedback loop. It acts, looks at the result, and corrects its next step. A chatbot only answers.

![The self-improvement loop with a gate that keeps or reverts each change](attachments/self-improving-agents-anim-01-loop.gif)

> [!example] In plain words
> A cook makes soup (do), tastes it (check), decides to add salt (propose one change), and tastes again (gate). If it is worse, the cook goes back to the old recipe. The tasting is what makes this *improvement*. A cook with no sense of taste can change the recipe forever and never get better.

- Why "one change at a time"? If you change eight things and the score moves, ==you cannot tell which one did it==.

---

# 2. The four things an agent can change

![Four things an agent can change, with the eval as the brake](attachments/self-improving-agents-anim-02-knobs.gif)

| What changes | Plain meaning | Real examples | Read more |
|---|---|---|---|
| **1. Memory** | what it knows | ChatGPT memory, Claude Code's MEMORY.md | [Note 6](6-evolving-the-harness.md) |
| **2. Skills / prompt** | how it works | SKILL.md files, Hermes `/learn`, GEPA | [Note 6](6-evolving-the-harness.md) |
| **3. Code / tools** | what it can do | Pi writing its own extensions, Darwin Gödel Machine | [Note 6](6-evolving-the-harness.md) |
| **4. Model weights** | how it thinks | STaR, GRPO, self-play | [Note 5](5-train-time-self-improvement.md) |

- Memory, skills and code together are called the ==harness==: everything wrapped around the model.
- **Rule of thumb:** start at 1 and move right only when the cheaper fix stops working. A memory note takes seconds and one keystroke to undo. New weights take days and need a checkpoint to undo.

![The four-part whiteboard from the "RSI in 21 min" video, with a real failure in red under each part](attachments/self-improving-agents-shot-01-four-things-that-change.png)
*The four-part whiteboard from the "RSI in 21 min" video, with a real failure in red under each part. Source: Sean's AI Stories, video at 9:08.*

- The red text on that whiteboard matters: ==each of the four has already failed in public== (a deleted inbox, a deleted production database, hacked graders). Details in [note 8](8-failure-modes-and-guardrails.md).

---

# 3. Two different meanings of "self-improving"
People mix these up in interviews. Keep them apart.

| | Bounded self-improvement | Recursive self-improvement (strict) |
|---|---|---|
| What improves | an agent on a chosen task | the AI's ability to build better AI |
| Who picks the goal and test | humans | the AI itself |
| Example | an agent that evolves its own prompt | a model that designs and trains its successor |
| Status (Dec 2026) | in production | not achieved |

- The word **recursive** means ==the improved thing does the next round of improving==. Improving a recipe is normal. Improving the cook who writes the recipes is recursive.
- A handy test from the *awesome-rsi* research list: *does the revised agent take part in its own next improvement?* If a fixed outer program does all the improving, it is optimization, not recursion.

> [!example] In plain words
> Sharpening an axe is improvement. Using the sharp axe to build a better sharpening machine, which makes an even sharper axe, is recursive improvement.

---

# 4. When does it work? Three tests
From the "21 min" video. A task is a good fit when all three are true:
1. **Cheap score.** Can you tell good from bad quickly? (Code: do the tests pass?)
2. **Mistakes get caught.** Is a wrong answer visible? (Support: did the customer ask for a human?)
3. **It repeats daily.** Is there enough traffic to learn from?

| Field | Cheap score | Mistakes caught | Repeats |
|---|---|---|---|
| Coding | tests pass or fail | code review | commits all day |
| Legal | citations check out | past case outcomes | high case volume |
| Customer service | ticket resolved? | handed to a human? | same questions |
| Meeting / medical notes | did the user edit the note? | the corrections | every meeting |

- This is why math and code improved first: ==they are verifiable==. Creative writing, slow science experiments and chip design are hard because the score is subjective or takes days.

---

# 5. The map of this series

```mermaid
graph TD
    A["1 · Map (you are here)"] --> B["2 · Test-time scaling<br/>try many times"]
    B --> C["3 · Verifiers<br/>pick the right try"]
    C --> D["4 · Feedback, tools, planning<br/>learn inside one task"]
    D --> E["5 · Train-time<br/>put lessons in the weights"]
    D --> F["6 · Harness evolution<br/>put lessons in files and code"]
    E --> G["7 · Build one yourself"]
    F --> G
    G --> H["8 · Failure modes and guardrails"]
    H --> I["9 · RSI: evidence and futures"]
```

2. **[Test-time scaling](2-test-time-scaling.md):** ask 100 times instead of once.
3. **[Verifiers](3-verifiers-and-reward-models.md):** find the one good answer in the pile.
4. **[Feedback, tools and planning](4-feedback-tools-and-planning.md):** ReAct, execution feedback, tree search.
5. **[Train-time self-improvement](5-train-time-self-improvement.md):** STaR, GRPO, DAPO, self-play.
6. **[Evolving the harness](6-evolving-the-harness.md):** memory, skills, prompts, agent code.
7. **[Build one](7-build-a-self-improving-agent.md):** generator, verifier, coach, with code that runs.
8. **[Failure modes and guardrails](8-failure-modes-and-guardrails.md):** reward hacking, holdouts, sandboxes.
9. **[RSI evidence and futures](9-rsi-evidence-and-futures.md):** METR, Anthropic's data, the skeptics.

# 6. Mini glossary
| Word | Plain meaning |
|---|---|
| **Weights** | the numbers inside a model; its "brain" |
| **Harness** | everything around the model: prompts, tools, memory, checks |
| **Inference / test time** | when the model is being used, not trained |
| **Rollout / trajectory** | one full attempt at a task, with all its steps |
| **Verifier** | anything that says whether an answer is right |
| **Reward** | the score used for learning |
| **RL (reinforcement learning)** | learning by trial, error and reward |
| **Fine-tuning** | extra training on a small, focused dataset |
| **Eval** | a fixed exam for the agent |
| **Holdout** | exam questions the optimizer never sees |
| **pass@k** | chance that at least one of k tries is right |

> [!question] Interview questions
> 1. **What makes an agent "self-improving" rather than just "adaptive"?** A closed loop with a gate: it changes a persistent part of itself and ==keeps the change only if a trusted eval says it is better==.
> 2. **What can change, and in what order would you try them?** Memory → skills/prompt → code/tools → weights. ==Cheapest and most reversible first.==
> 3. **Why is the eval called the ceiling?** Selection can only be as good as the signal. A noisy or gameable eval ==selects noise or cheating==, and more iterations make it worse.
> 4. **Is an agent that evolves its own prompt doing RSI?** In the loose sense, yes. In the strict sense, no: ==the model, the goal and the improvement procedure are fixed==, so it is bounded optimization.
> 5. **Why did coding get there first?** Fast, cheap, automatic verification plus huge repeat volume.
> 6. **You are asked to make a creative-writing agent self-improve. What do you say?** There is no cheap objective score, so start with ==human approval as the gate==, collect edits as labels, and only automate the parts that can be checked (length, facts, banned phrases).

# Recap
- One loop: do, check, propose, gate.
- Four things to change: memory, skills, code, weights. The eval is the brake.
- Bounded self-improvement is here. Strict RSI is not.
- Good fits have a cheap score, visible mistakes and daily repetition.

**Next:** [Test-Time Scaling](2-test-time-scaling.md). Before changing anything, how much better can a model get if you simply let it try more than once?

> Note on images: animations are drawn for these notes (toy numbers are labelled). Slides are 1080p video frames, because the CS329A decks are not public.

# Resources:
1. Video: You Can Learn Recursive Self-Improvement In 21 Min (Sean's AI Stories): https://www.youtube.com/watch?v=Tx5XOjJhdQ8
2. Stanford CS329A, Part 1, Course Overview: https://www.youtube.com/watch?v=6YnLB0XbTnI
3. CS329A full playlist: https://www.youtube.com/playlist?list=PLangBM27OtEA and syllabus: https://cs329a.stanford.edu/
4. When AI builds itself (Anthropic Institute): https://www.anthropic.com/institute/recursive-self-improvement
5. awesome-rsi, a curated research map: https://github.com/Picrew/awesome-rsi
