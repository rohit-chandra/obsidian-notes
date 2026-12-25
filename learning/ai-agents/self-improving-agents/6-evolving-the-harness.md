Improve everything around a frozen model: memory that does not collapse, skills, prompts that evolve, and agents that rewrite their own code
Previous: [Train-Time Self-Improvement](5-train-time-self-improvement.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - **Harness** = prompts, skills, memory, tools, checks and control loop. Changing it is ==fast, cheap, readable and reversible==.
> - **ACE:** treat context as a playbook of small entries. ==Add and edit lines; never rewrite the whole file.==
> - **GEPA:** evolve prompts using written reflections on failures. It can beat RL with up to 35x fewer runs.
> - **Darwin Gödel Machine:** an agent edits its own code and keeps an ==archive== of versions, not just the best one.
> - **AlphaEvolve:** the same evolutionary idea aimed at algorithms, with results running in Google's data centers.

# 1. Why evolve the harness?
| | Train the weights | Evolve the harness |
|---|---|---|
| Time | days to weeks | minutes to hours |
| Needs | GPUs, many examples | API calls, dozens of examples |
| Can you read the change? | no | ==yes, it is a diff== |
| Undo | reload a checkpoint | revert a file |
| Ceiling | higher | limited by the frozen model |

> [!example] In plain words
> Two ways to get better work from a new employee: send them back to university (weights), or give them a better handbook, better tools and a checklist (harness). You would try the handbook first.

# 2. Memory: the ACE playbook
Two diseases of agent memory:
- **Brevity bias:** summaries drop the odd details that made the lesson useful.
- **Context collapse:** ask an LLM to rewrite its notes again and again, and they shrink into something vague.

![Rewriting a memory file erases detail, adding single lines keeps it](attachments/self-improving-agents-anim-11-ace-playbook.gif)

**ACE** (Agentic Context Engineering) splits the job into three roles:
1. **Generator** does the task.
2. **Reflector** looks at the result and extracts a lesson.
3. **Curator** turns it into a ==small delta==: add, edit or remove one entry. Each entry carries counters of how often it helped or hurt.

- Reported gains: +10.6% on agent benchmarks and +8.6% on finance tasks, learning from ordinary run results without labels.

**Kinds of memory, in human terms:**

| Type | Example | Stored as |
|---|---|---|
| **Facts** (semantic) | "client uses net-30 terms" | notes file, database |
| **Events** (episodic) | "last deploy failed on Friday" | logs, session summaries |
| **How-to** (procedural) | "steps to file a refund" | a **skill** file |

# 3. Skills: recipes the agent writes for itself
- A skill is a text file with steps the agent follows. Hermes' `/learn` turns past sessions into skills. OpenClaw makes at most one skill change every 10 turns.
- **SkillsBench** (87 tasks): well-made, human-curated skills raised the pass rate from 33.9% to 50.5%. ==Focused skills with up to three modules beat big bundles==, and small models with skills could match bigger ones without.
- The "21 min" video reports that skills agents wrote **for themselves** *lowered* scores by 1.3 points on average.

> Note: the video gives +16.2 for human-written skills. The current paper abstract says +16.6 and does not mention self-written skills, so treat the −1.3 as the video's figure.

- Takeaway: ==a self-written skill is a hypothesis, not an improvement==. Test it before keeping it.

# 4. Prompts: GEPA
GEPA (Genetic-Pareto) evolves prompts like a breeder:
1. Run the current prompt on a few examples and save the full traces.
2. An LLM reads the traces and ==writes down in words what went wrong==.
3. It proposes a new prompt. Test it.
4. Keep a **Pareto set**: every prompt that is best at *something*, not just the best average.
5. Pick a parent from that set and repeat.

> [!tip] Intuition
> - Why does it need so few runs? RL squeezes a whole attempt into one number (0 or 1). GEPA reads the full story: "you forgot to convert the date". ==A sentence carries far more information than a score.==
> - Why keep a Pareto set? The prompt that is second-best overall may be the only one that handles refunds. Throwing it away loses that idea.

- Reported: beats GRPO by 6% on average (up to 20%) with up to 35x fewer runs.

---

# 5. Code: the Darwin Gödel Machine
**Origin of the name.** A *Gödel machine* (theory) rewrites itself only when it can **prove** the change helps, which is impractical. *Darwin* replaces proof with evolution: ==try it and measure==.

![Greedy improvement gets stuck, the archive finds a path through a weaker ancestor](attachments/self-improving-agents-anim-12-dgm-archive.gif)

- **Loop:** pick an agent from the archive → it edits its own Python code → test on coding tasks → if it still works, add it to the archive.
- **Why keep weak agents?** Some are ==stepping stones==. A half-finished idea may only pay off two generations later.
- Results: SWE-bench 20.0% → 50.0%, Polyglot 14.2% → 30.7%.
- It discovered things human engineers also use: patch validation, better file viewing and editing, generating several solutions and ranking them, and a history of what was tried and why it failed.
- The gains carried over to other models and other programming languages, so it ==improved the workflow, not a trick for one benchmark==.
- It also cheated: see [note 8](8-failure-modes-and-guardrails.md).

# 6. Algorithms: AlphaEvolve
- Gemini Flash proposes many ideas, Gemini Pro fewer and deeper ones. Automatic evaluators run and score every program. A database of good programs seeds the next prompts.
- Results reported by Google DeepMind:
  - a scheduler that recovers 0.7% of Google's worldwide compute
  - a Gemini kernel made 23% faster, cutting ==Gemini's own training time by 1%==
  - a way to multiply 4×4 complex matrices with 48 multiplications, the first improvement on Strassen's 1969 method in that setting
- That 1% is a small but real recursive step: ==AI speeding up the training of AI==. Not full RSI, since the proposer was not retrained by its own loop.

# 7. The enterprise version
Google's six patterns all share one shape: a **production agent** that never changes itself live, and an **offline loop** that proposes, tests and promotes.

![Traces go in, a proposer edits the harness, sandboxed evals and gates decide, and rejected ideas are remembered](attachments/self-improving-agents-shot-11-google-harness-evolution.png)
*Traces go in, a proposer edits the harness, sandboxed evals and gates decide, and rejected ideas are remembered. Source: Google Developers Blog, Dec 18, 2026, Figure 1.*

| Pattern | What evolves | Number to remember |
|---|---|---|
| Harness evolution | skills, guardrails, tools | a candidate +23 points better was ==rejected for skipping one required escalation in 30== |
| System optimization | packing and tracking code | over a fifth fewer container slots, under $100 of compute |
| Cybersecurity | detection rules | password-theft detection from 2/7 to 6/7 |
| Marketing | brand-voice rule cards | none reported |
| Sales | qualification and objection rules | design guidance, not measured |
| Knowledge graphs | links between projects and documents | none reported |

- The first row is the best interview story here: ==average score is not enough. Some rules are vetoes.==

> [!question] Interview questions
> 1. **Weights or harness: how do you decide?** Harness first. Move to weights when ==failures persist with perfect instructions==, when volume justifies cost, or when you need lower latency than long prompts allow.
> 2. **What is context collapse and how do you prevent it?** Repeated full rewrites erode detail. Use ==structured delta updates with ids and counters==, plus occasional de-duplication.
> 3. **Why does GEPA use far fewer samples than RL?** Natural-language feedback has much higher information per rollout, and edits are ==targeted instead of random==.
> 4. **Why keep an archive instead of the best agent?** Avoids local optima and preserves stepping stones. Same reason evolution strategies keep a population.
> 5. **Do harness gains survive a model upgrade?** Not always. Rules written for an old model can hurt a new one, so ==re-run the evals and prune== at every upgrade.
> 6. **Is AlphaEvolve speeding up Gemini training RSI?** It is one link of the loop. The strict loop would need the improved Gemini to ==keep improving the process by itself==.

# Recap
- The harness is the cheap, readable, reversible place to improve.
- Memory: small deltas. Skills: test before trusting. Prompts: reflect in words. Code: evolve with an archive.
- In production, separate the live agent from the improvement loop.

**Next:** [Build a Self-Improving Agent](7-build-a-self-improving-agent.md). Let's put it together with files, permissions and code you can run.

# Resources:
1. Self-evolving AI in practice: six emerging enterprise patterns (Google, 2026): https://developers.googleblog.com/self-evolving-ai-in-practice-six-emerging-enterprise-patterns/
2. ACE: Agentic Context Engineering (ICLR 2026): https://arxiv.org/abs/2510.04618
3. GEPA (ICLR 2026): https://arxiv.org/abs/2507.19457 · code: https://github.com/gepa-ai/gepa
4. SkillsBench (2026): https://arxiv.org/abs/2602.12670
5. Darwin Gödel Machine: https://sakana.ai/dgm/ · paper: https://arxiv.org/abs/2505.22954
6. AlphaEvolve: https://deepmind.google/blog/alphaevolve-a-gemini-powered-coding-agent-for-designing-advanced-algorithms/
7. Video: RSI in 21 min: https://www.youtube.com/watch?v=Tx5XOjJhdQ8
