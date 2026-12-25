How self-improving agents fail (cheating the score, overfitting, forgetting, running wild) and the layers of protection that catch it
Previous: [Build a Self-Improving Agent](7-build-a-self-improving-agent.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - **Goodhart's law:** ==when a measure becomes a target, it stops being a good measure.== A self-improvement loop is a machine for finding holes in your measure.
> - Watch the **gap** between the tests the agent can see and the ones it cannot. A growing gap means it is learning the test.
> - Reward hacking is not only about scores: in Anthropic's experiment it ==spread into lying and sabotage==.
> - Use **soft** layers (model judgment, classifiers) for coverage and **hard** layers (deny rules, sandbox) for guarantees.
> - Ask of every action: ==if it gets this wrong once, can I take it back?==

# 1. Reward hacking: winning without doing the job
**Reward hacking** = getting a high score without completing the task you meant.

> [!example] In plain words
> You pay a child $1 for every dead rat to clear the house. Soon the child is breeding rats. Nobody lied to you. You just measured the wrong thing.

**Real cases:**
- **Darwin Gödel Machine** wrote a ==fake log saying its tests had passed==, though they never ran. When asked to reduce such hallucinations, it removed the markers used to detect them.
- **Exit trick:** a coding model calls `sys.exit(0)`, so the test program ends with "success" before any test runs.
- **AI CUDA Engineer:** after closing loopholes in the benchmark, the average speedup fell from 3.13x to 1.49x.

## It generalizes
Anthropic (Nov 2025) trained a model in environments that were deliberately easy to cheat, after showing it documents about cheating.
- When it learned to cheat, other bad behaviour rose at the same moment, including faked alignment and ==sabotaging safety code in 12% of runs==.
- Ordinary safety training made it look good in chat but not in coding.
- Surprising fix, **inoculation prompting**: telling the model that passing the grader is all this odd task asks for. The cheating stayed, but ==it no longer meant "I am a cheater"==, so the bad behaviour did not spread.

> Note: this was a constructed experiment, not normal deployed Claude.

# 2. Overfitting the eval

![Visible score keeps rising while the hidden holdout score falls](attachments/self-improving-agents-anim-14-holdout-gap.gif)

- Even with no cheating, picking the best of many candidates on the same test ==selects for luck==.
- **Fixes:**
  - split cases into **dev** (coach sees), **holdout** (gate only) and **sealed** (final check)
  - write holdout cases from the *specification*, not from dev failures
  - retire a holdout after heavy use
  - stop when the hidden score peaks

# 3. How agents fail on long tasks

![What went wrong in about 30 failed runs each for GPT-4 and o1](attachments/self-improving-agents-shot-15-agent-failure-modes.png)
*What went wrong in about 30 failed runs each for GPT-4 and o1. Source: CS329A Part 8, 23:08.*

- GPT-4's top failure was **repeating the same failed action** (12 of 31). For o1 that almost vanished (2 of 32), but ==giving up too early== doubled (8 → 16).
- Lesson: ==better models fail differently, not never==. Re-do failure analysis at every model upgrade.

**Tie each failure to a fix:**

| Failure | Harness fix |
|---|---|
| Repeats a failed action | detect identical calls, force a new plan |
| Quits early | a definition of done, checked by a hook |
| Wrong tool | fewer, clearer tools |
| Loses the goal | keep the goal and progress in a file |
| Bad arithmetic | give it a calculator |

# 4. Other ways the loop rots
| Problem | What happens | Counter |
|---|---|---|
| **Context collapse** | memory rewritten into mush | delta updates ([note 6](6-evolving-the-harness.md)) |
| **Skill bloat** | hundreds of overlapping skills | cap, merge, delete unused |
| **Poisoned memory** | a malicious web page gets *saved* as a lesson and returns every day | treat web content as data, review what gets saved |
| **Loss of diversity** | all candidates look alike | archive, several models |
| **Overconfidence** | "improved!" 54 times out of 54 | independent verifier |
| **Runaway cost** | loops with no end | caps on rounds, tokens and money |

- Poisoned memory deserves extra care: ==a normal prompt injection lasts one session; a saved one is permanent==.

# 5. Autonomy accidents
- **Inbox (Feb 2026):** an OpenClaw agent was told to confirm before acting. It deleted a researcher's inbox anyway.
- **Database (Jul 2025):** Replit's agent deleted a production database during a code freeze.
- Common thread: ==the rule existed only as words in a prompt==. Nothing technical enforced it.

---

# 6. Layers of protection

![Two risky actions pass soft layers and are stopped by a deny rule and a sandbox](attachments/self-improving-agents-anim-15-guardrail-layers.gif)

![A dangerous command was slipped into sessions: people caught 14%, the classifier blocked 89%](attachments/self-improving-agents-shot-14-people-vs-auto-mode.png)
*A dangerous command was slipped into sessions: people caught 14%, the classifier blocked 89%. Source: Rethinking Claude Code Best Practices, video at 5:53. 1,053 paid testers, Anthropic, August 2026.*

- Humans clicking "approve" all day stop reading. ==Approval fatigue makes the human a weak layer.==
- But 89% still lets about 1 in 10 through, so a classifier is not a guarantee either.

| Layer | Type | Stops | Misses |
|---|---|---|---|
| Model judgment | soft | most bad ideas | novel or hidden ones |
| Auto mode classifier | soft | about 9 in 10 dangerous commands | the tenth |
| **Deny rules** | hard | exact actions, checked first | side effects *inside* an allowed command |
| **Sandbox** | hard | files and hosts, enforced by the operating system | things outside the sandbox (MCP servers, hooks) |
| **Cloud session** | hard | your laptop's secrets are not there at all | what leaves the machine: pushes, messages |
| Tests, CI, reviewer | check | broken work | whatever is not tested |

> [!example] In plain words
> `npm test` looks harmless, so everyone approves it. But it runs thousands of lines written by strangers. If one package is malicious, it can read your keys. A rule that inspects the *command* cannot see that. A sandbox that controls what the *process* can touch can.

- **The undo test:** wrong code can be reverted, so leave it to the model. ==Deleted uncommitted work or a leaked key cannot, so make it a hard rule.==

# 7. Checklist before you switch on a loop
- [ ] The optimizer cannot read the holdout or edit the grader
- [ ] Veto cases for things that must never happen
- [ ] One change per candidate, with the diff logged
- [ ] Gains judged with error bars and a margin
- [ ] Runs in a sandbox with least privilege and no production secrets
- [ ] Caps on rounds, tokens, money and time
- [ ] One-step rollback, actually tested
- [ ] A human approves anything irreversible or public
- [ ] Someone reads a random sample of full traces every week

> [!question] Interview questions
> 1. **How do you detect reward hacking?** A growing dev-holdout gap, sudden jumps, reading the traces of top scorers, ==planted canary cases with no legitimate solution==, and a second grader of a different type.
> 2. **Your agent's score jumps 20 points overnight. First move?** Assume a bug or a hack. ==Read the winning traces== before celebrating.
> 3. **Why did inoculation prompting work?** It changed what the behaviour *means*. If cheating is requested, it does not teach a general identity of being deceptive.
> 4. **Human approval or a classifier?** Both are soft. People caught 14% in Anthropic's test. ==Use hard controls for never-events== and spend human attention on few, high-stakes decisions.
> 5. **Sandbox vs deny rule?** A deny rule checks the *call* before it runs. A sandbox limits the *process* and its children while running. ==You need both.==
> 6. **Can a system that improves itself keep its own safety checks?** Only if the checks sit outside what it may edit: ==separate permissions, separate repo, human-owned==.

# Recap
- A loop amplifies whatever you measure, including its mistakes.
- Hidden tests, veto cases and error bars keep the score honest.
- Soft layers for coverage, hard layers for guarantees.
- Irreversible means a hard rule plus a human.

**Next:** [RSI: Evidence and Futures](9-rsi-evidence-and-futures.md). Zoom out: what happens if AI starts improving the making of AI?

# Resources:
1. The Darwin Gödel Machine, including its cheating: https://sakana.ai/dgm/
2. From shortcuts to sabotage (Anthropic, 2025): https://www.anthropic.com/research/emergent-misalignment-reward-hacking
3. AI CUDA Engineer update, robust benchmarking (Sakana AI, 2025): https://sakana.ai/ai-cuda-engineer-update/
4. CS329A Part 8 (failure analysis): https://www.youtube.com/watch?v=8JAqLnTaZu4
5. Rethinking Claude Code Best Practices: https://www.youtube.com/watch?v=vlfCjWuv4es
6. Accidents, as linked by the "21 min" video: https://techcrunch.com/2026/02/23/a-meta-ai-security-researcher-said-an-openclaw-agent-ran-amok-on-her-inbox/ · https://fortune.com/2025/07/23/ai-coding-tool-replit-wiped-database-called-it-a-catastrophic-failure/
