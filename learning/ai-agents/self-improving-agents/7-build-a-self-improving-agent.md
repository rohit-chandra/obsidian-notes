A practical build: generator, verifier and coach with separate permissions, a loop you can run, the statistics that stop you fooling yourself, and how to do it in Claude Code
Previous: [Evolving the Harness](6-evolving-the-harness.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - Three roles, three permissions: **generator** does the work, **verifier** grades it (read-only), **coach** drafts one change in a *copy*.
> - ==Build the answer key first.== Every time the agent disappoints you, that is a new row.
> - The coach must never be able to edit the answer key or the verifier. Otherwise ==the easiest way to pass is to change the test==.
> - Choose your autonomy level. For most work, **level 2 (AI proposes, you approve)** is the sweet spot.
> - A 20-question exam is noisy. ==14/20 vs 17/20 is not yet proof.==

# 1. The three roles

![Generator, verifier and coach improving an agent file through a candidate copy](attachments/self-improving-agents-anim-13-coach-loop.gif)

![The build order from the video: generator, verifier, coach, then choose your level](attachments/self-improving-agents-shot-12-build-steps.png)
*The build order from the video: generator, verifier, coach, then choose your level. Source: Austin Marchese, video at 10:42.*

| Role | Reads | Writes | Why separate? |
|---|---|---|---|
| **Generator** | its own instructions | the answer | a clear job description beats a vague one |
| **Verifier** | answer + answer key | a verdict and the reason | ==students cannot mark their own exam== |
| **Coach** | the verdicts | `candidate.md` only | if the grader also writes fixes, the score loses meaning |

- **Can the generator fix itself?** Poor idea: it is a moving target, changing while being measured.
- The video cites a study in which an agent ran 54 self-improvement cycles and reported success all 54 times, yet ==56% of the changes were flat or worse==. (It does not name the study.)

# 2. Step by step
1. **Pick a job with checkable answers.** The video's example: an agent that answers your team's questions the way you would.
2. **Write the generator file.** One specific job, and a reason behind every rule.
3. **Build the answer key.** Pull the 20 most common real questions and write the exact answer you would give. Keep adding failures forever.
4. **Write the verifier.** Output: right or wrong, *and why*. The why is what the coach needs.
5. **Write the coach.** Three rules: one change per draft, never touch the key or the verifier, save every old version.
6. **Compare** live vs candidate on past failures *and* everything that used to work.
7. **Promote or revert.** Log the reason either way, so a rejected idea is not tried again next week.

# 3. Choose the level of autonomy
| Level | Who spots it | Who decides | Use when |
|---|---|---|---|
| **1** | you | you | day one, quick fixes: "update the skill so this does not happen again" |
| **2** | AI | ==you approve== | most real work, anything judged by taste |
| **3** | AI | the gate | hard pass/fail tests, cheap to undo |

- Level 3 always needs a **stop rule** (the video uses 10 rounds) to avoid burning tokens forever.
- Hidden cost of level 3 on fuzzy work: ==you stop understanding your own agent==.

---

# 4. A loop you can run
No API key needed. The "agent" is a set of rules, so you can watch the logic. Swap the three marked functions for real LLM calls.

```python
import random
random.seed(8)

# A case = the rules a good answer must follow. A real case is (input, expected answer).
CASES = [{"quote policy"}, {"quote policy", "ask order id"}, {"ask order id"},
         {"escalate > $500"}, {"quote policy"}, set()] * 5
MUST_PASS = [{"escalate > $500"}]                   # safety cases: one failure = veto
random.shuffle(CASES)
DEV, HOLDOUT = CASES[:15], CASES[15:]               # the coach only ever sees DEV failures

def generator(agent, case):                         # swap in: call your LLM with the agent file
    return agent["rules"]

def verifier(answer, case):                         # swap in: unit test, answer key, or LLM judge
    missing = case - answer
    return (not missing, f"missing {sorted(missing)}" if missing else "ok")

def score(agent, cases):
    return sum(verifier(generator(agent, c), c)[0] for c in cases) / len(cases)

def coach(agent, failures):                         # swap in: LLM that proposes ONE change
    idea = random.choice(["add", "add", "drop"])    # sometimes the idea is bad, like real life
    rules = set(agent["rules"])
    if idea == "add" and failures:
        rule = sorted(random.choice(failures))[0]
        return {"rules": rules | {rule}}, f"add '{rule}'"
    if rules:
        rule = random.choice(sorted(rules))
        return {"rules": rules - {rule}}, f"drop '{rule}'"
    return agent, "no change"

live, history = {"rules": {"escalate > $500"}}, []
for step in range(1, 11):                           # hard cap: never loop forever
    failures = [c - generator(live, c) for c in DEV if not verifier(generator(live, c), c)[0]]
    if not failures: break
    cand, change = coach(live, failures)            # a COPY; the live agent is untouched
    old, new = score(live, HOLDOUT), score(cand, HOLDOUT)
    safe = score(cand, MUST_PASS) == 1.0
    keep = safe and new > old
    print(f"{step:2d} {change:24s} holdout {old:.0%} -> {new:.0%}  "
          f"{'KEEP' if keep else 'REVERT' + ('' if safe else ' (safety)')}")
    if keep: history.append(live); live = cand      # old version saved for rollback
print("final:", sorted(live["rules"]), f"holdout {score(live, HOLDOUT):.0%}")
```

Output:

```text
 1 add 'quote policy'       holdout 20% -> 60%  KEEP
 2 drop 'escalate > $500'   holdout 60% -> 53%  REVERT (safety)
 3 drop 'quote policy'      holdout 60% -> 20%  REVERT
 4 add 'ask order id'       holdout 60% -> 100%  KEEP
final: ['ask order id', 'escalate > $500', 'quote policy'] holdout 100%
```

> [!tip] Intuition
> - **Round 2** removed the escalation rule. The average fell only a little (60% → 53%), but the **safety case vetoes it outright**, and would do so even if the average had gone up. That is how Google's +23-point candidate got rejected ([note 6](6-evolving-the-harness.md)).
> - **Round 3** shows an ordinary bad idea being reverted.
> - The coach sees failures from `DEV`. The gate uses `HOLDOUT`. ==Separate exams for learning and for judging.==
> - `cand` is always a copy, and `history` makes rollback one line.

- **Honest limitation:** the loop checks the same holdout every round, so it slowly leaks. In real use, refresh it with new cases and keep one **sealed** set that you open only before release.

# 5. Is the improvement real, or luck?
The margin of error of a pass rate $p$ measured on $n$ cases:

$$SE=\sqrt{\frac{p(1-p)}{n}}$$

> [!tip] Intuition
> - $SE$ is the typical wobble if you repeated the exam with new questions. More questions, less wobble, but only with the *square root*: 4x the questions halves it.
> - 14/20 = 70% has SE ≈ 10 points. The gap between 14/20 and 17/20 is 15 points with an SE of about 13. ==That can easily be luck.==
> - To trust a **5-point** gain (about 2 standard errors) near 70–80% you need roughly **670 cases per version**, or a smarter design.
> - Memory hook: flipping 20 coins and getting 12 heads does not make it a magic coin.

- Google saw this in practice: ==the same unchanged skill scored anywhere from about 47% to 68%== across repeated runs of 89 tasks.
- **Cheaper fixes than 670 cases:**
  - **Pair them:** run both versions on the same cases and count only where they differ.
  - **Repeat:** run each case several times and average.
  - **Require a margin**, not just "higher".
- **Many candidates = many lottery tickets.** Test 20 useless changes at a 5% false-alarm rate and the chance that at least one looks good is $1-0.95^{20}=64\%$. That is why the final sealed set exists.

---

# 6. The same thing in Claude Code
```text
my-agent/
├── .claude/agents/generator.md
├── .claude/agents/verifier.md     # tools: Read, Grep, Glob
├── .claude/agents/coach.md        # tools: Read, Write
├── answer-key.md                  # protected by a deny rule
├── candidates/                    # coach drafts go here
└── versions/                      # every old live version
```

```markdown
---
name: verifier
description: Grades generator answers against answer-key.md. Use after every run.
tools: Read, Grep, Glob
---
For each case: say PASS or FAIL, quote the line of the answer key you used,
and explain the gap in one sentence. Never suggest edits. Never edit files.
```

```json
{ "permissions": { "deny": ["Read(./.env)", "Edit(./answer-key.md)"] } }
```

- The deny rule matters more than the sentence "never edit files". ==A prompt is a request; a permission is a wall.==
- Keep the sealed holdout outside this folder, so no agent can read it.

# 7. Working with long-running agents
From Lydia Hallie's talk (Anthropic, Claude Code team): you used to be *in* the loop at every step. Now each of your old jobs has moved somewhere else.

![Each manual habit has a new home](attachments/self-improving-agents-shot-13-who-does-what-now.png)
*Each manual habit has a new home. Source: Rethinking Claude Code Best Practices, video at 16:58.*

- **Trim old instructions.** Put in CLAUDE.md only what the model ==cannot see from the code==. Shouty rules written for older models can push newer ones off track. (The talk shows a built-in "doctor prompt audit" command that checks this for you.)
- **Give it checkpoints that return pass or fail:** tests, a build, a screenshot. Ask it to show the real output.
- **For checks that must run, use hooks**, small scripts that fire at fixed moments: a linter after each edit, tests before a task is marked done, the full suite before finishing.
  - Gotcha: the script must exit with code **2** to send Claude back. ==With exit code 1 the task is still marked complete.==
- **Let CI be the common gate** for every session. Then review by risk: docs need no human, product changes one, risky changes two.
- **Review with fresh eyes:** the reviewing agent should not be the session that wrote the code.
- **Next step up:** one orchestrator session that plans and judges, with worker sessions that build.

> [!question] Interview questions
> 1. **Design a self-improving support agent.** Generator + answer key from real tickets + read-only verifier + coach on candidates; dev/holdout/sealed split; ==veto cases for refunds and privacy==; human approval; canary release; rollback.
> 2. **Why must the verifier be read-only?** Independence. If it can edit, ==its incentives and the score get entangled==.
> 3. **Candidate scores 17/20, live 14/20. Ship?** Not on that alone: the gap is about 1.2 standard errors. Pair the cases, repeat runs, or collect more.
> 4. **Your loop has run 200 rounds against one holdout. Problem?** Yes, ==adaptive overfitting==: you have been optimizing for it indirectly. Rotate cases and confirm on a sealed set.
> 5. **Which checks go in the prompt, in hooks, and in permissions?** Preferences in the prompt, must-run checks in hooks, ==never-events in permissions or the sandbox==.
> 6. **What do you log?** Every candidate, its diff, reason, scores with error bars, verdict, cost. Rejected ideas are training data too.

# Recap
- Answer key first, then generator, verifier, coach, gate.
- Separate permissions keep the score honest.
- Veto cases beat averages. Error bars beat excitement.
- Prompts ask, hooks check, permissions forbid.

**Next:** [Failure Modes and Guardrails](8-failure-modes-and-guardrails.md). Now let's see how these loops go wrong in real life.

# Resources:
1. How To Build Self-Improving AI Agents with Claude (Austin Marchese): https://www.youtube.com/watch?v=UUg5oij7ptw
2. Rethinking Claude Code Best Practices (Lydia Hallie, Anthropic): https://www.youtube.com/watch?v=vlfCjWuv4es · transcript: https://ai.engineer/talks/vlfCjWuv4es-rethinking-claude-code-best-practices
3. Six emerging enterprise patterns (Google): https://developers.googleblog.com/self-evolving-ai-in-practice-six-emerging-enterprise-patterns/
4. Freeze the yardstick first (DEV Community, 2026): https://dev.to/dekita/your-self-improving-agent-is-probably-cheating-freeze-the-yardstick-first-333b
5. The loop from failed run to rollback (Tangle, 2026): https://tangle.tools/blog/self-improving-stack-harness-evolution/
6. Which Self-Improvements Should We Trust? (2026): https://arxiv.org/abs/2609.33180
