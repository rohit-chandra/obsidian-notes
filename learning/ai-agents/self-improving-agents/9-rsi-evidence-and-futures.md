Is AI starting to build itself? How progress is measured, what Anthropic's internal data shows, why bottlenecks matter, and what the skeptics say
Previous: [Failure Modes and Guardrails](8-failure-modes-and-guardrails.md) · Map: [The Self-Improvement Map](1-the-self-improvement-map.md)

> [!important] Remember
> - **Strict RSI** = an AI that fully autonomously designs and develops its successor. ==Not achieved as of December 2026.==
> - **METR time horizon:** the length of task (in human time) an AI finishes half the time. It went from about 7 months per doubling to roughly **3.6 months**.
> - Anthropic reports that Claude writes ==over 80% of its merged code== (May 2026). The remaining human edge is ==choosing which problems matter==.
> - **Amdahl's law:** automate one step and the next becomes the bottleneck. Today that is human review.
> - Serious people disagree about what comes next. Know both sides.

# 1. Measuring progress: the time horizon
- Old benchmarks fill up quickly. METR asks something different: ==how long a job can the AI finish?==
- Method: collect tasks, time skilled humans on them, run the AI many times, fit a curve of success against task length, and read off the length where success is 50%.

![Task length completed half the time, from 2 seconds in 2019 to about 40 hours in 2026](attachments/self-improving-agents-anim-17-time-horizon.gif)

| Date | Model | 50% horizon |
|---|---|---|
| 2019 | GPT-2 | 2 seconds |
| 2023 | GPT-4 | 8 minutes |
| Early 2025 | Claude 3.7 Sonnet | 59 minutes |
| Feb 2026 | Claude Opus 4.6 | about 12 hours |
| Nov 2026 | GPT-6 Astra, Claude Opus 5.5 | about 40 hours |

> [!tip] Intuition
> - "40 hours" does **not** mean the AI runs for 40 hours. It means a job that would take a *person* 40 hours.
> - 50% means a coin flip. At 80% reliability the horizon is far shorter: in the 2025 lecture, about 15 minutes instead of 59.
> - Doubling every $d$ months: $H(t)=H_0\cdot 2^{t/d}$. With d = 3.6 that is ==about 10x per year==. With d = 7 it is about 3.3x.

- **Handle with care:** the interval for GPT-6 Astra runs from about 13 to 2,645 hours. Only 9% of METR's task times come from direct human timing. The task set has also changed over the years, so the points are not perfectly comparable.
- METR also finds models weaker than experts ==where feedback is slow and judgment is needed==.

## Two reality checks from CS329A
- **GDPval** (real work from 44 occupations): win-or-tie rate against experts rose from 12.4% (GPT-4o) to 47.6% (Claude Opus 4.1). That growth looks ==linear, not exponential==.
- **DeepScholar-Bench** (write a related-work section): at the time of the lecture ==no system scored above 19%==. The writing was fluent, but key papers and facts were missing.

---

# 2. What Anthropic sees inside
From *When AI builds itself* (June 2026, updated September 2026).

| Measure | Then | Later |
|---|---|---|
| Merged code written by Claude | low single digits (before Feb 2025) | over 80% (May 2026) |
| Code merged per engineer per day | 2024 level | 8x (Q2 2026) |
| Success on open-ended tasks | about 26% (Aug 2025) | about 91% (Sep 2026) |
| Speed-up of a training script | ~3x (Opus 4, May 2025) | ~52x (Mythos Preview, Apr 2026); a skilled human gets ~4x in 4–8 hours |
| Better next step than the human's weak choice | 51% (Opus 4.5) | 64% (Mythos Preview) |

![Session success by task type. The hardest category caught up fastest](attachments/self-improving-agents-shot-16-claude-code-success-rate.png)
*Session success by task type. The hardest category caught up fastest. Source: Anthropic Institute, update of 9/18/2026. Success is judged by a Claude model.*

- **Automated research:** on one alignment problem, Claude agents recovered 97% of a performance gap, against 23% for two researchers in about a week. It took 800 cumulative hours and about $18,000. ==Humans chose the problem and the scoring rule==, and the method did not transfer cleanly to production-size models.

![How often the model suggested a better next step at moments where a researcher took a detour](attachments/self-improving-agents-shot-17-next-step-judgment.png)
*How often the model suggested a better next step at moments where a researcher took a detour. Source: Anthropic Institute. 129 sessions, chosen because the human's step could be improved.*

- **Read the small print:** lines of code overstate productivity (Anthropic says so). Success is judged by a model. And on 127 moments where the human's choice was already strong, models did better only about 20% of the time.
- **What is left for people:** ==research taste==. Which problem matters? Which result do I trust? When do I give up?

> [!example] In plain words
> Edison said genius is 1% inspiration and 99% perspiration. AI is automating the perspiration. The open question is whether the 1% is a different kind of thing, or just the next skill on the list.

# 3. Why speeding up one step is not enough

![A project where coding becomes 8x faster but the whole gets only 2x faster](attachments/self-improving-agents-anim-16-amdahl.gif)

$$S=\frac{1}{(1-f)+\dfrac{f}{s}}$$

> [!tip] Intuition
> - $f$: the share of the work you speed up. $s$: by how much. $S$: the overall speed-up.
> - Coding is 8 of 14 hours, so f = 0.57. With s = 8, S = 2.0. ==Even with infinitely fast coding, S stops at 2.33==, which is 1/(1−f).
> - Memory hook: a faster car does not help in a traffic jam.

- Anthropic says human code review is already such a bottleneck. ==Spotting the next bottleneck becomes the valuable skill.==

# 4. Will it explode or fizzle?
A simple model: let $I$ be AI capability, and let progress depend on how capable the AI already is.

$$\frac{dI}{dt}=k\,I^{\,r}$$

> [!tip] Intuition
> - $r$ = how much a smarter AI speeds up the next improvement.
> - $r<1$: each gain helps less. Growth goes on but ==its rate relative to size fades==.
> - $r=1$: steady exponential growth, like compound interest.
> - $r>1$: each gain helps more. On paper it reaches infinity in finite time, the "intelligence explosion".
> - The whole debate is about $r$, and about whether compute, data and real-world experiments cap $k$.

**Three futures (Anthropic Institute):**
1. **The trend stalls.** S-curve, or limits on energy and chips. They think it unlikely. Even so, today's models would still change a lot.
2. **Compounding gains.** AI does most of the development, humans set direction. ==They see this as likely.==
3. **Full RSI.** AI designs its successors, humans oversee. They are least certain about this one.

**The case for caution about the hype:**
- Gains on code and math come from ==tasks with checkable answers==. Open-ended research is different (Salvaggio, Tech Policy Press).
- One analysis on the *Noahpinion* blog estimates today's loop would need to be about 5 to 10 times stronger to sustain itself.
- Economists are split on whether compute is a hard bottleneck or can be replaced by more AI labour.
- METR itself reports no clear overall acceleration in its index, yet says public evidence ==cannot rule out== a drastic one within a couple of years.

# 5. What could go wrong, and what is proposed
- **Misalignment could compound:** if model N has a subtle flaw and builds model N+1, the flaw may grow. Aligned models could equally help find better safety methods, or stop when something looks unsafe.
- **Concentration of power**, surveillance and manipulation at scale.
- **The coordination problem:** slowing down alone may just hand the lead to someone less careful. Anthropic argues the world should at least have the *option* to pause, which needs several labs and countries, ==ways to verify it==, and agreed rules for starting and ending.
- Verification is hard: a training run is easier to hide than a missile.

# 6. The other limit: energy
- CS329A closes with **intelligence per watt** = average accuracy ÷ average power.
- Local models (20B active parameters or fewer) could answer 88.7% of the single-turn chat and reasoning queries tested. Efficiency improved 5.3x in two years: 3.1x from better models × 1.7x from better chips.
- Idea: ==send easy questions to your laptop and hard ones to the cloud==. Self-improvement loops are compute-hungry, so this decides who can afford them.

# 7. Open problems worth naming
- Verification outside math and code
- Learning from failures, not only successes
- **Continual learning:** updating as you go, instead of in rare training runs
- Keeping self-generated data diverse
- Evals that stay hard, honest and affordable
- Agents that know what they do not know

> [!question] Interview questions
> 1. **Has RSI been achieved? Defend your answer.** No. AI writes much of the code and runs well-specified experiments, but ==humans still choose goals, judge results and own the training process==.
> 2. **Explain the METR horizon and two weaknesses.** Human-time length at 50% success. Weak points: ==huge intervals at the top end==, few direct human baselines, and a bias to clean, checkable tasks.
> 3. **8x more code per engineer. Is that 8x productivity?** No. Lines are a proxy, and by Amdahl ==review and decisions cap the total==. Anthropic says the figure overstates the true gain.
> 4. **METR looks exponential and GDPval looks linear. Contradiction?** Different y-axes: task length vs win rate against experts. A bounded percentage ==cannot grow exponentially for long==.
> 5. **What evidence would convince you that strict RSI has begun?** Successive models where ==the AI chose the research direction==, gains per unit of compute that rise from one generation to the next, and independent replication.
> 6. **You lead a team at a frontier lab. Where do you invest?** In the bottleneck: ==verification and review capacity==, evals for judgment, and oversight that scales with the models.

# Recap
- Time horizons are growing fast, with wide error bars.
- Doing is getting cheap. Choosing and checking are the scarce skills.
- Bottlenecks (review, compute, energy, real-world time) shape the curve.
- Strict RSI is a real research goal, not a fact. Hold both the evidence and the doubts.

**Back to the start:** [The Self-Improvement Map](1-the-self-improvement-map.md)

# Resources:
1. When AI builds itself (Anthropic Institute, 2026): https://www.anthropic.com/institute/recursive-self-improvement
2. METR Q4 2026 capability update: https://metr.org/blog/2026-11-20-q4-2026-capability-update/
3. Per-model horizons and intervals, as reported by Aglena: https://aglena.com/metr-ai-agents-40-hour-time-horizon-doubling-2026/
4. CS329A Part 8 (METR, GDPval, DeepScholar-Bench): https://www.youtube.com/watch?v=8JAqLnTaZu4 · Part 9 (intelligence per watt): https://www.youtube.com/watch?v=AyO6wyu4DEg
5. METR long-task paper: https://arxiv.org/abs/2503.14499 · GDPval: https://arxiv.org/abs/2510.04374 · DeepScholar-Bench: https://arxiv.org/abs/2508.20033
6. Will Compute Bottlenecks Prevent an Intelligence Explosion? (2025): https://arxiv.org/abs/2507.23181
7. Skeptics: https://techpolicy.press/confronting-the-limits-of-recursive-self-improvement · https://www.noahpinion.blog/p/wheres-the-intelligence-explosion
8. Automated Alignment Researchers (Anthropic, 2026): https://www.anthropic.com/research/automated-alignment-researchers
9. awesome-rsi: https://github.com/Picrew/awesome-rsi
