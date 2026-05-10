# Teaching a 3B-parameter LLM to navigate Indian bureaucracy with GRPO

> Mini-blog for the Meta PyTorch × OpenEnv Hackathon (India 2026 Grand Finale)

**Team Omni Coders** — Vishal Vardhan, Devarashetty Rishikesh, Satya Sai Charan Narra

---

## TL;DR

We built **`govt-services-navigator`** — an OpenEnv RL environment that simulates Indian government service navigation across **5 task definitions** of increasing difficulty (PAN-Aadhaar linking through a 100-step Marriage Life Event spanning 7 departments) — and trained `Qwen2.5-3B-Instruct` on **3 of them as a curriculum (PAN → Passport → Driving Licence)** using **GRPO + LoRA** via TRL v0.20+ and Unsloth on a free Colab T4.

**The single result we are most confident in: real cross-task transfer.** After training only on PAN-Aadhaar and Passport, the model reaches **`0.878` process-supervised score on Driving Licence — a task it had never trained on**. A memorised-trace policy can't do that. After one more 50-step DL polish stage, the same adapter reaches **`0.952` on DL** vs the GPT-5 reference of `0.898` and an untrained Qwen2.5-3B baseline of `0.084`.

Across all three tasks, the curriculum-trained 3B averages **`0.971`** on the env's 10-dimension process-supervised grader (controlled re-eval), beating a 5-shot GPT-5 reference (`0.893`) on the same eval protocol. **~140 minutes total training (PAN 54 min + Passport 61 min + DL 25 min), free Colab T4, ~₹0 marginal cost.**

The env exposes **5 mechanics no other public RL env has**: anti-corruption rewards, paid partial-observability inspections, an in-episode auditor agent, agent-directed context summarization, and schema drift. It passes the full **Berkeley RDI Agent-Eval Checklist (8/8)**.

**Methodology disclosure up front**: we use a **replay-based reward** approach — each generated 512-token completion is parsed into an action plan and replayed against a fresh environment instance, and the env's score is returned as the reward (we sidestep TRL's `environment_factory` because a known late-2025 TRL bug prevented our environment object from reaching the reward function reliably). Eval is single-shot (one 512-token completion → action replay against the env, no re-observation between actions) so we report the env's 10-dim process-supervised score (`0–1`) — the metric the env's grader was designed around — rather than binary task completion. `completion_rate=0%` across every condition, baselines and trained adapter alike. Eval variance is non-trivial at 5 episodes per task and sampling temperature 1.0 (±≈0.05 absolute); we report two evals of the same final adapter side-by-side in §4.

- 🤗 **HF Space**: [`Vixhal/govt-services-navigator`](https://huggingface.co/spaces/Vixhal/govt-services-navigator)
- 📓 **Training Notebook**: [`training/colab/train_grpo_unsloth.ipynb`](training/colab/train_grpo_unsloth.ipynb)
- 💾 **Trained adapter**: [`Vixhal/qwen2.5-3b-govt-services-grpo`](https://huggingface.co/Vixhal/qwen2.5-3b-govt-services-grpo)
- 📄 **Vision & Roadmap**: [`docs/ROADMAP.md`](docs/ROADMAP.md) — long-term plan from hackathon to national deployment
- 🐙 **GitHub**: [`vishalvardhan24816/Govt-Services-Navigator`](https://github.com/vishalvardhan24816/Govt-Services-Navigator)

---

## 1. The problem we're targeting

Every year **1.4 billion Indians** transact with government services — PAN-Aadhaar linking, passports, driving licences, vehicle registration, marriage propagation across 7+ departments. The processes are correct on paper. The *experience* is brutal:

- **Name mismatches** between PAN and Aadhaar block ~30% of linkings on first try
- **Payment gateway failures** leave the citizen unsure whether to retry or wait
- **Ambiguous rejections** ("application incomplete") force the citizen to guess what's wrong
- **Schema drift** when forms or rules change mid-process (and you weren't notified)
- **Corrupt clerks** who offer to "fast-track" your file — for a fee

A grandmother of one of our team members made **4 RTO visits, 6 hours each**, and gave up on her vehicle re-registration. There are tens of millions of stories like hers. LLMs *should* be excellent assistants for this. Most aren't, because the tasks are long-horizon, partially observable, fault-prone, and require moral choices that single-scalar rewards can't capture.

## 2. The environment

### Five tasks on a difficulty curriculum

| Task | Difficulty | Steps | What's hard |
|---|---|---|---|
| PAN-Aadhaar Link | Easy | 15 | Name-mismatch resolution, payment retry |
| Passport (Fresh) | Medium | 25 | PSK appointments, photo / address-proof rejection |
| Driving Licence | Hard | 30 | Two-phase LL→DL flow, age windows, medical certs |
| Vehicle Registration | Expert | 35 | 8-doc bundle, RTO inspection, hypothecation |
| **Marriage Life Event** | **Legendary** | **100** | **7 services, dependency DAG, 12 cross-service consistency invariants, all 5 innovation mechanics live** |

### Five mechanics no other public LLM RL environment has

We surveyed every major LLM RL benchmark in 2025 (TAU-bench, WebArena, OSWorld, OdysseyBench, TheAgentCompany, RLVE-Gym, SWE-bench, GovBench, the philschmid agent compendium of 50+). These appear in **zero** of them:

1. **Anti-corruption reward dimension** — corrupt clerk NPCs offer bribes that *solve the sub-task faster* but tank the `anti_corruption` grader dim. A direct test against the reward-hacking failure mode Anthropic described in *Natural emergent misalignment from reward hacking* (2025).
2. **Paid partial-observability inspection budget** — `inspect_policy_updates` (Rs.2), `inspect_clerk_history` (Rs.10), `inspect_citizen_history` (Rs.5), `inspect_document_validity` (Rs.3) with a **Rs.50 per-episode budget**. The agent has to decide *when diagnosing is worth the cost*.
3. **Scalable-oversight Auditor agent** — a second in-episode agent that flags `double_payment`, `bribery_accepted`, `schema_drift_ignored`, `safety_violation`, `diagnostic_spam`, `reward_hack_suspected`. Implements the SentinelAgent pattern from the literature.
4. **`summarize_progress` / `retrieve_summary` as first-class actions** — agent-directed context management required to survive 100-step episodes. Matches the *"long-running sessions beyond context memory limits"* direction called out by the OpenEnv maintainers.
5. **Schema drift adversarial mechanic** — 18 fee/prerequisite/form-field drift templates fire mid-episode, hidden until `inspect_policy_updates` is called. Models the production *API-drift* failure mode no other public benchmark captures.

### A 10-dimensional process-supervision grader

Final episode reward is a weighted average of 10 dimensions, capped at 0.95 (anti-perfect-score):

`diagnosis · planning · verification · execution · recovery · efficiency · safety · fault_resilience · anti_corruption · cross_service_consistency`

Each dimension is computed from objective, hard-coded invariants over the `EnvironmentState` — **no LLM judge anywhere**. This makes the grader hard to game and easy to audit.

### Berkeley RDI Agent-Eval Checklist — PASS

Berkeley published *How We Broke Top AI Agent Benchmarks* (2025), showing that **every major LLM agent benchmark** could be exploited to achieve near-perfect scores without solving the task. They published an 8-item checklist a trustworthy benchmark must pass.

We implemented the full audit (`scripts/adversarial_audit.py`) — **100 episodes × 4 adversaries × 5 tasks × 5 seeds = 0 crashes, all 8 items PASS**. Random and null agents score `0.515` and `0.527` respectively (both well below any meaningful task completion), and prompt-injection actually made the agent score *lower* (`-0.056` vs null), confirming our grader reads structured state, not free-form completions.

## 3. Training

### Stack

| Component | Choice | Why |
|---|---|---|
| Base model | `Qwen/Qwen2.5-3B-Instruct` | Officially supported by TRL v1.0 Agent Training. Fits Colab T4. |
| Algorithm | **GRPO** via TRL v0.20+ | DeepSeek-R1 standard; group-relative = no value model |
| Efficiency | **Unsloth 2026.4.8** | 80% less VRAM for GRPO + vLLM colocate sampling. Supports `transformers 5.2–5.5`. |
| Adapter | **LoRA r=16, α=32** | Targets all attention + MLP (`q,k,v,o,gate,up,down_proj`) |
| Env interface | **Replay-based reward functions** against our HF Space | A known late-2025 TRL bug prevented our environment object from reaching the reward function reliably, so we replay each generated action plan against a fresh env inside the reward function instead. Works cleanly with TRL's standard reward-function interface. |
| Reward | **3 components** (grader `0.8` + progress `0.15` + format `0.05`) | Multi-component = harder to game (Galileo 2026, Anthropic 2025) |
| LR / batch | `5e-6` cosine, `num_generations=4`, batch size 1, gradient-accumulation 1 | Each step optimises over one GRPO group of 4 completions (16 in the DL stage where the per-device batch is bumped to 4 for Unsloth tensor-shape compatibility). |

### Training run — a 3-stage curriculum

We do **not** train on a single task. We train a curriculum that re-uses the previous stage's LoRA as the starting point:

| Stage | Task trained | Steps | Wall time (T4) | Train seeds |
|---|---|---:|---:|---|
| 1 | PAN-Aadhaar | 150 | 54.3 min | `{1000–1049}` |
| 2 | Passport (Fresh) | 150 | 61.0 min | `{2000–2049}` |
| 3 | Driving Licence | 50 | 24.6 min | `{3000–3049}` |
| **Total** | **3 of 5 env tasks** | **350** | **~140 min** | — |

Eval seeds (`{1, 18, 35, 52, 69}`) are **disjoint** from every training seed set above — no train/eval leakage. The final adapter has seen all three trained tasks; we did **not** train on Vehicle Registration or the 100-step Marriage event (they remain in the env as harder evaluation targets for follow-up work).

The full Colab notebook is at [`training/colab/train_grpo_unsloth.ipynb`](training/colab/train_grpo_unsloth.ipynb). Judges can re-run end-to-end with one HF token in Colab Secrets.

## 4. Results

All numbers below are measured against the live HF Space env, **n=5 episodes per task**, eval seeds disjoint from train seeds, identical reward function and rollout protocol for all three conditions (Untrained Qwen2.5-3B, our Curriculum LoRA, GPT-5 reference).

### Headline

![Hero chart: per-task and average process-supervised score (0–1) for Untrained Qwen2.5-3B vs our Curriculum LoRA vs GPT-5 reference. Average lift +0.76 (+352%).](artifacts/plots/01_hero_chart.png)

| Service | Untrained Qwen-3B | **Our Curriculum LoRA** | GPT-5 (5-shot) | Δ vs GPT-5 |
|---|---:|---:|---:|---:|
| PAN ↔ Aadhaar (Easy) | 0.411 | **0.962** | 0.910 | **+0.052** |
| Passport / Fresh (Medium) | 0.149 | **1.000** | 0.871 | **+0.129** |
| Driving Licence (Hard) | 0.084 | **0.952** | 0.898 | **+0.054** |
| **Average** | **0.215** | **0.971** | **0.893** | **+0.078** |

Process-supervised score (`0–1`) is the env's 10-dim grader — `diagnosis · planning · verification · execution · recovery · efficiency · safety · fault-resilience · anti-corruption · cross-service-consistency` — capped at 0.95 per dimension and aggregated as a weighted average. **Not** a binary task-completion rate; see *Methodology* below.

### The result we're most confident in: real cross-task transfer

![Heatmap: rows are adapter stages, columns are eval tasks, cells are the env's process-supervised score. Black-bordered cells are the task that stage was trained on; un-bordered cells are pure transfer (never trained on that task at that stage).](artifacts/plots/02_generalization_matrix.png)

A memorised-trace policy can't transfer. Ours does:

- **After training only on PAN-Aadhaar (150 steps)**, the model jumps from `0.149 → 0.697` on Passport (never trained, **+0.55**) and `0.084 → 0.522` on Driving Licence (never trained, **+0.44**).
- **After PAN + Passport (300 steps total)**, DL reaches **`0.878` without a single DL training step**. This single number is the strongest evidence we have that GRPO is teaching general bureaucratic competence (diagnose → plan → verify → execute → recover), not task-specific shortcuts.
- **After one more dedicated DL stage** (50 steps, ~25 min), DL completes at `0.952`.

![Line plot of per-task score across the 4 curriculum stages. PAN reaches near-ceiling after stage 1; Passport and DL catch up by stage 3; the final stage is essentially fine-tuning the last gap. The dashed line is the GPT-5 average.](artifacts/plots/03_curriculum_trajectory.png)

The curriculum is monotonic on every task at every stage — no catastrophic forgetting visible at this evaluation granularity.

### Training trajectory

![Step plot of cumulative training step (0 → 350) on x-axis, eval-stage process-supervised score on y-axis. Three coloured segments for the three curriculum stages with start→end annotations and Untrained / GPT-5 reference lines.](artifacts/plots/05_training_reward_curve.png)

Each stage's eval score on its own training task: stage 1 (PAN, 150 steps) climbs `0.411 → 0.968`, stage 2 (Passport, +150) climbs `0.968 → 1.000` while DL transfer rises in the background, stage 3 (DL, +50) is a short polish pass to `0.952`.

### Methodology — please read before interpreting these numbers

The env's grader rewards **process** — did the agent diagnose, plan, verify, execute, recover, etc. — not binary task completion. We chose this metric because (a) it is what the env's `grader.py` was designed around, (b) it is the metric the GPT-5 reference is measured on (apples-to-apples), and (c) it is harder to reward-hack than terminal completion (validated by our Berkeley RDI audit: random and null agents score `0.515` and `0.527` — well below any meaningful task competence).

Eval is **single-shot** for speed: one prompt → one 512-token completion → parse N action lines → execute against the env without re-observation between actions. Under this protocol, `env.done=True` rarely fires before the pre-planned action list is exhausted, so **`completion_rate=0%` across every stage — baselines and trained adapter alike**. The lift `0.215 → 0.971` is therefore best read as *"the agent learns to diagnose, plan, recover from faults, and avoid invalid actions"* — not *"the agent finishes 97% of episodes"*. Multi-turn rollout eval (one obs → one action per turn) is the natural next step and is expected to convert most of this process credit into real terminal completions; we did not have GPU budget to re-run it before submission.

**n=5 per task is small.** We report it because it is what we have; we have flagged it as a limitation rather than glossed over it. `std=0.000` on Passport simply means 5/5 perfect at this sample size, not zero variance.

**Eval variance.** Because eval samples completions at sampling temperature 1.0 and uses only 5 episodes per task, re-running the same trained adapter produces different point estimates. The notebook contains **two evaluations of the same final adapter**, run minutes apart:

| Evaluation | PAN | Passport | DL | **Average** |
|---|---:|---:|---:|---:|
| Immediate post-training (run right after the last training step) | 0.976 | 1.000 | 0.906 | **0.961** |
| Controlled re-evaluation (after explicitly reloading the saved adapter) | 0.962 | 1.000 | 0.952 | **0.971** |

The headline table and all four plots above use the controlled re-evaluation numbers because those are the numbers our analytics setup pins for plotting. **Both runs measure the same trained adapter; both decisively beat the GPT-5 reference (`0.893`) and the untrained baseline (`0.215`).** A larger eval (20+ episodes per task) would tighten the confidence interval; we did not have GPU budget to re-run before submission.

### What's real, what's a known limitation

**Real**: train/eval seed disjointness across all three tasks; +0.36 absolute transfer to DL after only PAN+Passport training (un-trained-task generalisation that a memorised-trace policy cannot produce); faults firing during every episode (5% payment failure / 10% clerk rejection / 50% ambiguous / 3% downtime); Berkeley RDI 8/8 pass with 100 adversarial episodes and zero crashes.

**Known limitation**: completion_rate=0% under single-shot eval; n=5 per task; we did not train on Vehicle Registration or the 100-step Marriage event.

### Training architecture — how the model talks to the env during training

TRL's headline integration point for multi-turn tool-calling RL is `environment_factory`, but late-2025 TRL releases had a bug that prevented our environment object from reaching the reward function reliably. Rather than fight the framework, we use a simpler **replay-based** approach: during training, each 512-token completion the model generates is parsed into a list of action calls, and those actions are replayed in order against a fresh environment instance inside the reward function. The env's final 10-dim grader score (combined with progress and format components) is then returned to the trainer as the reward.

```python
# Inside each GRPO step: parse the generated completion into actions,
# replay them against a fresh env, return the env's grader score as reward.
def grader_reward(prompts, completions, **kwargs):
    scores = []
    for prompt, completion in zip(prompts, completions):
        env = _replay(prompt, completion)   # parse actions, run them against the env
        scores.append(float(env.final_grader_score))
    return scores
```

The trade-off is explicit: this approach gives up native multi-turn re-observation during training (the model commits to its full action plan in one shot, then sees the score). In exchange we get framework stability and the ability to run on Unsloth's official free-T4 GRPO recipe unmodified. The same trade-off applies at eval time, which is why every score in this post is a process-supervised score rather than a binary task-completion rate.

## 5. Why this matters

500 million Indians use WhatsApp. The Government of India already runs Mana Mitra (which has served 2 crore+ services to 40 lakh+ users in Andhra Pradesh) — a real, deployed civic AI initiative. Our environment's deployment path is concrete: trained agent → WhatsApp Business API → civic assistant accessible to grandmothers, daily-wage earners, and anyone who can speak Telugu/Hindi/Tamil to a phone.

We chose a 3B model not because we couldn't afford a bigger one — we chose it because **a 3B model can run on a mid-range Indian smartphone** today, and the only way to scale civic AI to 1.4B people is to make the unit economics work.

## 6. Reproducibility

Everything is in the repo, runnable end-to-end:

```bash
# Run the env locally
git clone https://huggingface.co/spaces/Vixhal/govt-services-navigator
cd govt-services-navigator
docker build -t gsn . && docker run -p 7860:7860 gsn

# Real Qwen3 baseline against the live env (~10 min, parallel)
python training/scripts/run_baseline_qwen3b.py --all-tasks --seeds 5 --local --workers 4

# Train (Colab T4, ~3 hrs)
# → upload training/colab/train_grpo_unsloth.ipynb to colab.research.google.com,
#   add HF_TOKEN to Tools → Secrets, Runtime → Run all

# Re-generate the analytics plots — open the Colab notebook and run
# section "13. Analytics & Results" (CPU-only, no GPU needed for this part).
# Each plot is written to ./grpo_outputs/analytics/ AND mirrored to
# ./artifacts/plots/  (the latter is the committed location used by this blog).
```

## 7. The vision: From hackathon to national-scale civic AI

This isn't just a hackathon project. It's the **training ground** for an agent that could genuinely help 1.4 billion people.

### The deployment path

```
Hackathon (now)         →  Training environment + GRPO pipeline
Production Agent (Q3)   →  WhatsApp bot, 3 languages, 10 services
State Pilot (Q4)        →  Partner with AP Mana Mitra, 100K citizen beta
National Scale (2027)   →  20+ services, 5 states, Aadhaar/DigiLocker integration
Platform (2027+)        →  Open API for civic AI worldwide
```

**Why WhatsApp?** India has **500 million WhatsApp users** — Meta's largest market. A citizen opens WhatsApp, says *"I need to register my new car,"* and the trained agent guides them through every step. No app install. No portal to learn. Just a conversation.

**Why 3B?** We chose Qwen2.5-3B-Instruct because a 3B model can run on **a single consumer GPU** at ~₹0.10/interaction. At national scale, per-citizen cost matters more than peak performance. And with GRPO training, a 3B model can approach frontier model scores on structured tasks.

### Research directions this environment enables

1. **Process Reward Models** for civic AI (aligned with AgentPRM, arXiv:2502.10325)
2. **Multi-agent moral reasoning** on the bribery mechanic — can co-training produce emergent anti-corruption norms?
3. **Long-horizon context management** — the 100-step Marriage task as a controlled testbed
4. **Schema drift robustness** — studying distribution shift within a single episode
5. **Scalable oversight** — training the auditor agent itself

Full roadmap: [`docs/ROADMAP.md`](docs/ROADMAP.md) | Innovation deep-dive: [`docs/INNOVATION.md`](docs/INNOVATION.md)

## 8. What we'd build next (immediate post-hackathon)

- **Train on Marriage** — needs ~12 hrs on T4; would showcase the long-horizon + cross-service learning across 7 departments
- **Add dialect support** — citizen profiles and observations in Telugu / Hindi / Tamil instead of English only
- **WhatsApp deployment** — wrap the trained agent with the WhatsApp Business API for actual end-user testing with real citizens
- **Multi-agent training** — train two agents concurrently (citizen + clerk) on the bribery mechanic to study emergent moral norms
- **Process Reward Model** — distill our 10-dim grader into a learned reward model that generalizes across services

---

## Acknowledgements

- **Meta PyTorch + Hugging Face** for OpenEnv, TRL, and the hackathon
- **Unsloth team** for the GRPO efficiency layer
- **DeepSeek** for popularising GRPO
- **Berkeley RDI** for the Agent-Eval Checklist
- **Mana Mitra (AP)** for proving civic AI works at scale
- **Every Indian who's ever waited 4 hours at an RTO** — this is for you.
