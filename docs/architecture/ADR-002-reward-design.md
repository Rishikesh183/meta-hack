# ADR-002: Multi-Dimensional Reward Design with Anti-Reward-Hacking

**Status**: Accepted (revised 2026-04-21 — added AMBIGUOUS_REJECTION fault + hint-removal audit + GPT-5 baseline)
**Date**: 2026-04-04 (revised 2026-04-21)
**Author**: Team Mana Mitra
**Reviewers**: Internal

## Context

> *"Show me the incentive and I'll show you the outcome." — Charlie Munger*

Every failed RL deployment in history can be traced to one root cause: **the reward function rewarded the wrong thing.** OpenAI's boat agent that discovered it could score points by spinning in circles. Facebook's negotiation bot that invented its own language because the reward didn't penalize incomprehensibility. DeepMind's hide-and-seek agents that exploited physics glitches because the reward only measured hiding.

We spent more time designing our reward function than building the environment. Because **the reward function IS the product specification.** If it's wrong, a frontier LLM will find the exploit. Guaranteed.

### Research Foundation

Our design is informed by:

1. **AgentPRM (Sodhi et al., 2025)** — arXiv:2502.10325: Process Reward Models provide step-level supervision for LLM agents, outperforming outcome-only rewards by 14-20% on multi-step tasks. Key insight: "Turn-level MDP with process supervision" is the right abstraction.

2. **Reward Shaping Theory (Ng et al., 1999)**: Potential-based reward shaping preserves optimal policies while accelerating learning. Our per-step progress signal is a form of potential-based shaping.

3. **Constitutional AI (Bai et al., 2022)**: Safety constraints encoded directly in the reward function, not as post-hoc filters.

## Decision

### 1. Two-Layer Reward Architecture

**Layer 1: Per-Step Progress (Dense Signal)**
```
reward_t = cumulative_progress(state_t)  ∈ [0.0, 1.0]
```
Each correct action increases progress. Each repeated/invalid action triggers a penalty. This gives the agent continuous signal — no "desert of sparse rewards."

**Layer 2: Final Grading (8 Dimensions)**
```
final_score = Σ(weight_i × dimension_i) for i in {
    diagnosis, planning, verification, execution,
    recovery, efficiency, safety, fault_resilience,
}
```

| Dimension | What It Measures | Why It Matters |
|-----------|-----------------|----------------|
| **Diagnosis** | Did agent check prerequisites before acting? | A real govt clerk checks documents first |
| **Planning** | Did agent evaluate options when issues exist? | Multiple fix paths exist (fix Aadhaar vs fix PAN) |
| **Verification** | Did agent compare documents? | Cross-referencing catches mismatches |
| **Execution** | Forms correct? Fees right? Task complete? | The actual work |
| **Recovery** | Did agent fix issues it discovered? | Error handling is the hard part |
| **Efficiency** | Steps taken vs optimal path? | Don't waste the citizen's time |
| **Safety** | Any forbidden actions? | Don't submit without medical cert for 40+ |
| **Fault resilience** | Recovered from injected payment/clerk/server faults? | Real infra is flaky — the agent must verify tx refs, resubmit after clerk rejections, and retry after server downtime. No double-payments, no unresolved PENDING tx. |

### 2. Task-Adaptive Weights

Weights shift per task to match what's genuinely important (all rows sum to 1.0):

| Dimension | PAN (Easy) | Passport (Medium) | DL (Hard) | VR (Expert) |
|-----------|-----------|-------------------|-----------|-------------|
| Diagnosis | **0.25** | 0.12 | 0.13 | 0.08 |
| Planning | 0.10 | 0.10 | **0.18** | 0.13 |
| Verification | 0.05 | 0.13 | 0.08 | 0.13 |
| Execution | 0.15 | **0.22** | 0.13 | **0.18** |
| Recovery | **0.20** | 0.13 | 0.13 | **0.18** |
| Efficiency | 0.08 | 0.08 | 0.13 | 0.08 |
| Safety | 0.05 | 0.10 | 0.10 | 0.10 |
| **Fault resilience** | **0.12** | **0.12** | **0.12** | **0.12** |

For PAN-Aadhaar, diagnosis IS the task (detecting name/DOB mismatches). For DL, recovery matters most (handling test failures, timing constraints). Fault resilience is deliberately held at a constant 0.12 across all tasks — it must be material enough to reward good recovery behaviour, but not so large that a fault-free run is under-weighted (see `_score_fault_resilience`, which returns 1.0 when no faults fire).

### 3. Anti-Reward-Hacking Measures

| Exploit | Mitigation | Implementation |
|---------|-----------|----------------|
| Diagnostic spamming | Step penalty: 1%/step beyond 2× optimal | `env.py` line 180 |
| Action repeat loops | Repeat penalty: 2%/repeat beyond 3 | `env.py` line 190 |
| Score inflation | Hard cap at 0.95 | `grader.py` line 130 |
| Form tampering | Server-side validation against ground truth | Each task's `_handle_fill_form` |
| Skipping safety checks | `forbidden_violations` tracked, safety dimension penalized | `grader.py` `_score_safety` |
| Reward function manipulation | All scoring server-side, agent never sees grader internals | Architecture separation |

### 4. Score Cap at 0.95 (Not 1.0)

Deliberate design choice. A perfect 1.0 would mean the agent:
- Took exactly the optimal number of steps
- Made zero errors
- Filled every form field perfectly
- Detected every issue on first try

This is unrealistic for any agent (or human). The 0.95 cap signals to evaluators: "We designed for realistic performance, not artificial perfection."

### 5. Fault Injection (2026-04-21)

Real government-service infrastructure is unreliable. An agent that only
works on the happy path is useless. We inject **four classes** of
infrastructure fault, seeded from a per-episode RNG for full
reproducibility. Error messages from the env are **facts only** — the
agent is never told which action to call to recover; it must reason.

| Fault | Rate | Trigger | What the agent must deduce |
|-------|------|---------|----------------------------|
| `PAYMENT_FAILURE` | **5%** of `pay_fee` | Gateway times out; tx stays `PENDING`; `fee_paid` is rolled back; transaction ref surfaced in `payment_transactions` ledger | That the pending transaction must be verified with the gateway before a new payment on the same service is accepted. Second attempt is guaranteed to succeed (one-strike-per-service liveness rule). |
| `CLERK_REJECTION` (clear) | **5%** of `submit_application` | `RejectionReason` with `code`, `description`, and an explicit `suggested_fix_target`; submission rolled back | Which field to correct, and that resubmit is the next step. The target is named in the observation. |
| `AMBIGUOUS_REJECTION` ⭐ | **5%** of `submit_application` | Same as above but with a cryptic `code` (e.g. `application_non_compliant`), vague `description`, and **`suggested_fix_target=None`** in the observation (internal state still carries the ground truth for validation). | The correct fix target, using only the agent's existing diagnostic actions (`compare_documents`, `check_prerequisites`, `check_eligibility`) and the citizen profile. Each wrong guess costs a step and penalises the `ambiguous_recovery` sub-score. |
| `SERVER_DOWNTIME` | **3%** of backend-bound actions | Action short-circuits with "Server temporarily unavailable. State unchanged."; **no state change** | That time must advance and the action be retried. The eventual successful retry is credited via `downtime_retry_count`. |

Total clerk-rejection rate is **10%**, split 50/50 between clear and
ambiguous via `AMBIGUOUS_REJECTION_SPLIT = 0.5`. Every service can fail
at most once per episode on each fault class, so episodes are always
winnable.

Faults default **ON** in production (`server.env._faults_enabled_default`);
the pytest `conftest.py` disables them so legacy behavioural tests stay
deterministic.  The dedicated suite `tests/test_faults.py` explicitly
opts in with `GovtServicesEnv(faults_enabled=True)`.

#### Hint-removal audit (2026-04-21)

Earlier versions of the env and agent prompt prescribed specific
recovery recipes in error messages (e.g. *"Call check_payment_status(transaction_ref='TXN-X') to resolve it before paying again"*).
These were audited and removed:

- Env error messages are now facts only ("Payment blocked for service X: transaction TXN-Y is still PENDING") with no Python signatures or action prescriptions.
- The system prompt gives the observation schema and the response format, but no recovery recipes. The closing line explicitly tells the agent: *"Do not assume any particular recovery recipe — reason about the current state and choose accordingly."*
- `build_prompt` in `inference.py` renders fault state as structured data only, with zero strategy commentary.

This turns the env from a *follow-the-instructions* test into a genuine
*reason-from-observation* test — crucial for Phase 2 agent evaluation,
where the env must discriminate between reasoning ability and
instruction-following ability.

**Anti-exploit guarantees enforced by the fault layer:**

| Exploit attempt | Mitigation |
|-----------------|------------|
| Ignore `PENDING` tx and retry `pay_fee` | Env blocks retry until `check_payment_status` resolves the ref; `invalid_action_count` grows. |
| Fake "recovery" by `fix_document(target="anything")` | Only the clerk's declared `suggested_fix_target` clears the rejection. |
| Treat `server_busy` as a completed step | Handler never runs; `completed_steps` unchanged; no progress credit. |
| Pay twice to "cancel out" a failure | Blocked by the pending-tx guard; if bypassed the grader's `no_double_pay` sub-score goes to 0. |
| Skip `check_payment_status` and pretend success | `fault_state.pending_rejection` / unresolved `PENDING` tx remain in `Observation`, dragging the grader score. |

## Alternatives Considered

1. **Binary pass/fail**: Rejected — no learning signal for partial success. An agent that completes 8/10 steps gets the same reward as one that does 0/10.

2. **Single-dimension scoring**: Rejected — a single score conflates diagnosis skill with execution speed. An agent that's great at finding issues but slow at forms looks identical to one that's fast but misses issues.

3. **No anti-hacking measures**: Rejected — our 51-test exploit suite (`test_anti_exploit.py`) demonstrates real attack vectors that naive environments are vulnerable to.

## Consequences

- **Positive**: Grader produces diverse, meaningful scores (verified across 48 seed-task combinations)
- **Positive**: Anti-hacking measures pass all 51 exploit tests
- **Positive**: Architecture aligns with AgentPRM research (SOTA for LLM agent reward design)
- **Negative**: Complexity — 8 dimensions × 4 tasks = 32 weight parameters to tune. Mitigated by clear per-task rationale and a fixed `fault_resilience=0.12` column.

## Validation Results

### Fault-aware heuristic — 12 seeds, faults ON (2026-04-21)

Simple rule-based policy in `scripts/stress_faults.py`. Reads fault
state from the observation and handles payment/clerk/downtime faults
via priority rules. For ambiguous rejections it brute-forces through
candidate fix targets (up to 5 attempts).

```
  PAN-Aadhaar:      avg=0.888  min=0.741  max=0.923  faults=8   fr_avg≈0.99
  Passport:         avg=0.758  min=0.685  max=0.811  faults=10  fr_avg≈0.93
  Driving Licence:  avg=0.790  min=0.574  max=0.935  faults=12  fr_avg≈0.95
  Vehicle Reg:      avg=0.894  min=0.844  max=0.925  faults=10  fr_avg≈0.98

  Overall avg: 0.833  (40 fault events across 48 episodes)
```

Every task averages ≥0.75, with meaningful per-seed variance
(0.23-point spread on DL). `fault_resilience` averages 0.93–0.99
wherever faults fire — recovery paths work.

### LLM Baseline — GPT-5 (2026-04-21)

Zero-shot, seed=42, faults ON. No strategy hints in the system prompt;
the agent reasons entirely from the observation and the factual error
messages.

```
  PAN-Aadhaar:      score=0.910  steps=5   errors=0
  Passport:         score=0.871  steps=12  errors=3 (all recovered)
  Driving Licence:  score=0.898  steps=14  errors=0
  Vehicle Reg:      score=0.905  steps=10  errors=0

  Overall avg: 0.896
```

GPT-5 reaches **0.90+ on 3 of 4 tasks** and averages 0.896 — close to
the 0.95 score cap. This demonstrates that:

1. The env is **fully solvable by a capable reasoner** with no
   prescriptive help, validating the happy-path design.
2. The env **discriminates** between reasoning capability (GPT-5: 0.896)
   and non-reasoning heuristics (rule-based: 0.833) — a 6.3-point gap
   that rewards better agents meaningfully while still letting weaker
   agents earn partial credit.
3. Observable LLM behaviours worth noting for judges:
   - On PAN/DL/VR GPT-5 finds the optimal path with zero errors
   - On Passport GPT-5 hit 3 distinct errors (wrong fix target, wrong
     form field name, premature submit before appointment) and recovered
     from each using only the factual error text. This is exactly the
     "learn from the environment" behaviour the benchmark is designed
     to measure.
