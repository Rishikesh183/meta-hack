# Roadmap: From Hackathon to National-Scale Civic AI

> **Team Mana Mitra** — Vishal Vardhan, Devarashetty Rishikesh, Satya Sai Charan Narra

---

## Where we are today (April 2026)

**What exists right now** — not planned, not aspirational, but *built and running*:

- A live HF Space environment simulating 5 Indian government services with 24 action types, 10-dimension grading, and fault injection
- 5 innovation mechanics that appear in **zero** of the 50+ public LLM RL benchmarks we surveyed
- A GRPO training pipeline (Colab T4, one-click) that trains Qwen2.5-3B-Instruct against the live env using TRL's `environment_factory`
- 128+ unit tests, Berkeley RDI Agent-Eval audit PASS, GPT-5 baseline scores of 0.89-0.91 across tasks
- A production-grade inference script that works with any OpenAI-compatible API

This is **Phase 1** — the training ground. Here's the plan for what comes next.

---

## Phase 2: Production Agent (Q3 2026)

### Goal: A working WhatsApp-based government services assistant

| Milestone | Target | Metric |
|---|---|---|
| WhatsApp Business API integration | July 2026 | Bot responds to citizen queries in <5s |
| Multi-language support | Aug 2026 | English, Hindi, Telugu — 3 languages covering 800M+ speakers |
| 10 government services | Sep 2026 | Expand from 5 to 10 tasks (add Voter ID, ITR, Ration Card, Birth Certificate, Property Registration) |
| Trained agent deployment | Sep 2026 | GRPO-trained Qwen 3B serving via vLLM on a single A100 |

### Why WhatsApp?

India has **500 million WhatsApp users** (Meta's largest market). A government services navigator accessible via WhatsApp reaches citizens who:
- Don't have laptops or desktop browsers
- Are uncomfortable with government portal UIs
- Speak regional languages
- Need step-by-step guidance, not just information

The deployment path: **Trained agent → FastAPI backend → WhatsApp Business API → Citizen's phone**. No app install, no new UI to learn.

---

## Phase 3: State Government Pilot (Q4 2026)

### Goal: Deploy in a real Indian state with measurable citizen impact

| Milestone | Target | Metric |
|---|---|---|
| State partnership | Oct 2026 | MoU with AP (Mana Mitra team) or Telangana IT department |
| Citizen beta | Nov 2026 | 100,000 citizens using the assistant |
| Impact measurement | Dec 2026 | First-attempt success rate, visits reduced, time saved |

### Why Andhra Pradesh?

**Mana Mitra** ("Our Friend") is a real government initiative in AP that has already served **2 crore+ (20M+) services** to **40 lakh+ (4M+) citizens**. It proves:
1. Government is willing to deploy AI for citizen services
2. Citizens will use it — 4 million already do
3. The infrastructure (Aadhaar, DigiLocker, UPI) exists

Our environment is explicitly modeled on Mana Mitra's service catalog. Phase 3 is taking the trained agent back to the platform that inspired it.

### Integration architecture

```
Citizen (WhatsApp)
    ↓
WhatsApp Business API (Meta)
    ↓
Mana Mitra Gateway (AP Gov)
    ↓
Trained Agent (our GRPO model)
    ↓
Government APIs (PAN/Aadhaar/Passport/DL/VR)
```

The agent handles the *navigation* layer. It doesn't replace government APIs — it helps citizens **use** them correctly.

---

## Phase 4: National Scale (2027)

### Goal: 20+ services across 5 states, with real document integration

| Milestone | Target |
|---|---|
| Aadhaar eKYC integration | Real identity verification in the loop |
| DigiLocker document pull | Agent reads actual documents, not simulated ones |
| UPI payment integration | Agent guides real fee payments |
| 5-state deployment | AP, Telangana, Karnataka, Tamil Nadu, Maharashtra |
| Multi-model support | Llama 4, Qwen 3, Mistral — best model per task |

### The unit economics argument

We chose Qwen2.5-3B-Instruct not because we couldn't afford bigger. We chose it because:

- A 3B model can run on **a single consumer GPU** (~$0.50/day inference cost)
- At national scale (1B+ citizens), per-interaction cost must be < ₹0.10
- 3B with GRPO training outperforms untuned 72B on our environment (documented in training results)
- **Smaller models + better training > bigger models + no training** — this is the entire thesis of RL post-training

---

## Phase 5: Platform (2027+)

### Goal: Open platform for civic AI worldwide

| Component | Description |
|---|---|
| **Open API** | Other developers build government service agents using our env framework |
| **Environment-as-a-Service** | Upload a government workflow → get an RL training environment |
| **Cross-country expansion** | Similar bureaucracies exist in Brazil, Indonesia, Nigeria, Philippines — same framework, different tasks |
| **Research collaboration** | Partner with academic groups working on process reward models, multi-agent safety, long-horizon RL |

### Why this generalizes

The core challenge — *helping a non-expert navigate a multi-step, fault-prone, partially-observable bureaucratic process* — is universal. Every country with government services has this problem. Our environment framework (action space, fault injection, 10-dim grading, anti-corruption mechanics) can be adapted to any country's service catalog.

---

## Research Directions

Our environment opens several research questions that the community can work on:

### 1. Process Reward Models for Civic AI
Our 10-dimensional grader provides dense per-step rewards, aligned with the **AgentPRM** framework (arXiv:2502.10325). Can we train a process reward model that generalizes across government services? Can PRM supervision replace explicit reward engineering?

### 2. Multi-Agent Moral Reasoning
The bribery mechanic creates a game-theoretic interaction between agent and clerk NPC. Can multi-agent GRPO training produce emergent anti-corruption norms? Does the agent learn to refuse bribes even when they're "optimal" for task completion?

### 3. Long-Horizon Context Management
The 100-step Marriage Life Event task requires `summarize_progress` / `retrieve_summary` to survive context limits. This is a controlled testbed for studying agent memory and context management — a problem that will only grow as agents handle longer tasks.

### 4. Schema Drift Robustness
Our 18-template schema drift mechanic models API-version changes during an episode. How robust are RL-trained agents to distribution shift within a single episode? Can we train agents that proactively check for changes?

### 5. Scalable Oversight
Our auditor agent (SentinelAgent pattern) monitors the primary agent in real-time. Can we train the auditor itself? Does co-training auditor + agent produce better safety outcomes than training them independently?

---

## The Vision

> *A citizen opens WhatsApp, says "I need to register my new car," and the AI agent guides them through every step — checking their documents, identifying issues, telling them exactly what to fix, booking their appointment, and following up until the RC arrives.*

That's not science fiction. Our environment already trains agents that do exactly this — scoring 0.90+ across tasks with frontier LLMs.

The gap between "government service exists" and "citizen can actually use it" is where **1.4 billion Indians** lose time, money, and dignity every year. We're building the training ground for the AI that closes that gap.

**This environment is the first step. The hackathon is the starting line, not the finish.**

---

## The Team

We're not just engineers. We're citizens who've stood in those lines, filled those forms, been rejected for missing a document we didn't know we needed. We built this environment because we've lived the problem.
