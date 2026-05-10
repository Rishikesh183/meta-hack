"""
Quick 12-seed stress test with faults enabled.

Drives a simple hand-coded "informed" policy that can react to fault events.
Prints per-task averages and the overall score so the ADR / README can cite
fresh baselines after fault injection is turned on.
"""

from __future__ import annotations

import statistics
from collections import defaultdict
from typing import List

from server.env import GovtServicesEnv
from server.models import Action, ActionType, TaskId


TASKS = [
    TaskId.PAN_AADHAAR_LINK.value,
    TaskId.PASSPORT_FRESH.value,
    TaskId.DRIVING_LICENCE.value,
    TaskId.VEHICLE_REGISTRATION.value,
]

SEEDS = list(range(24))  # 24-seed sweep so faults reliably fire at 3-10%


def _act(action_type: str, **params) -> Action:
    return Action(action_type=ActionType(action_type), parameters=params)


# Candidate fix targets for ambiguous rejections. The heuristic cycles
# through these when the clerk doesn't name a specific field.
_AMBIGUOUS_CANDIDATES = [
    "photo", "signature", "supporting_document",
    "address_proof", "form_data",
]


def _heuristic_step(env, obs, attempted_ambiguous_targets: set[str]):
    """Pick the next action from available_actions using simple priorities.

    The policy understands fault events: it always prefers clearing a
    PENDING tx or a pending clerk rejection, and uses wait(hours=1) when a
    server-downtime error occurs. When a rejection is ambiguous (no
    suggested_fix_target), it brute-forces through the candidate targets.
    """
    # 1. Server busy? wait & retry.
    if (obs.last_action_error
            and "Server temporarily unavailable" in obs.last_action_error):
        return _act("wait", hours=1)

    # 2. Pending payment? resolve it first.
    pending_tx = next(
        (tx for tx in obs.payment_transactions if tx["status"] == "pending"),
        None,
    )
    if pending_tx is not None:
        return _act("check_payment_status", transaction_ref=pending_tx["ref"])

    # 3. Pending clerk rejection? apply the suggested fix (clear case) or
    #    rotate through candidates (ambiguous case).
    if obs.pending_rejection is not None:
        target = obs.pending_rejection.get("suggested_fix_target")
        if target is None:
            # Ambiguous — pick the next untried candidate.
            next_target = next(
                (t for t in _AMBIGUOUS_CANDIDATES
                 if t not in attempted_ambiguous_targets),
                _AMBIGUOUS_CANDIDATES[0],  # fall back to cycling
            )
            attempted_ambiguous_targets.add(next_target)
            return _act("fix_document", target=next_target)
        return _act("fix_document", target=target)

    # 4. Otherwise, walk the happy path via a fixed priority over
    #    available_actions. Order matters here — diagnostic before execution.
    #    Diagnostic actions (check_prerequisites, compare_documents,
    #    check_eligibility, evaluate_options) are ONCE-PER-EPISODE to avoid
    #    infinite loops — the env lists them in every available_actions for
    #    backwards-compat but the agent should only fire each one once.
    completed = set(obs.completed_steps)
    once_only = {
        "check_prerequisites",
        "compare_documents",
        "check_eligibility",
        "evaluate_options",
    }
    priority = [
        "check_prerequisites",
        "compare_documents",
        "evaluate_options",
        "check_eligibility",
        "fix_document",
        "gather_document",
        "fill_form",
        "pay_fee",
        "book_appointment",
        "submit_application",
        "appeal_rejection",
        "take_test",
        "wait",
        "check_status",
    ]
    # Strip already-done diagnostics so we don't loop on them.
    priority = [a for a in priority if not (a in once_only and a in completed)]

    # Phase-advancing actions must also fire only once per episode.
    #
    # Tasks differ on how they name completed steps:
    #   - Single-phase tasks (PAN, Passport, VR) record bare names like
    #     "fill_form", "pay_fee", "submit_application".
    #   - Multi-phase tasks (DL) use suffixes per phase — e.g. "fill_form_ll"
    #     then "fill_form_dl".
    #
    # Rule: suppress the action only when the EXACT bare name appears in
    # completed_steps (single-phase task has finished that action) OR when
    # BOTH phase-suffixed variants appear (all phases done). Anything else
    # means we're mid-task-phase and still need the action.
    def _is_done(action: str) -> bool:
        if action in completed:                    # single-phase done
            return True
        suffixes = {"_ll", "_dl", "_phase1", "_phase2"}
        suffixed = {action + s for s in suffixes}
        phase_hits = [s for s in completed if s in suffixed]
        # If we see 2+ distinct phase-suffixed steps, all phases are done.
        return len(phase_hits) >= 2

    # DL-specific step names the heuristic needs to recognise per-phase.
    dl_phase1_test_done = "written_test_passed" in completed
    dl_phase2_test_done = "driving_test_passed" in completed
    dl_phase1_book_done = "book_slot_ll" in completed
    dl_phase2_book_done = "book_slot_dl" in completed

    # If the previous submit_application failed because of form_errors,
    # the agent should re-fill the form before submitting again. We detect
    # this via the last_action_error text; a safer pattern would inspect
    # state.form_errors but that's not exposed in the public Observation.
    last_err = (obs.last_action_error or "")
    form_errors_block_submit = (
        "Form has errors" in last_err or "form is incomplete" in last_err
    )

    phase_advancing_done: dict[str, bool] = {
        "gather_document": any(s.startswith("gather_document") for s in completed),
        # Allow re-fill if submit complained about form errors.
        "fill_form": (not form_errors_block_submit) and _is_done("fill_form"),
        "pay_fee": _is_done("pay_fee"),
        "submit_application": _is_done("submit_application"),
        # book_appointment: done when either the plain step or BOTH DL-phase
        # step_ids appear. If we've booked slot_ll but not slot_dl, we're
        # mid-DL and still need book_appointment.
        "book_appointment": (
            "book_appointment" in completed
            or (dl_phase1_book_done and dl_phase2_book_done)
        ),
        # take_test: done when plain step, OR both DL tests. Still needed
        # when only the LL test has passed (DL test is next).
        "take_test": (
            "take_test" in completed
            or (dl_phase1_test_done and dl_phase2_test_done)
        ),
    }
    # After a wait, always check_status next so we catch phase transitions
    # (e.g. inspection complete, registration issued). Prevents infinite
    # wait-wait-wait loops — any real processing timeline advances through
    # alternating wait & status-poll cycles.
    last_completed = obs.completed_steps[-1] if obs.completed_steps else ""
    if last_completed.startswith("wait") and "check_status" in obs.available_actions:
        return _act("check_status")

    for action_name in priority:
        if phase_advancing_done.get(action_name):
            continue
        if action_name in obs.available_actions:
            params = {}
            # fix_document needs a target; pick a reasonable one from pending_issues.
            if action_name == "fix_document":
                target = None
                for issue in obs.pending_issues:
                    if issue.startswith("clerk_rejection:"):
                        continue
                    target = issue
                    break
                if target is not None:
                    # Heuristic: map common issue keys to fix targets.
                    mapping = {
                        "name_mismatch": "aadhaar_name",
                        "dob_mismatch": "aadhaar_dob",
                        "address_mismatch": "aadhaar_address",
                        "aadhaar_address_outdated": "aadhaar_address",
                        "address_proof_invalid": "address_proof",
                        "photo_invalid": "photo",
                        "photo_rejected": "photo",
                        "insurance_expired": "insurance",
                        "missing_puc": "puc",
                        "invoice_discrepancy": "invoice",
                        "hypothecation_required": "hypothecation",
                        "inspection_failure": "chassis",
                        "medical_cert_missing": "medical_cert",
                    }
                    params["target"] = mapping.get(target, target)
                else:
                    continue  # nothing to fix
            elif action_name == "gather_document":
                # Sweep-gather everything at once. Tasks that expose the
                # GATHER action generally accept target="all" as shorthand.
                params["target"] = "all"
            elif action_name == "fill_form":
                # Populate common form fields from the citizen profile so
                # validating tasks (e.g. Passport) don't mark the form as
                # empty. Tasks that auto-populate server-side will simply
                # ignore these params. Field names follow the conventions
                # used in the task grounds-truth tables.
                docs = getattr(obs, "citizen_documents", {}) or {}
                cz_summary = getattr(obs, "citizen_summary", "") or ""
                # Preferred document priority (more-authoritative first):
                doc_priority = [
                    "aadhaar_card", "birth_certificate", "pan_card",
                ]

                def _field_from(doc_key: str, field: str) -> str:
                    d = docs.get(doc_key) or {}
                    if not isinstance(d, dict):
                        return ""
                    fields = d.get("fields", d) or {}
                    return str(fields.get(field, "") or "")

                def _first(key: str) -> str:
                    # Try preferred docs first, then any doc.
                    for dk in doc_priority:
                        v = _field_from(dk, key)
                        if v:
                            return v
                    for d in docs.values():
                        if isinstance(d, dict):
                            fields = d.get("fields", d) or {}
                            if key in fields and fields[key]:
                                return str(fields[key])
                    return ""

                # Pull address — preferentially current_address from summary.
                present_address = ""
                for line in cz_summary.splitlines():
                    if line.lower().startswith("current address:"):
                        present_address = line.split(":", 1)[1].strip()
                        break
                if not present_address:
                    for line in cz_summary.splitlines():
                        if line.lower().startswith("address:"):
                            present_address = line.split(":", 1)[1].strip()
                            break
                if not present_address:
                    present_address = _first("address")

                # Common fields that show up across tasks. Tasks that don't
                # have a given field just ignore it.
                params.update({
                    "applicant_name": _first("name"),
                    "name": _first("name"),
                    "dob": _first("dob"),
                    "father_name": _field_from("birth_certificate", "father_name")
                                   or _first("father_name"),
                    "mother_name": _field_from("birth_certificate", "mother_name")
                                   or _first("mother_name"),
                    "present_address": present_address,
                    # Passport-specific but inert for other tasks.
                    "application_type": "fresh",
                    "booklet_type": "36_pages",
                    "scheme_type": "normal",
                })
            elif action_name == "wait":
                params["days"] = 30
            return _act(action_name, **params)
    return _act("check_status")


def run_episode(task: str, seed: int) -> dict:
    env = GovtServicesEnv(seed=seed, faults_enabled=True)
    obs = env.reset_for_http(task, seed=seed)
    # Per-episode memory of which fix targets the heuristic has already tried
    # while an ambiguous rejection was pending. Reset per new rejection.
    attempted_ambiguous: set[str] = set()
    prev_rejection_code = None
    final_info = None
    for _ in range(env.TASK_CONFIGS[TaskId(task)]["max_steps"] + 5):
        # Reset the attempted-targets set whenever a new rejection starts
        # (or when the previous one clears).
        current_code = (
            obs.pending_rejection.get("code")
            if obs.pending_rejection else None
        )
        if current_code != prev_rejection_code:
            attempted_ambiguous.clear()
            prev_rejection_code = current_code
        action = _heuristic_step(env, obs, attempted_ambiguous)
        result = env.step_for_http(action)
        obs = result.observation
        if result.done:
            final_info = result.info
            break
    grade = (final_info or {}).get("final_grade", {"score": 0.0, "breakdown": []})
    fr = next(
        (d for d in grade.get("breakdown", []) if d["name"] == "fault_resilience"),
        None,
    )
    # Read fault count directly off the canonical fault_state — observation
    # can lag by one step if the episode ended mid-handler.
    total_faults = len(env._task_state.fault_state.fault_events)
    return {
        "task": task,
        "seed": seed,
        "score": grade.get("score", 0.0),
        "fault_resilience": fr["score"] if fr else None,
        "fault_events": total_faults,
    }


def main():
    per_task: dict[str, List[dict]] = defaultdict(list)
    for task in TASKS:
        for seed in SEEDS:
            per_task[task].append(run_episode(task, seed))

    print(f"\n=== 12-seed stress test (faults ON) ===\n")
    header = f"{'Task':<24} {'avg':>6} {'min':>6} {'max':>6} {'fr_avg':>8} {'faults':>8}"
    print(header)
    print("-" * len(header))
    overall = []
    for task, rows in per_task.items():
        scores = [r["score"] for r in rows]
        fr_scores = [r["fault_resilience"] for r in rows if r["fault_resilience"] is not None]
        faults = sum(r["fault_events"] for r in rows)
        overall.extend(scores)
        fr_avg = statistics.mean(fr_scores) if fr_scores else float("nan")
        print(
            f"{task:<24} {statistics.mean(scores):>6.3f} {min(scores):>6.3f} "
            f"{max(scores):>6.3f} {fr_avg:>8.3f} {faults:>8}"
        )
    print("-" * len(header))
    print(f"{'overall':<24} {statistics.mean(overall):>6.3f}")


if __name__ == "__main__":
    main()
