# Verification Report (hardening iteration)

## Checks performed

- **Evaluator logic, locally:** I tested the plan checker on swap, vertex, jump, obstacle, not-at-goal and
  wrong-start plans. SoC follows the "stays at goal" definition. RLIMIT_CPU kills a busy loop. CPU of forked
  workers and of detached `setsid` daemons is accounted and no leftovers survive. Shortcut registries score the
  worst value. Freezing stores only registry runs. A fingerprint mismatch fails loudly. The `prepare` CPU
  allowance is enforced across entries.
- **Jobs:** I ran them on the real test evaluator: job 1 `fd0bbc4f-976` (train, 80 agents), job 2 `9d36a66c-cc7`
  (agent-count rule on train; test-side variants and all shortcuts) and job 3 (fresh build and stored scores,
  alone).
- **Determinism:** a second run of the reference on a differently loaded node matches to +0.0002 soc (paired SE
  0.0001).
- **Separation:** `eval/` and `data/` do not import `method/`, and `eval/train` and `eval/test` share no code.
  Test instances exist only in `eval/test/`, and no method name is hardcoded (the proposed names come from
  `scoring/reference.json`).
- **Fresh clone:** `scripts/download.sh` fetches the checkpoints from GitHub. The build needs only the container's
  torch, and `python validate.py` passes.

## Final judgment

- Milestone: core_claim_plus.
- Ready for gym use: yes.
- Key limitations (HARDENING.md, section 6):
  - The effect vs anytime lacam3 is in the paper's direction but small (3.6%).
  - Only the 64-agent point is scored.
  - A `prepare` step can still use the rest of its 360 CPU-s allowance before the instances run.
