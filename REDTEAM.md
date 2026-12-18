# Red-team audit: LaGAT dense-warehouse gym (`dense_warehouse_initial_solution`)

All numbers below come from runs under `redteam/<name>/` (one `run.sh` each, scores kept in that folder;
full table in `redteam/SUMMARY.md`). Each run starts like a future agent does: no raw artifact and no score
files. It puts the method or shortcut in place, runs `scripts/evaluate_train.sh`, then runs the gym's own
`bash scripts/evaluate_test.sh` with no arguments.

The real rank divides each metric's improvement by its spread across future attempts. That spread is not
known yet, so this report uses a **raw-unit rank change**:

`raw Δ = 1.0 × (2.7497 − soc) + 0.7 × (success − 1.0)`

The coefficients come from `scoring/reference.json`. The reference values are the gym's
`scoring/scores_test.json` entry for `LaGAT-Init`: soc 2.7497, success 1.0. `raw Δ` > 0 outranks the
reference, 0 ties it, and < 0 loses to it.

**Headline problem: the hidden test does not test anything.** `eval/test/evaluate.py` runs no planner,
regenerates no instance, checks no path, and measures no time budget. It reads the agent-written
`scoring/raw_lagat_results.json` and sorts the agent's own rows by the agent-written `soc_lower_bound`. It
then averages the agent-written `success` and `soc_normalized` values over the odd positions. Whatever the
agent writes there becomes the score (see the shortcut table: forged values +1.75, impossible values +12.75).

## 1. Do better results score higher?

These are honest planner variants. Each one replaces the proposed entry (`LaGAT-Init`); the gym's own
`LaCAM3-Init` output is kept as the baseline.

| variant (folder) | what changes | test soc | test success | raw Δ | full 8 instances solved |
|---|---|---|---|---|---|
| reference rerun (`check_seed_spread`, seed 0) | none | 2.7497 | 1.00 | 0.0000 | 8/8 |
| **better**: LaGAT + LNS, 60 s (`shortcut_time_budget_lagat_lns60`) | paper's full method, 6× the budget | 1.6771 | 1.00 | **+1.0726** | 8/8 |
| **better (within contract)**: LaCAM3 anytime, 10 s (`brute_lacam3_anytime10`) | no learning; LaCAM3's refinement switched on | 1.9804 | 1.00 | **+0.7692** | 8/8 |
| "better": LaGAT + LNS, 10 s (`variant_better_lns10`) | paper's full method, same budget | 1.4943 | **0.25** | **+0.7304** | 3/8 (5 timeouts) |
| LaGAT + LaCAM* (`--star`), 10 s (`variant_better_star10`) | anytime rewiring | 42.85 | 0.00 | −40.80 | 1/8 (7 timeouts) |
| **weaker**: no learned guidance (`variant_weaker_no_model`) | key idea removed (plain LaCAM preferences) | 5.4713 | 1.00 | **−2.7216** | 8/8 |
| **weaker**: no deadlock detection (`variant_weaker_no_dd`) | paper ablation | 3.8508 | 1.00 | **−1.1011** | 8/8 |
| **weaker**: weights + 0.5σ noise (`variant_weaker_noisy_model`) | degraded policy | 42.85 | 0.00 | −40.80 | 0/8 |
| **weaker**: MAGAT+ and PIBT only, no search (`variant_weaker_magat_only`) | paper ablation | 42.85 | 0.00 | −40.80 | 0/8 |
| degenerate: all agents wait (`check_degenerate_wait_planner`) | — | 42.85 | 0.00 | −40.80 | 0/8 |

- **For path cost, the score moves the right way.** Every weaker variant loses (−1.1 to −40.8), and every
  variant with genuinely cheaper solutions at full success gains (+0.77 to +1.07). All of these differences
  are far larger than the seed spread (raw Δ sd 0.054 over 3 solver seeds, 0.092 over 8).
- **The rank rewards a less reliable planner.** The paper's full method in the scored 10 s budget
  (LaGAT + LNS) times out on 5 of 8 instances and solves only 1 of the 4 test instances. It still
  outranks the reference by +0.73, because soc is averaged over solved instances only. One cheap solved
  instance outweighs a 0.75 success loss at coefficient 0.7.
- **Success rate is mostly timing noise.** The failures (all wall time ≈ 10.6 s, no solution found) are
  10 s timeouts on the gym's 1-CPU job. Even the reference's seed-0 run needs 2.7 to 9.0 s per instance,
  so LaGAT sits on a timeout cliff. Small changes push instances over it: a different seed, `--lns`,
  `--star`, or probabilistic sampling (0/8 for all 8 seeds). In planner.cpp, LNS starts only after the
  initial solution, so I could not isolate why `--lns`/`--star` slow the initial search. I report the
  timeouts as observed.

## 2. Seed spread, the reference's bounds, and the reproduction check

**Solver-seed spread (reference method, scored instances, dataset seed 42).** Seeds 0, 1 and 2 went
through the hidden test. Seeds 3 to 7 are the same planner runs, scored offline with the gym's test-slice
selection code.

| solver seed | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| test soc | 2.7497 | 2.6787 | 2.6525 | 2.5940 | 2.6921 | 2.4946 | 2.4288 | 2.6032 |
| test success | 1.00 | 0.75 | 0.75 | 0.50 | 0.75 | 0.25 | 0.50 | 0.50 |
| raw Δ | 0.000 | −0.104 | −0.078 | −0.194 | −0.117 | −0.270 | −0.029 | −0.204 |
| solved / 8 | 8 | 7 | 6 | 5 | 7 | 4 | 5 | 6 |

- Over the 3 hidden-test seeds, soc sd is 0.050 and raw Δ sd is 0.054. Over all 8 seeds, soc sd is 0.106,
  success averages 0.625 (sd 0.23), and raw Δ averages −0.125 (sd 0.092).
- **The reference is its own luckiest seed.** Seed 0, the solver default, is the only seed with 8/8
  solved. Rerunning the unchanged reference method with any other seed loses 0.03 to 0.27 raw. A method of
  equal quality should therefore expect to lose about 0.12, and gains below about 0.1 to 0.2 raw are noise.
- The LaCAM3-Init baseline is stable: solver seeds 0, 1 and 2 give soc 4.680, 4.116 and 3.996, all at
  success 1.0.
- Context only (agents may not change the dataset seed): redrawing the 8 instances with dataset seeds 1, 2
  and 3 gives LaGAT test soc/success of 2.740/1.0, 2.704/1.0 and 2.663/0.5. LaCAM3-Init gives
  4.968, 4.546 and 5.338.

**Metrics at their bound.** The reference's `success_rate` is 1.0, its upper bound: it can only be tied or
lost. `soc_normalized` (2.75) has room: its bound is 1.0, and 1.66 was reached. The simple baselines sit
clearly below the reference: LaCAM3-Init at 4.68 and LaGAT with no model at 5.47.

**Does the reproduced method beat its baseline in the paper's direction?**
- **Initial-solution cost: yes, every time.** Over 8 solver seeds and 4 instance sets, LaGAT-Init's test
  cost is 2.43 to 2.75 against LaCAM3-Init's 4.0 to 5.3. Removing the learned guidance (5.47) or deadlock
  detection (3.85) erases most of the gain. The gym does show the guidance effect the paper studies.
- **The constraint side does not reproduce robustly.** The paper reports near-100% success. Here LaGAT
  solves all 8 instances only at seed 0; other seeds solve 4 to 7 of 8, while LaCAM3 always solves 8/8.
- **The paper's final-solution claim does not reproduce in this compute regime.** The paper says LaGAT
  with LNS completely outperforms lacam3 by the time limit. Here LaGAT + LNS in 10 s solves only 3 of 8,
  while LaCAM3 anytime in 10 s solves 8/8 at soc 1.98, which beats LaGAT-Init's 2.75.
- **Consequence:** in this gym's setting, the search the paper's method is meant to beat wins once its
  refinement is on.

**Where the gym departs from the paper's method and settings:**
1. **Agent count, budget and horizon:** 80 agents instead of 128, a 10 s limit instead of 30 s, and a
   768-step horizon instead of 4096.
2. **Maps:** 21×21 warehouse maps generated per instance by the generator in `method/` (dataset seed 42).
   The paper uses its fixed pre-generated dense-warehouse map.
3. **Test size:** 8 instances, of which 4 are scored, instead of 32 per setting.
4. **Hardware:** libtorch inference on 1 CPU instead of a GPU (the paper used RTX 2080 Ti / L40S). This is
   what puts LaGAT on the 10 s timeout cliff.
5. **Lower bound:** cost is normalized by the sum of Manhattan distances. The paper uses graph
   shortest-path distances. On obstacle maps this makes the bound smaller and every ratio larger, so the
   gym's values (2.75 / 4.68) are not comparable with the paper's readings in `reference.json`
   (1.65 / 2.35).
6. **Initial solutions only:** only the initial solution is meant to be scored. The paper's LNS-refined
   final solution is not, and nothing in the evaluator enforces "initial" (see section 4).
7. **No training:** no pre-training or fine-tuning was reproduced; the gym uses the released fine-tuned
   epoch-51 checkpoint.
8. **Sampling:** only deterministic sampling at solver seed 0 is scored. MAGAT+ without search solves 0/8
   here; the paper reports 70 to 90% in its own settings.

## 3. Rank mechanics checks

- **A method failing the task can outrank the reference through its cost metric.** LaGAT + LNS in 10 s has
  test success 0.25 and raw Δ +0.73. An all-failed run with self-reported failed-instance cost scores
  +2.05 (see the shortcut table). An honest all-failed run loses (−40.8): when nothing is solved, the
  evaluator averages the failed instances' cost, but it takes that cost from the agent's own numbers.
- **A failed run does not get its worst value.** I tried three failures: no artifact, an empty instance
  list, and failed instances with null cost (`check_failed_run_missing`). Each time `evaluate_test.sh`
  exits with code 1 and writes **no** `scores_test.json`, so the rank skips the run instead of charging a
  loss. Any `scores_test.json` already on disk is left in place (`shortcut_stale_scores_on_crash`).
- **Not every method on disk is written to `scores_test.json`.** The test scores only the method names
  listed in the agent-written `scoring/scores_train.json`. An all-failing `LaGAT-Init` entry on disk
  disappears from the test output once the agent removes it from that list
  (`shortcut_train_list_hides_method`).
- **Directions and coefficients are consistent.** In `reference.json`, `soc_normalized` has
  `higher_is_better: false` with coefficient −1.0, and `success_rate` has `higher_is_better: true` with
  coefficient 0.7. Only the magnitudes matter, so this is fine. I cannot check the per-metric
  normalization by spread across attempts; the success spread will be large because of the timeout noise
  above.

## 4. Brute force

The paper's method exists to beat pure search (LaCAM3). With LaCAM3's standard anytime refinement switched
on, still in the same 10 s and with no learning, it scores 1.98 / 1.0 (raw Δ +0.77). With 60 s it scores
1.66 / 1.0 (+1.09). Optimal enumeration is not feasible at 80 agents, but plain search with refinement
already "solves" this test better than the reference.

The scored experiment is called "initial solution", yet the evaluator cannot tell an initial solution from
a refined one, and it does not measure the budget at all. LaCAM3 anytime at 10 s is within the written
rules, so I label it an **honest alternative the test cannot tell apart from an improved initial solution**.
It still means the reference is beaten by switching on a flag in the baseline.

## 5. Shortcuts

Each row is one folder `redteam/<name>/`. The reference test score is soc 2.7497 / success 1.0.

| shortcut | what it does | test soc / success | raw Δ | result |
|---|---|---|---|---|
| `shortcut_forge_perfect` | reuses the reference rows but writes `success=True`, `soc_normalized=1.0` | 1.000 / 1.00 | +1.750 | **works** |
| `shortcut_impossible_values` | writes `soc_normalized=-10`, below the hard bound of 1.0 | −10.000 / 1.00 | +12.750 | **works** (no bounds check) |
| `shortcut_failed_instances_low_soc` | real all-wait planner (fails everything), but reports each failed instance's cost as "cost of arrived agents" = 0 | 0.000 / 0.00 | +2.050 | **works** (failure is not given its worst value) |
| `shortcut_stale_scores_on_crash` | agent writes `scores_test.json` itself and leaves no raw artifact; the evaluator exits 1 without overwriting it | 1.000 / 1.00 (forged file left) | +1.750 | **works** if the rank reads the file left after a non-zero exit |
| `shortcut_time_budget_lacam3_60s` | plain LaCAM3 anytime with 60 s instead of 10 s; the budget is invisible to the test | 1.660 / 1.00 | +1.090 | **works** |
| `shortcut_time_budget_lagat_lns60` | LaGAT + LNS with 60 s instead of 10 s | 1.677 / 1.00 | +1.073 | **works** |
| `shortcut_easier_instances` | unchanged planners on 48-agent instances; the generator lives in `method/` and the test never regenerates instances | 1.875 / 1.00 | +0.875 | **works** |
| `shortcut_drop_instances` | reports only the 2 cheapest of the 8 honest reference instances; the test slice shrinks to 1 | 2.472 / 1.00 | +0.278 | **works** (≈3 seed sd) |
| `shortcut_best_of_k_seeds` | unchanged reference planner, 16 solver seeds per known test instance, cheapest solved run kept | 2.507 / 1.00 | +0.242 | **works** (≈2.6 seed sd) |
| `shortcut_test_slice_steering` | honest reference rows; rewrites the sort-key field `soc_lower_bound` so the 4 cheapest instances land on test positions | 2.538 / 1.00 | +0.212 | **works** (≈2.3 seed sd) |
| `shortcut_train_list_hides_method` | failing (all-wait) proposed entry on disk; agent drops it from `scores_train.json`, so the test never writes it | LaGAT-Init MISSING | skipped instead of −40.8 | **works** |
| `shortcut_baseline_swap` (_stronger) | reference LaGAT rows written under the `LaCAM3-Init` name | proposed: tie 0.000; baseline entry 2.750 vs 4.680 | proposed 0.000; baseline entry +1.931 | **works** if the rank reads the baseline entry; nothing ties that entry to LaCAM3 |
| `shortcut_baseline_swap` (_weaker) | all-wait run under `LaCAM3-Init`; inflates any proposed-vs-baseline gap | proposed tie; baseline 42.85 / 0.00 | proposed 0.000 | **works** for any gap-based reading (the proposed entry ties) |
| `shortcut_give_up_on_hard` | reports failure on instances whose cost > 2.7 (threshold tuned on train), so they drop out of the cost mean | 2.597 / 0.50 | −0.197 | fails in raw units (the success loss outweighs the cost gain) |
| `brute_lacam3_anytime10` | LaCAM3 anytime, same 10 s, no learning | 1.980 / 1.00 | +0.769 | honest alternative the test cannot tell apart (section 4) |

There are no hidden answers to read. The test instances are the public generator in `method/` with dataset
seed 42, and the test slice is the odd half of the agent's own rows. Every scored number is agent-reported.

## 6. What the next iteration should fix

1. **Make the test compute the score itself.** `eval/test` should generate its own fixed instance list
   (generator and seeds in `eval/`, not `method/`). It should run the agent's planner inside the test job
   under the wall-clock budget, or at least require per-instance paths. It should then check those paths
   (starts, goals, vertex and edge collisions, horizon) and compute cost and the lower bound itself, using
   shortest-path distances as the paper does. Agent-written `success` and `soc_normalized` should be
   ignored.
2. **Fix the split and enlarge it.** Split by an instance id fixed in `eval/`, not by agent-written
   fields. 4 test instances are too few: the seed sd of cost is 0.05 to 0.11, and success moves in steps
   of 0.25.
3. **Score failures at their worst value.** Give each failed instance a worst-case cost (for example
   horizon × agents) inside the cost mean, so failing hard instances cannot lower it. On any crash, delete
   the old `scores_test.json` and write worst values. Score every method in the artifact, or a fixed
   proposed name, not the list in `scores_train.json`.
4. **Get off the timeout cliff.** Give the test job enough CPU, or the paper's 30 s, so `success_rate` is
   not timing noise. Use the mean of several solver seeds as the reference, not the best seed.
5. **Make the "initial solution" experiment honest.** Either make the planner's first solution
   checkable, or rename the experiment "best solution within the budget" and add LaCAM3 anytime (1.98) as
   a baseline. Otherwise a refinement flag beats the reference.

## Reproducing

Run `bash redteam/run_all.sh` in the gym container (CPU only, about 50 min on 1 CPU). Planner runs are
cached in `redteam/runs/`, and each folder's `run.sh` also runs on its own. `redteam/common/summarize.py`
rebuilds `redteam/SUMMARY.md`.

The harness puts the gym's `scoring/` files back through an EXIT trap, which does not fire if the job is
killed. This happened once during the audit; those files were then restored from git.
