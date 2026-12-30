# Training log — one standing policy across Asimov 1, Unitree G1 and Unitree H1

> **Status: experimental / work in progress.** This log records an ongoing exploration — many runs here are
> experiments that did not work (they're kept on purpose). Simulation only; nothing is validated on hardware.


Sessions: 2026-11-25 → 2026-11-26 (runs 1–11), 2026-11-26 afternoon/evening (runs 12–17), 2026-11-27/28 (runs 18–28), Apple M1 MacBook Air (8 GB, CPU only).
Everything here is **simulation only** (MuJoCo 3.4.0). Nothing has been run on hardware.

---

## 1. TL;DR — where we are

* A single PPO policy (one network, **no body ID input**) keeps **Asimov 1, Unitree G1 and Unitree H1**
  standing for the full 20 s with no pushes and recovers from moderate pushes (~0.6 m/s) on all three.
* **🏆 Best overall: `runs/student_v3_backup`** (git tag `best-student_v3`) — RMA student, ±0.5 rad leg range, trained
  on pushes up to 1.6 m/s, **no body info at run time**. Clearly better than student_v2 on 7 of 24 paired 50-episode
  cells and clearly worse on none; biggest gains on G1 (1.4 m/s: 9.8 → 13.9 s) and H1 (§5.10).
  Previous best: `runs/student_v2_backup` (tag `best-student_v2`, §5.8–5.9). Teacher: `runs/teacher_v3_backup`.
* **Best H1:** `runs/h1_v2_backup` (H1 specialist; G1 is broken in this one).
* **Best Asimov-only:** `runs/stand_v3_asimov_backup`.
* **🏆 Best overall now: `runs/switch_v6_db3i`** (tag `best-switch_v6_db3i`) — switch_v6 with a debounced switch:
  rotation/tilt spikes must last 3 steps before the recovery policy takes over, body speed still switches at once.
  G1 turning 8→4.5°, sway/drift down; push recovery = student_v3 (21/24 equal, 2 better, 1 worse) (§5.24).
  Round 6 fixed the H1 but not the G1; G1 width comes from the recovery policy spreading the feet (§5.24).
* **Best stand policy: `runs/stand_student_v7_backup`** (tag `best-stand_student_v7`) — corrective step (§5.25): on its
  own it meets **every posture target on all three robots**; inside the switch the G1 gets restless again.
* `runs/switch_v7` (tag `best-switch_v7`) — **rejected after watching it (2026-11-30); not used.** STAND policy from round 4 (width ×3, toe ×2,
  extra-wide starts). **Asimov and H1 meet every posture target** (H1 toe 13→2°, twist 10→2°). G1 is the last one:
  width +26→+17 cm, twist 12°, and it turns 15° in 18 s while standing (worse than v6's 8°). Push recovery =
  student_v3 (23/24) (§5.22). Round 5 (G1-heavy, turning penalty ×3, `switch_v8`) made the G1
  turn *more* (23°) and hurt Asimov pushes — not adopted (§5.23).
* Previous: `runs/switch_v6` (tag `best-switch_v6`) — STAND policy from round 3 (twisted-start
  practice, fast G1, 8 robots). Asimov meets every posture target; G1 toes 15→5°, twist 19→13°, turning 39→8°;
  H1 width +10→+2 cm, twist 18→10°. Push recovery = student_v3 (23/24). Still open: G1 width (+26 cm), H1 toe-out
  (13°) (§5.21).
* Previous: `runs/switch_v4` (tag `best-switch_v4`) — like switch_v3 but the STAND policy is the
  G1-weighted `stand_student_v1`: **Asimov fully square** (twist 2°, toes 2°, +9 cm), G1 twist 29→19°, toes 31→15°,
  push recovery still = student_v3 (23/24 cells). G1/H1 still visibly twisted (~15–19°); G1 slowly turns (§5.20).
* Previous best: `runs/switch_v3` (mode switch, tag `best-switch_v3`) — student_v3 recovers from shoves,
  student_v9 holds a proper quiet stance; switches on sensed motion, blends back after 1 s calm. **Push recovery = student_v3
  (no clear difference in 23/24 cells)**, quiet stance close to student_v9 (Asimov untwisted, H1 near-normal width and
  still). No new training; no body info at run time (§5.19). G1 stance still wide/twisted.
* Runs 31–32 (`teacher_v9`, `student_v9`) — strong untwist rewards (`recover6`). **First posture version to
  fix the twist:** Asimov twist 22→12°, toe-out 29→15°; H1 width +21→+4 cm, twist 25→20°, toe-out 24→16°; G1 unchanged.
  But push recovery clearly worse in 21/24 cells (§5.18). **Best quiet stance = student_v9; best recovery = student_v3.**
* Runs 29–30 (`teacher_v8`, `student_v8`) — posture v3 (loophole closed). No reward hacking and the robots
  stand very still, but **stance shape barely improved** (twist/toe-out unchanged) and **push recovery clearly worse in
  20/24 cells** — third posture attempt with the same trade-off (§5.17). student_v3 stays best.
* Runs 27–28 (`teacher_v7`, `student_v7`) — posture v2 (gradual penalties + 1 s grace period after pushes).
  **Reward hacking:** on G1/H1 it never stands still (marches/spins in place: H1 drifts ~4 m and G1 turns ~860° in
  18 s) so it is never "calm" and avoids the posture penalties; push recovery clearly worse. Not adopted (§5.16).
* Runs 25–26 (`teacher_v6`, `student_v6`) — posture rewards for a *proper* quiet stance (§5.15). Stance
  partly better (feet side by side, no drift) but **push recovery clearly worse** (−4 to −7 s at 1.0 m/s). Not adopted.
* Run 24 (`selfsense_v1`) — student with 1 s memory + direct body-fact estimation ("self-sense").
  Senses its body clearly better (friction, motor stiffness/strength) but **balances the same** as student_v3 (§5.14).
* Runs 22–23 (`teacher_v5`, `student_v5`) — torque-aware reward (`--task recover2`). **Asimov clearly better at
  1.4–1.6 m/s, but G1 and H1 clearly worse at 1.0 m/s** — another trade-off; student_v3 stays the best all-rounder,
  student_v5 is the best *Asimov* policy (§5.13).
* Runs 20–21 (`teacher_v4`, `student_v4`) — hip yaw + knees widened to ±0.75 rad. **Did not help**
  (G1 clearly worse at 0.6/1.0 m/s, Asimov only a non-significant trend up at 1.4–1.6 m/s); student_v3 stays best (§5.11).
  Before that: harder pushes (runs 18–19, §5.10). Before that:
  real ±0.5 rad range (runs 16–17, §5.8), RMA teacher–student v1 (runs 14–15, §5.7).
  Earlier experiments: `runs/feel_v1` (feel + memory, on par with mixed3_v3, §5.6), `runs/hist_v1` (no gain, §5.5).
* **Confirmed with a 50-episode, paired-seed evaluation (§5.9):** student_v2 is clearly better than mixed3_v3 at
  1.4 m/s on all 6 body configs and at 1.0 m/s on 5 of 6 (6th: tie); biggest gain on H1 (+10 s at 1.0 m/s).
* **Main open problems now:** pushes ≥1.4 m/s still knock robots over most of the time (best: falls 58–94% at
  1.4 m/s, 86–98% at 1.6 m/s); Asimov gained nothing from harder-push training; hip yaw (Asimov, G1) and H1 knees still
  hit the ±0.5 rad cap; sim-only setup. (The varied-G1 light-push watch item is resolved: falls 17 → 7 of 50.) The body trade-off ("see-saw") was largely solved by RMA + the wider leg range.

Total training: **318M environment steps** across 57 runs, ≈ **29.8 hours** of training time (incl. round 2, not adopted).

---

## ▶ Resume here (2026-12-08)

**Best policy: `runs/ppo_bigpool_v1_backup`** (§5.38). Every later round was worse (§5.46–5.50). Training robots:
asimov, g1fast, h1, n1, apollo (Berkeley set aside). Unseen, never trained or benchmarked: R1, H1-2, H2, T1,
Adam Lite, OP3. Body pool: `bodies/pool_f4` (121 formula bodies per robot, formula checked 2026-12-08: targets within
3 %, d=0 = real robot, L/R symmetric). Benchmarks: `bench.py` (held-out bodies), `realgap.py` (real-world flaws).
- **Open 1, Apollo:** stands still with bigpool_v1 (14/15) but never survives shoves; every Apollo round so far made
  it worse (harness, Apollo-only, smaller steps, wider stance §5.47–5.50). Mostly falls backward; smallest foot base
  for its height. Next idea: check whether recover9 pays Apollo more for standing than for falling (reward_breakdown).
- **Open 2, real-world flaws:** delay and estimated body speed hurt most (40 ms delay 2 %, all flaws 3 % of shoves
  recovered). Training with flaws (`ppo_real_v2`) cost shove recovery everywhere.
- **Rules learned:** with `--noise-scale x` also scale `--lr-actor` by about x (else KL 20x over target, §5.48);
  `--stance` is saved in config and applied by bench/realgap/play.
- **Repo:** `logs/` is local only (in .gitignore, removed from all git history 2026-12-08; old history in
  `../omni-robot-standing-policy-before-log-removal-2026-12-08.bundle`). Push only when the user asks.

**Earlier state (2026-12-04):** 57 runs, ~318M steps, ~29.8 h. §5.32: v4 (standing focus) worse; unseen robots fall sideways (right) —
check ankle-roll wiring next. Best: **`ppo_omni_v3`** (§5.31, need-based sampling): H1-2 9/10 and R1
6/10 stand 20 s. Before that: §5.30 — `ppo_omni_v2` (6 train / 6 unseen robots) did not
improve any unseen robot. Previous: Round 3 (§5.29) committed locally as 102f613 (not pushed; push only when
the user asks). Best single policy now **`ppo_omni_v1`** (direct PPO on 9 robots). Still open: H2 falls in ~2.5 s,
H1-2 never survives shoves, R1 ~half; T1 / Apollo / OP3 (training robots) fall in < 2 s even at difficulty 0.
Next: find why T1/Apollo/OP3 can't stand at all, then longer `ppo_direct.py --resume runs/ppo_omni_v1` rounds.

**Earlier state (2026-12-02):**

**Goal (user):** ONE policy that makes **unseen** robots (H1-2, H2, R1 — never in training) stand. Latest (§5.28):
**`one_student_v3`** = best single network (no switch, no body info): stance 0–3 cm wide / 1° twist on the training
robots, pushes equal to the switch on Asimov and H1 (G1 still worse at ≥1.0 m/s). Unseen robots: R1 stands (3/10 falls)
but is weak under pushes; H1-2 falls 9/10 even standing still and hops/spins; H2 falls in ~2 s — the per-motor
weak-motor variants did not help.

**Next ideas:** (1) find what H1-2 and H2 really lack — run the privileged teacher with each true fact swapped in (motor
torque per joint, mass distribution, waist joints) to see which fact makes it stand; (2) widen body variants toward what
fails (extra waist joints / heavy high torso, ankle-roll weakness alone) without using the robots; (3) PPO fine-tune
one_student_v3 directly on variants (not only imitation); (4) then realism (noise, delay, slopes) and walking.
Best switch still `switch_v6_db3i`; best stand policy `stand_student_v7`; **never use switch_v7**.

**Other open items (priority order):** hold-out robot test (H1-2 / G1-23dof in `../unitree_mujoco`); Asimov hard
pushes (effort-only reward); sim-to-real (real gains, noise, latency, ONNX); limb-length randomization; walking.

**Tools:** `eval_stats.py` (use for every comparison), `stance_quality.py`, `fall_study.py`, `selfsense_probe.py`,
`switch_policy.py`, `play.py`. **Gotchas:** zsh doesn't split `$VAR` lists; no viewer/TensorBoard during training;
`mjpython` for `play.py`; quiet-episode random draws only happen with `--quiet-frac` (eval seeds stay comparable).

---

## 2. Lineage (every checkpoint and what it was trained on)

Each run starts from the previous run's final weights **and** its observation-normalization stats.
`*_backup` folders are read-only copies (`chmod a-w`) made before the next run started from them.

```
stand_v1 ─► stand_v2 ─► stand_v3 ══► [stand_v3_asimov_backup]
 (Asimov)    (Asimov)    (Asimov)            │
                                             ▼
                                          g1_v1 ─► mixed_v1 ══► [mixed_v1_backup]
                                          (G1)    (Asimov+G1)          │
                                                                       ▼
                                                                     h1_v1 ══► [h1_v1_backup]
                                                                     (H1)             │
                                                                                      ▼
            mixed3_v1 ══► [mixed3_v1_backup] ─► mixed3_v2 ══► [mixed3_v2_backup] ─► mixed3_v3 ══► [mixed3_v3_backup]
           (A+G1+H1)                            (A+G1+H1)                          (A+G1+H1, randomized)     │
                                                                                                              ▼
                                                                         h1_v2 ══► [h1_v2_backup] ─► mixed3_v4 ══► [mixed3_v4_backup] ─► hist_v1
                                                                     (H1, randomized)                (3×H1,2×G1,1×A, randomized)          (2× each, randomized,
                                                                                                                                             5-frame obs history)
```

| # | Run | Started from | Bodies (6 parallel envs) | Task | Pushes (ramp, prob/step) | Body randomization | Steps | Train time |
|---|---|---|---|---|---|---|---|---|
| 1 | `stand_v1` | scratch | 6× Asimov | stand | 0.6 fixed, 0.01 | – | 3.0M | 43.6 min* |
| 2 | `stand_v2` | stand_v1 | 6× Asimov | stand | 0.6→1.4, 0.015 | – | 2.0M | 8.9 min |
| 3 | `stand_v3` | stand_v2 | 6× Asimov | recover (stepping) | 1.0→1.6, 0.01 | – | 4.0M | 19.8 min |
| 4 | `g1_v1` | stand_v3_asimov_backup | 6× G1 | recover | 0.3→0.8, 0.01 | – | 3.0M | 17.1 min |
| 5 | `mixed_v1` | g1_v1 | 3× Asimov, 3× G1 | recover | 0.6→1.4, 0.01 | – | 4.0M | 20.1 min |
| 6 | `h1_v1` | mixed_v1_backup | 6× H1 | recover | 0.3→0.8, 0.01 | – | 3.0M | 10.5 min |
| 7 | `mixed3_v1` | h1_v1_backup | 2× each | recover | 0.4→1.2, 0.01 | – | 5.0M | 28.0 min |
| 8 | `mixed3_v2` | mixed3_v1_backup | 2× each | recover | 0.8→1.2, 0.01 | – | 5.0M | 26.3 min |
| 9 | `mixed3_v3` | mixed3_v2_backup | 2× each | recover | 0.6→1.2, 0.01 | **yes** | 6.0M | 28.6 min |
| 10 | `h1_v2` | mixed3_v3_backup | 6× H1 | recover | 0.6→1.2, 0.01 | yes | 4.0M | 12.4 min |
| 11 | `mixed3_v4` | h1_v2_backup | 3× H1, 2× G1, 1× Asimov | recover | 0.4→1.2, 0.01 | yes | 5.0M | 21.8 min |
| 12 | `hist_v1` | mixed3_v4_backup (history 1→5, zero-init) | 2× each | recover | 0.6→1.2, 0.01 | yes | 10.0M | ~48 min |
| 13 | `feel_v1` | mixed3_v3_backup (+feel, 13×2-step history encoder, zero-init) | 2× each | recover | 0.6→1.2, 0.01 | yes | 10.0M | ~1 h 45 min |
| 14 | `teacher_v1` | mixed3_v3_backup (+8 privileged body inputs → body code z, zero-init) | 2× each | recover (PPO) | 0.6→1.2, 0.01 | yes | 6.0M | ~29 min |
| 15 | `student_v1` | teacher_v1_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 0.6→1.2, 0.01 | yes | 3.0M | ~20 min |
| 16 | `teacher_v2` | teacher_v1_backup; **action range ±0.25 → ±0.5 rad over the first half** (real, post-fix) | 2× each | recover (PPO) | 0.6→1.2, 0.01 | yes | 8.0M | ~38 min |
| 17 | `student_v2` | teacher_v2_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 0.6→1.2, 0.01 | yes | 3.0M | ~19 min |
| 18 | `teacher_v3` | teacher_v2_backup, ±0.5 rad | 2× each | recover (PPO) | **1.0→1.6**, 0.01 | yes | 8.0M | ~41 min |
| 19 | `student_v3` | teacher_v3_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | **1.0→1.6**, 0.01 | yes | 3.0M | ~18 min |
| 20 | `teacher_v4` | teacher_v3_backup; **hip yaw + knees ±0.5 → ±0.75 rad** over the first half, others ±0.5 | 2× each | recover (PPO) | 1.0→1.6, 0.01 | yes | 8.0M | ~38 min |
| 21 | `student_v4` | teacher_v4_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 1.0→1.6, 0.01 | yes | 3.0M | ~19 min |
| 22 | `teacher_v5` | teacher_v3_backup, ±0.5 rad | 2× each | **recover2** (torque-aware) | 1.0→1.6, 0.01 | yes | 8.0M | ~40 min |
| 23 | `student_v5` | teacher_v5_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 1.0→1.6, 0.01 | yes | 3.0M | ~20 min |
| 25 | `teacher_v6` | teacher_v3_backup | 2× each, **30% push-free episodes** | **recover3** (posture when calm) | 1.0→1.6, 0.01 | yes | 8.0M | ~39 min |
| 26 | `student_v6` | teacher_v6_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 1.0→1.6, 0.01 | yes | 3.0M | ~19 min |
| 27 | `teacher_v7` | teacher_v3_backup | 2× each, 30% push-free | **recover4** (posture + gradual penalties + 1 s grace) | 1.0→1.6, 0.01 | yes | 8.0M | ~42 min |
| 28 | `student_v7` | teacher_v7_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 1.0→1.6, 0.01 | yes | 3.0M | ~20 min |
| 29 | `teacher_v8` | teacher_v3_backup | 2× each, 30% push-free | **recover5** (posture v3: time-gated + stillness) | 1.0→1.6, 0.01 | yes | 8.0M | ~38 min |
| 30 | `student_v8` | teacher_v8_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 1.0→1.6, 0.01 | yes | 3.0M | ~19 min |
| 31 | `teacher_v9` | teacher_v8_backup | 2× each, 30% push-free | **recover6** (posture v3 + strong untwist) | 1.0→1.6, 0.01 | yes | 8.0M | ~40 min |
| 32 | `student_v9` | teacher_v9_backup (frozen) + new feel-history student | 2× each | DAgger imitation of z | 1.0→1.6, 0.01 | yes | 3.0M | ~20 min |
| 33 | `stand_teacher_v1` | teacher_v9_backup, std raised to 0.45 | **4× G1, 1× Asimov, 1× H1**, 70% push-free | recover6 (stand-only) | 0.3→0.6, 0.01 | yes | 6.0M | ~32 min |
| 34 | `stand_student_v1` | stand_teacher_v1_backup (frozen) + new feel-history student | same | DAgger imitation of z | 0.3→0.6, 0.01 | yes | 3.0M | ~20 min |
| 35 | `stand_teacher_v2` | stand_teacher_v1_backup | 3× G1, 2× H1, 1× Asimov, 70% push-free, `--yaw-still 1.5` | recover6 | 0.3→0.6 | yes | 10.0M | ~55 min |
| 36 | `stand_student_v2` | stand_teacher_v2_backup + student (pushes only) | same | DAgger | 0.3→0.6 | yes | 3.0M | ~20 min |
| 37 | `stand_teacher_v3` | stand_teacher_v1_backup | **8 envs**: 3× **g1fast**, 3× H1, 2× Asimov; 60% push-free; **50% twisted starts** | recover6 | 0.3→0.6 | yes | 8.0M | ~33 min |
| 38 | `stand_student_v3` | stand_teacher_v3_backup + student (**beta 50%**, 50% calm, 50% twisted starts) | same | DAgger | 0.3→0.6 | yes | 4.0M | ~20 min |
| 39 | `stand_teacher_v4` | stand_teacher_v3_backup | same 8 envs; **width ×3, toe ×2, extra-wide starts (0.4 rad)** | recover6 | 0.3→0.6 | yes | 8.0M | ~33 min |
| 40 | `stand_student_v4` | stand_teacher_v4_backup + student (beta 50%, 50% calm, 50% bad starts) | same | DAgger | 0.3→0.6 | yes | 4.0M | ~20 min |
| 41 | `stand_teacher_v5` | stand_teacher_v4_backup | **4 G1** / 2 H1 / 2 Asimov; **turning penalty ×3**; rest as run 39 | recover6 | 0.3→0.6 | yes | 8.0M | ~33 min |
| 42 | `stand_student_v5` | stand_teacher_v5_backup + student | same | DAgger | 0.3→0.6 | yes | 4.0M | ~20 min |
| 43 | `stand_teacher_v6` | stand_teacher_v3_backup | 3 G1 / 3 H1 / 2 Asimov; **width ×2, toe ×2, twist ×2**, extra-wide starts | recover6 | 0.3→0.6 | yes | 8.0M | ~36 min |
| 44 | `stand_student_v6` | stand_teacher_v6_backup + student | same | DAgger | 0.3→0.6 | yes | 4.0M | ~20 min |
| 45 | `stand_teacher_v7` | stand_teacher_v6_backup | same 8 envs; **corrective step (recover7)**, flat wide starts | recover7 | 0.3→0.6 | yes | 8.0M | ~37 min |
| 46 | `stand_student_v7` | stand_teacher_v7_backup + student (flat wide starts) | same | DAgger | 0.3→0.6 | yes | 4.0M | ~19 min |
| 47 | `teacher_v10` | teacher_v3_backup | 3 G1 / 3 H1 / 2 Asimov, **16 body variants each** | recover (PPO) | 0.6→1.6 | yes | 12.0M | ~46 min |
| 48 | `stand_teacher_v8` | stand_teacher_v7_backup | same, 16 variants each | recover7 | 0.3→0.6 | yes | 10.0M | ~42 min |
| 49 | `one_student_v1` | teacher_v10 + stand_teacher_v8 (two-teacher DAgger), own network | same, 16 variants | imitation | 0.6→1.6 | yes | 8.0M | ~61 min |
| 50 | `one_student_v2` | one_student_v1_backup; same teachers (v10 + stand v8); **episodes start in STAND mode** | same, 16 variants | imitation | 0.6→1.6 | yes | 6.0M | ~47 min |
| 51 | `teacher_v11` | teacher_v10_backup | same, 16 variants + **per-motor factors** (torque ×0.25–1.3, kp ×0.6–1.4) | recover (PPO) | 1.0→1.6 | yes | 8.0M | ~31 min |
| 52 | `stand_teacher_v9` | stand_teacher_v8_backup | same, 16 variants + per-motor factors | recover7 | 0.3→0.6 | yes | 8.0M | ~34 min |
| 53 | `one_student_v3` | one_student_v2_backup; teachers v11 + stand v9 | same, 16 variants + per-motor factors | imitation | 0.6→1.6 | yes | 6.0M | ~58 min |
| 57 | `ppo_omni_v4` | ppo_omni_v3_backup (resume) | same 6 robots, need-based sampling, floor 10 %; **standing focus**: 70 % no-shove episodes, shove chance 0.3 %/step | recover7 (PPO) | 0.6 (×√height) | yes | 6.0M | ~50 min |
| 56 | `ppo_omni_v3` | ppo_omni_v2_backup (resume: actor, critic, noise, difficulty) | same 6 robots; **need-based sampling** (step share ∝ 1 − survival/40 s, floor 5 %) | recover7 (PPO directly) | 0.6 (×√height) | yes | 3.0M | ~22 min |
| 55 | `ppo_omni_v2` | one_student_v3_backup (actor); new critic | **6 training robots** (Asimov, G1, H1, N1, Berkeley, Apollo) × 25 bodies; T1 / Adam Lite / OP3 now UNSEEN | recover7 (PPO directly) | 0.6 (×√height) | yes | 3.0M | ~23 min |
| 54 | `ppo_omni_v1` | one_student_v3_backup (actor); new privileged critic | **9 robots** (+ T1, N1, Adam Lite, Apollo, Berkeley, OP3) × 25 extreme bodies (`bodies/pool_v1`), per-robot curriculum, 40 s episodes, mid-episode body changes | recover7 (**PPO directly**, no teachers) | 0.6 (×√height) | yes | 2.0M | ~16 min |
| 24 | `selfsense_v1` | teacher_v3_backup (frozen) + new student: **1 s memory (25×2)**, **+ body-fact head** | 2× each | DAgger imitation of z + aux facts | 1.0→1.6, 0.01 | yes | 6.0M | ~42 min |

\* stand_v1 was slowed ~3× for part of the run by a MuJoCo viewer and TensorBoard competing for CPU.

Push ramp: speed rises linearly from start→end over the first 70% of the run, then holds.
`stand_v1`/`stand_v2` predate `config.json`; they use task `stand`, action limit 1.0.
All later runs: task `recover`. Their config says action limit 2.0, but **because of a resume bug the
effective action range was ±1 (±0.25 rad) in every run** — see the correction in §6.8. Training and
evaluation both used ±1, so all results are consistent.

---

## 3. Robot models

| | Asimov 1 (25-DOF) | Unitree G1 (29-DOF + hands) | Unitree H1 |
|---|---|---|---|
| Source | `../asimov-1/sim-model/asimov_1_25dof/xml/asimov_1_25dof.xml` (menloresearch/asimov-1) | `../Robot Policy Lab/Robot_Assets/unitree_lerobot/unitree_lerobot/eval_robot/assets/g1/g1_body29_hand14.xml` (Apache-2.0) | `../unitree_mujoco/unitree_robots/h1/scene.xml` (unitreerobotics/unitree_mujoco, BSD-3) |
| Mass | 35.6 kg | 34.4 kg | 51.6 kg |
| Stand pelvis height | 0.621 m | 0.780 m | 1.029 m |
| Leg joints | 6 + 6 | 6 + 6 | **5 + 5 (no ankle roll)** |
| Waist joint (policy) | `waist_yaw_joint` | `waist_yaw_joint` | `torso_joint` |
| Foot contact | 4 spheres/foot (upstream) | 4 spheres/foot (upstream, we named them) | sole mesh 30 cm × **3 cm**; we added 4 spheres, mesh made visual-only |
| Leg torque limits | 17–45 Nm | 50–139 Nm | hips 200, knee 300, **ankle 40 Nm** |
| Actuators total | 25 | 43 | 19 |

All upstream files are **unmodified**; scenes are built in memory with `MjSpec`
(`scene.py` for Asimov, `robots.py` for G1/H1) which:
* removes any existing motors and adds **PD position actuators** on every hinge joint
  (force-limited to the model's torque limits),
* names the foot contact spheres `{left,right}_foot{1..4}_collision`,
* sets physics to Asimov's options (dt 0.005, implicitfast, elliptic cone, impratio 10),
* adds a `stand` keyframe from the **same canonical stand pose** on every robot
  (hip pitch −0.2, knee +0.4, ankle pitch −0.2 rad in Asimov's convention), feet placed exactly on the floor.

### PD gains (kp, kd)

| Joint group | Asimov | G1 | H1 |
|---|---|---|---|
| hip pitch / roll | 150, 5 | 100, 2.5 | 150, 3 |
| hip yaw | 80, 3 | 100, 2.5 | 150, 3 |
| knee | 200, 6 | 150, 4 | 200, 4 |
| ankle pitch | 100, 4 | 40, 2 | 40, 2 |
| ankle roll | 50, 2 | 40, 2 | – |
| waist | 80, 3 | 200, 5 | 300, 6 (torso) |
| arms / neck / hands | 10–40 | 2–40 | 100 |

Asimov gains are my choice (upstream ships no actuators) — **not** Asimov's real motor settings.
G1/H1 gains are close to Unitree's published RL defaults.

### Canonical joint mapping (`robots.py`)

The policy always sees/commands 13 joints in **Asimov's** convention. Per robot, each joint gets a
raw name and a sign (axis direction compared in world frame at the zero pose):

| Canonical joint | G1 sign | H1 joint (sign) |
|---|---|---|
| left/right hip_pitch | +1 / −1 | same name (+1 / −1) |
| left/right hip_roll | +1 / +1 | same name (+1 / +1) |
| left/right hip_yaw | −1 / −1 | same name (−1 / −1) |
| left/right knee | +1 / −1 | same name (+1 / −1) |
| left/right ankle_pitch | +1 / −1 | `left/right_ankle_joint` (+1 / −1) |
| left/right ankle_roll | −1 / −1 | **none** — output ignored, observation = 0 |
| waist_yaw | +1 | `torso_joint` (+1) |

Verified kinematically: +0.2 rad on each canonical joint moves the foot the same direction on all three robots.
Asimov/G1 results were bit-identical before and after adding the mapping code (regression check `evals/05b_*`).

---

## 4. Environment, policy and reward

**Env:** `stand_env.py` (`AsimovStandEnv`, Gymnasium). 50 Hz policy, 200 Hz physics (4 substeps), 20 s episodes.

**Observation (49):** projected gravity in pelvis frame (3), pelvis angular vel ×0.25 (3), pelvis linear vel (3),
pelvis height − stand height (1), 13 joint offsets from stand pose (canonical, masked), 13 joint velocities ×0.05, last action (13).
**No body ID / body descriptor.**

**Action (13):** joint target = stand pose + sign × 0.25 rad × action, action ∈ [−1, 1] (±0.25 rad) **in effect for
all runs** (the ±2 configured for `recover` runs never applied — see §6.8). Clipped to joint range. Arms, neck, G1 waist roll/pitch, hands: held by PD.

**Termination:** pelvis < 0.645 × stand height, or tilt > ~53°. −50 reward on fall.

**Reward — `stand` (v1, v2):** alive 1 + upright exp(−tilt²/0.01) + height exp(−dz²/0.001) + 0.5·pose + 0.5·no-drift
− 0.05·Δaction² − 1e-4·jointvel² − 1e-5·torque².

**Reward — `recover` (v3 onwards):** encourages *stepping when pushed, settling when calm*:
* alive 1, upright exp(−tilt²/0.02), 0.5·height,
* `calm = exp(−v²/0.04)`: calm × (0.5·pose + 0.5),
* `3.0 × (1−calm) × Σ first_contact × clip(air_time − 0.15, −0.15, 0.3)` (reward real steps when moving),
* −0.5·foot slip, −1 if both feet in the air, −0.3·calm if a foot is lifted while calm,
* smoothness/velocity/torque penalties as above.

**Pushes:** random instant horizontal velocity kick to the whole robot, magnitude U(0.3,1)×push_speed, random direction.

**Body randomization (`--randomize`, runs 9–11), hidden from policy, new every episode:**
link masses & inertias ±15% (per link), floor/foot friction ±40%, motor kp ±15% and kd ±15% (per motor), torque limits ±15% (per motor).

**PPO (Stable-Baselines3 2.x, CPU):** 6 SubprocVecEnv, n_steps 1024, batch 2048, 5 epochs, lr 3e-4, γ 0.99, λ 0.95,
clip 0.2, MLP 256-128-64 ELU (separate π/V), VecNormalize obs+reward. When starting `recover` from a `stand` model the
action std was raised to ≥ e^−0.8 to re-open exploration.

---

## 5. Evaluation results

Protocol: `evaluate.py`, 10 episodes × 20 s per cell, fixed seeds (1000–1009), deterministic policy.
Cell = mean survival seconds / falls out of 10. `--vary 0.25` = ±25% mass/kp/torque, ±50% friction
(**beyond** the ±15% used in training). Raw tables: `evals/`.

> Caveat: 10 episodes per cell → differences of ±1–2 s at hard pushes are within noise.

### 5.1 Asimov-only phase (runs 1–3, on Asimov)

| Push | PD only | v1 | v2 | v3 |
|---|---|---|---|---|
| none | 2.4 s, 10 fell | 20.0, 0 | 20.0, 0 | 20.0, 0 |
| 0.6 m/s | 2.1, 10 | 18.4, 1 | 20.0, 0 | 20.0, 0 |
| 1.0 m/s | 1.7, 10 | 6.3, 10 | 14.0, 6 | **18.7, 2** |
| 1.4 m/s | 1.5, 10 | 3.2, 10 | 4.8, 10 | **10.4, 9** |
| 1.8 m/s | 1.5, 10 | 1.9, 10 | 3.6, 10 | 3.4, 10 |

These Asimov-only tables were printed to the console during the session (not saved as files); values copied here.

### 5.2 Cross-body summary — exact bodies (mean seconds / falls)

| Policy | Asimov none | Asimov 0.6 | Asimov 1.0 | G1 none | G1 0.6 | G1 1.0 | H1 none | H1 0.6 | H1 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| PD only | 2.4/10 | 2.1/10 | 1.7/10 | 1.3/10 | 1.3/10 | 1.2/10 | 1.3/10 | 1.3/10 | 1.4/10 |
| stand_v3 (Asimov) | 20/0 | 20/0 | **18.7/2** | 1.2/10 | 1.2/10 | 1.2/10 | – | – | – |
| g1_v1 | 20/0 | 20/0 | 11.6/8 | 20/0 | 20/0 | 9.9/9 | – | – | – |
| mixed_v1 | 20/0 | 20/0 | 14.6/6 | 20/0 | 20/0 | 11.7/7 | 1.4/10 | 1.4/10 | 1.3/10 |
| h1_v1 | 20/0 | 16.8/4 | 5.1/10 | 4.7/10 | 3.3/10 | 2.8/10 | 20/0 | 20/0 | 5.3/10 |
| mixed3_v1 | 20/0 | 18.4/1 | 12.7/6 | 20/0 | 18.4/1 | 13.7/7 | 20/0 | 15.3/5 | 6.3/9 |
| mixed3_v2 | 20/0 | 18.5/1 | 13.5/7 | 20/0 | 20/0 | 13.4/7 | 20/0 | 19.4/1 | 5.9/10 |
| **mixed3_v3** | 20/0 | **20/0** | **17.3/3** | 20/0 | 20/0 | **15.2/7** | 20/0 | 18.4/1 | 6.3/10 |
| h1_v2 | 20/0 | 17.3/2 | 10.1/9 | 4.2/10 | 4.1/10 | 2.8/10 | 20/0 | 18.4/1 | **13.4/7** |
| mixed3_v4 | 20/0 | 18.4/1 | 10.0/9 | 18.9/2 | 17.2/3 | 8.3/10 | 20/0 | **20/0** | 10.8/8 |
| hist_v1 | 20/0 | 18.5/1 | 10.9/8 | 20/0 | 18.6/2 | 11.4/9 | 20/0 | 15.7/4 | 7.6/8 |
| feel_v1 | 20/0 | 20/0 | 13.6/8 | 20/0 | 20/0 | 14.4/6 | 20/0 | 17.0/2 | 7.0/9 |
| teacher_v1 *(privileged)* | 20/0 | 18.5/1 | 13.5/6 | 20/0 | 20/0 | 13.8/7 | 20/0 | 18.4/1 | 9.4/9 |
| student_v1 | 20/0 | 18.5/1 | 13.3/7 | 20/0 | 19.5/1 | 11.8/8 | 20/0 | 18.4/1 | 11.3/9 |
| teacher_v2 *(privileged, ±0.5 rad)* | 20/0 | 20/0 | 16.3/3 | 18.1/1 | 18.1/1 | 14.9/6 | 20/0 | 20/0 | 17.0/2 |
| **student_v2 (±0.5 rad)** | 20/0 | **20/0** | 16.4/3 | 20/0 | 18.2/1 | **15.8/5** | 20/0 | **20/0** | **18.4/1** |

At 1.4 m/s every policy falls on every body; best values: Asimov 10.4 s (stand_v3), G1 7.9 s (mixed3_v1), H1 6.0 s (mixed3_v4).

### 5.3 Unseen body variation (±25%) — runs 9–11

| Policy | Asimov none | Asimov 0.6 | Asimov 1.0 | G1 none | G1 0.6 | G1 1.0 | H1 none | H1 0.6 | H1 1.0 |
|---|---|---|---|---|---|---|---|---|---|
| mixed3_v2 | 20/0 | 18.2/1 | 13.6/9 | 18.1/1 | 18.1/1 | 9.5/9 | 20/0 | 15.9/4 | 8.4/10 |
| **mixed3_v3** | 20/0 | 17.4/2 | **13.9/7** | **20/0** | **18.9/2** | 8.9/9 | 20/0 | 17.1/5 | 5.6/10 |
| h1_v2 | 20/0 | 18.2/1 | 9.3/10 | 3.4/10 | 3.1/10 | 2.7/10 | 20/0 | **19.4/1** | **10.8/9** |
| mixed3_v4 | 20/0 | 18.1/2 | 9.7/9 | 18.6/3 | 17.3/4 | 7.2/10 | 18.9/1 | 17.7/2 | 7.0/9 |
| hist_v1 | 20/0 | 18.2/1 | 10.9/8 | 17.2/2 | 16.0/5 | 6.9/10 | 20/0 | 15.4/6 | 6.7/10 |
| feel_v1 | 20/0 | 18.2/1 | 11.4/9 | 20/0 | 17.6/2 | 10.7/8 | 18.2/1 | 13.4/7 | 7.6/10 |
| teacher_v1 *(privileged)* | 20/0 | 18.2/1 | 14.3/6 | 18.6/1 | 17.9/2 | 8.7/9 | 20/0 | **19.5/1** | **10.4/9** |
| student_v1 | 20/0 | 18.2/1 | 14.3/6 | 20/0 | 20.0/0 | 10.8/8 | 20/0 | 16.1/4 | 10.3/10 |
| teacher_v2 *(privileged, ±0.5 rad)* | 20/0 | 20/0 | 14.5/7 | 19.1/1 | 20/0 | 9.8/9 | 20/0 | 20/0 | 15.0/7 |
| **student_v2 (±0.5 rad)** | 20/0 | **20/0** | **14.9/5** | 20/0 | 19.4/2 | **12.7/5** | 20/0 | 19.8/1 | **18.7/3** |

### 5.5 Run 12 — observation history (`hist_v1`)

Policy input = current frame + previous 4 frames (5 × 49 = 245). Warm start: first-layer weights for the
current frame copied from mixed3_v4, history weights zero, history normalization stats copied from the
current frame; verified identical actions to mixed3_v4 (max diff ~1e-6) on all three bodies before training.

Result after 10M balanced steps: **no overall gain**. Versus its parent mixed3_v4 it shifted performance
back toward Asimov/G1 (G1 1.0 m/s 8.3 → 11.4 s; G1 no-push falls 2 → 0) and lost H1 (0.6 m/s 0 → 4 falls,
1.0 m/s 10.8 → 7.6 s). mixed3_v3 is still better on Asimov and G1 at 1.0 m/s.
It does use the history: mean |first-layer weight| per frame (t, t−1…t−4) = 0.113, 0.029, 0.030, 0.029, 0.030
(policy) — history weights grew from 0 to ~25% of the current-frame weights.

### 5.6 Run 13 — muscle feel + 0.5 s history encoder (`feel_v1`)

Each frame adds 26 "feel" inputs: motor torque (×0.02/Nm) and tracking error (commanded − actual angle, ×5) for the
13 policy joints → 75 per frame. History = 13 frames at 2-step stride (0.5 s) → 975 inputs. A small conv encoder
(`feel_net.HistoryEncoder`: per-frame 75→32, temporal conv, → 32-d latent) feeds [current frame, latent] into the
same 256-128-64 MLPs. Warm start from mixed3_v3: old 49 columns copied, feel + latent columns zero; feel-feature
normalization from a 1,500-step pre-roll per body; verified identical actions (max diff < 1e-6).
Standing effort alone separates bodies (mean |torque feature| at rest: H1 0.135, Asimov 0.081, G1 0.053).

Result after 10M steps (~1,600 steps/s; the encoder's first version ran at 1,240/s and was made cheaper):
* vs mixed3_v3: **G1 better on unseen ±25% bodies** (1.0 m/s 8.9 → 10.7 s; 1.4 m/s 6.2 → 7.2 s), G1 exact about equal
  (fewer falls at 1.0 m/s: 7 → 6), **Asimov worse at 1.0 m/s** (17.3 → 13.6 s), **H1 about equal** (exact 1.0 m/s 6.3 → 7.0 s;
  varied 0.6 m/s worse 17.1 → 13.4 s).
* vs hist_v1: better on nearly every cell.
* Training-curve average across bodies led mixed3_v3 by 1–1.5 s at 0.7–0.8 m/s pushes, then tied from 0.9 m/s up.
**Verdict:** a modest, uneven change — not the breakthrough on the H1 / G1 trade-off. With 10 episodes per cell the
differences are mostly within noise.

### 5.7 Runs 14–15 — RMA teacher–student (`teacher_v1`, `student_v1`)

**Teacher** (`train.py --priv`): obs = 49 base + 8 privileged body facts (stand height, total mass, has-ankle-roll,
foot half-width, this episode's mass / friction / kp / torque scales). `feel_net.PrivEncoder` maps them to an 8-number
body code z; MLP input = [49 base, z]. Warm-started from mixed3_v3 with z columns zero (verified identical actions).
**Student** (`rma_student.py`): teacher frozen. A conv encoder over the 0.5 s feel history (13 × 75) predicts z;
action = teacher controller(base obs, ẑ). DAgger: the student drives; the teacher's true z is mixed in for a share of
steps that decays 1 → 0 over the first 20%. Loss = MSE(ẑ, z) + MSE(teacher action with ẑ, with z).
History normalization reused from feel_v1. **Privileged info is only a training label; never an input at run time.**

Results (1.0 m/s pushes, mean s / falls; full tables `evals/14_rma__*`):

| Body | mixed3_v3 | feel_v1 | teacher | **student** |
|---|---|---|---|---|
| Asimov exact | **17.3/3** | 13.6/8 | 13.5/6 | 13.3/7 |
| Asimov ±25% | 13.9/7 | 11.4/9 | **14.3/6** | **14.3/6** |
| G1 exact | **15.2/7** | 14.4/6 | 13.8/7 | 11.8/8 |
| G1 ±25% | 8.9/9 | 10.7/8 | 8.7/9 | **10.8/8** |
| H1 exact | 6.3/10 | 7.0/9 | 9.4/9 | **11.3/9** |
| H1 ±25% | 5.6/10 | 7.6/10 | **10.4/9** | 10.3/10 |
| *sum of the 6* | 67.2 | 64.7 | 69.5 | **71.8** |

* **The student ≈ the teacher.** Recognising the body from 0.5 s of feel works about as well as being told.
* **H1 finally improved without breaking G1:** H1 at 1.0 m/s went from ~6 s (mixed3_v3) to ~10–11 s, while G1 and the
  varied bodies held or improved. Highest 6-cell total so far.
* **Exact Asimov and G1 at 1.0 m/s are worse than mixed3_v3** (17.3 → 13.3, 15.2 → 11.8). Every 3-body run after
  mixed3_v3 shows the same Asimov drop, so part of mixed3_v3's Asimov score may be luck (10 episodes/cell).
* **Even the teacher (perfect body knowledge) only modestly beats mixed3_v3 overall** → recognition is no longer the
  main bottleneck; what the legs can physically do is (all runs are capped at ±0.25 rad corrections, §6 bug note).

### 5.8 Runs 16–17 — real ±0.5 rad leg range (`teacher_v2`, `student_v2`)

**Why:** teacher_v1's raw outputs were at the ±0.25 rad cap on almost every step (measured over 1,500 steps per body:
any joint capped ~100% of steps; e.g. G1 right ankle roll 97%, right knee 91%; H1 right knee 88%; Asimov right hip yaw
90%). The policy kept asking for bigger corrections than allowed.
**How:** resume teacher_v1 with `--action-limit 2.0 --action-limit-start 1.0` — the env clip widens linearly from
±0.25 to ±0.5 rad over the first half (`ActionLimitCurriculum`), because removing the cap at once would change almost
every output abruptly. Then re-train the student against teacher_v2 (student uses the teacher's range).

**Training curves (mean episode s, all bodies)** — teacher_v1 → teacher_v2: 1.0 m/s 11.4 → 16.1; 1.2 m/s 9.2 → 14.7.

**Evaluation at 1.0 m/s** (mean s / falls; full tables `evals/16_widerange__*`):

| Body | mixed3_v3 | student_v1 | teacher_v2 | **student_v2** |
|---|---|---|---|---|
| Asimov exact | 17.3/3 | 13.3/7 | 16.3/3 | 16.4/3 |
| Asimov ±25% | 13.9/7 | 14.3/6 | 14.5/7 | **14.9/5** |
| G1 exact | 15.2/7 | 11.8/8 | 14.9/6 | **15.8/5** |
| G1 ±25% | 8.9/9 | 10.8/8 | 9.8/9 | **12.7/5** |
| H1 exact | 6.3/10 | 11.3/9 | 17.0/2 | **18.4/1** |
| H1 ±25% | 5.6/10 | 10.3/10 | 15.0/7 | **18.7/3** |
| *sum* | 67.2 | 71.8 | 88.5 | **96.9** |

At **1.4 m/s** (sum of the same 6 cells): mixed3_v3 29.7, student_v1 31.6, teacher_v2 **59.1**, student_v2 54.8 —
robots now sometimes survive 1.4 m/s (e.g. Asimov 2/10, H1 3/10 for teacher_v2), which no earlier policy did.

* **Biggest single improvement of the project** — the leg-range cap (bug) was the main bottleneck.
* **The H1 went from the weakest to the strongest body** at 1.0 m/s (6.3 s → 18.4 s, 1 fall in 10).
* **The student matches or beats its teacher** while never seeing body info.
* **The body trade-off is largely gone**: student_v2 ≥ mixed3_v3 on 5 of 6 cells at 1.0 m/s; the 6th (Asimov exact,
  16.4 vs 17.3) is within noise.

### 5.9 Reliable evaluation — 50 episodes per cell, paired seeds (`eval_stats.py`)

10 episodes per cell was too noisy to trust differences of a few seconds. `eval_stats.py` runs every policy on the
**same 50 seeds** (same start, pushes and body variation), reports mean survival ± 95% CI, falls with a 95% Wilson
interval, and the **paired** difference vs a baseline (called "better"/"worse" only if its 95% CI excludes 0).
Push probability 0.015/step, seeds 5000–5049 (disjoint from evaluate.py's 1000–1009). 3,600 episodes, ~15 min.
Reports: `evals/stats/report_*.txt`; per-episode CSVs alongside.

**Mean survival (s), 50 episodes — baseline mixed3_v3; ▲ = clearly better, ▼ = clearly worse, · = no clear difference**

| Body | Push | mixed3_v3 | student_v1 | teacher_v2 | **student_v2** |
|---|---|---|---|---|---|
| Asimov | 1.0 | 14.8 | 13.5 · | 17.1 ▲ | **16.9 ▲** |
| Asimov | 1.4 | 6.3 | 6.3 · | 8.9 ▲ | **9.0 ▲** |
| Asimov ±25% | 1.0 | 15.0 | 13.6 · | 15.1 · | 15.7 · |
| Asimov ±25% | 1.4 | 6.3 | 5.6 · | 8.4 ▲ | **9.3 ▲** |
| G1 | 1.0 | 13.2 | 15.9 ▲ | 15.1 · | **16.0 ▲** |
| G1 | 1.4 | 5.8 | 5.9 · | 8.9 ▲ | **9.8 ▲** |
| G1 ±25% | 0.6 | 17.9 | 16.2 · | 15.9 · | 16.6 · (17 vs 8 falls) |
| G1 ±25% | 1.0 | 9.6 | 10.1 · | 11.8 · | **12.2 ▲** |
| G1 ±25% | 1.4 | 4.6 | 4.8 · | 6.9 ▲ | **7.3 ▲** |
| H1 | 0.6 | 16.7 | 18.2 · | 20.0 ▲ | **20.0 ▲** (0/50 falls) |
| H1 | 1.0 | 8.1 | 11.3 ▲ | 17.9 ▲ | **18.0 ▲** (+9.9 s) |
| H1 | 1.4 | 4.3 | 5.0 · | **13.0 ▲** | 11.4 ▲ |
| H1 ±25% | 0.6 | 13.8 | 17.1 ▲ | 19.4 ▲ | **19.4 ▲** |
| H1 ±25% | 1.0 | 7.6 | 9.4 · | 15.6 ▲ | **17.8 ▲** (+10.2 s) |
| H1 ±25% | 1.4 | 3.9 | 4.7 · | 9.2 ▲ | **9.9 ▲** |

(Asimov / Asimov ±25% / G1 at 0.6 m/s: all policies 19.2–20.0 s, no clear differences.)

* **student_v2 > mixed3_v3 is real:** clearly better at 1.4 m/s on 6/6 configs and at 1.0 m/s on 5/6 (6th a tie).
* **Earlier 10-episode numbers over-stated mixed3_v3 on Asimov** (17.3 s → 14.8 s with 50 episodes). The "Asimov got
  worse after mixed3_v3" observation (§6) was mostly noise.
* **student_v1 vs mixed3_v3:** mostly no clear difference except H1 — RMA without the wider range helped H1 only.
* **student_v2 ≈ teacher_v2** everywhere (one exception: H1 1.4 m/s, teacher 13.0 vs student 11.4).
* **Watch item:** G1 ±25% at 0.6 m/s — every newer policy has more falls than mixed3_v3 (student_v2 17/50 vs 8/50);
  survival difference not significant yet.
* **Still hard:** at 1.4 m/s the best policy still falls 66–92% of the time.

### 5.10 Runs 18–19 — harder pushes, 1.0 → 1.6 m/s (`teacher_v3`, `student_v3`)

**Before:** measured where teacher_v2's ±0.5 rad cap still binds *before* the joint's own limit: knees on Asimov/G1 are
now mostly free; still capped: hip yaw (Asimov 65–82%, G1 69–84% of steps), G1 waist 50%, H1 knees ~65%.
Kept ±0.5 rad to change one variable at a time.
**Run:** resume teacher_v2 with pushes ramping 1.0 → 1.6 m/s (previous max 1.2), 8M steps; student re-trained against it
with the same push range. Training curve at 1.6 m/s: teacher_v3 ~11–12 s.

**50-episode paired evaluation vs student_v2** (mean s; ▲ clearly better, · no clear difference; nothing clearly worse;
reports `evals/stats/report_v3_*.txt`):

| Body | 0.6 | 1.0 | 1.4 | 1.6 |
|---|---|---|---|---|
| Asimov | 20.0 → 19.7 · | 16.9 → 17.8 · | 9.0 → 9.4 · | 6.6 → 6.7 · |
| Asimov ±25% | 19.8 → 19.5 · | 15.7 → 16.4 · | 9.3 → 9.2 · | 6.2 → 5.8 · |
| G1 | 19.6 → 20.0 · | 16.0 → **18.8 ▲** | 9.8 → **13.9 ▲** | 7.3 → **9.8 ▲** |
| G1 ±25% | 16.6 → 18.5 · (falls 17 → 7) | 12.2 → **15.5 ▲** | 7.3 → **9.6 ▲** | 5.8 → 7.2 · |
| H1 | 20.0 → 20.0 · | 18.0 → **19.7 ▲** | 11.4 → 13.2 · | 8.7 → 10.4 · |
| H1 ±25% | 19.4 → 19.7 · | 17.8 → 17.8 · | 9.9 → **12.2 ▲** | 8.0 → 8.2 · |

(student_v2 → student_v3.) teacher_v3 ≈ student_v3 throughout.

* **Harder-push training helped G1 and H1 clearly, Asimov not at all** — likely because Asimov's hip yaw is still at
  the cap, and/or its lighter/shorter body has less room to recover.
* **No regression at light pushes**; the varied-G1 watch item from §5.9 improved (falls 17 → 7 of 50).
* Robots now survive 1.4 m/s in ~30–40% of episodes on G1/H1 (was ~10–15%).

### 5.11 Runs 20–21 — wider hip yaw + knees (`teacher_v4`, `student_v4`) — negative result

**Hypothesis:** Asimov didn't gain from harder pushes because hip yaw (and H1 knees) still hit the ±0.5 rad cap
(65–84% of steps). **Change:** new per-joint limits (`--joint-limit hip_yaw=3.0 --joint-limit knee=3.0`,
`stand_env.limit_vector`): those joints ramp ±0.5 → ±0.75 rad over the first half; all others stay ±0.5 rad.
Verified the start is identical to teacher_v3 (global cap 2.0 until the ramp starts). Training-curve averages were
slightly ahead of teacher_v3 (~+0.5 s at 1.3–1.5 m/s).

**50-episode paired evaluation, student_v4 vs student_v3** (reports `evals/stats/report_v4_*.txt`):

| Body | 0.6 | 1.0 | 1.4 | 1.6 |
|---|---|---|---|---|
| Asimov | 19.7 → 20.0 · | 17.8 → 17.7 · | 9.4 → 11.0 · (+1.7) | 6.7 → 7.8 · (+1.2) |
| Asimov ±25% | 19.5 → 19.8 · | 16.4 → 14.8 · | 9.2 → 9.2 · | 5.8 → 6.5 · |
| G1 | 20.0 → 18.7 **▼** | 18.8 → 16.8 **▼** | 13.9 → 12.6 · | 9.8 → 9.6 · |
| G1 ±25% | 18.5 → 17.4 · | 15.5 → 13.9 · | 9.6 → 7.6 · | 7.2 → 6.3 · |
| H1 | 20.0 → 19.9 · | 19.7 → 19.0 · | 13.2 → 13.9 · | 10.4 → 11.5 · |
| H1 ±25% | 19.7 → 19.2 · | 17.8 → 16.2 · | 12.2 → 11.1 · | 8.2 → 9.0 · |

(▼ clearly worse; · no clear difference. teacher_v4 shows the same pattern, incl. clearly worse on G1 1.0 m/s,
Asimov ±25% 1.0 m/s and H1 1.0 m/s.)

* **No overall gain; G1 got clearly worse** at 0.6 and 1.0 m/s, and most varied-body cells trend down.
* **Asimov:** only a non-significant upward trend at 1.4–1.6 m/s (+1.2 to +1.7 s).
* **Lesson:** "the policy pushes against the cap" was a great signal at ±0.25 rad, but at ±0.5 rad it no longer means
  the cap is the bottleneck — PPO policies tend to saturate outputs (bang-bang) whatever the range. Extra range on hip
  yaw/knees mostly added ways to over-correct. **student_v3 remains the best policy.**

### 5.12 Fall study — how does the best policy (student_v3) fall? (`fall_study.py`)

60 episodes per robot, pushes up to 1.4 m/s (prob 0.015/step), ~1,500 pushes total. For each push: direction in the
robot's own frame and whether it fell within 2 s; for each fall: time from the last push, foot lift-offs, tipping
direction, what ended the episode, and which motors were at their torque limit. `stand_env` now logs pushes
(`push_log`, no effect on training). Output: `evals/falls/student_v3_push1.4.txt`, GIF of 4 Asimov falls:
`evals/falls/asimov_falls_student_v3.gif`.

| | Asimov | G1 | H1 |
|---|---|---|---|
| Episodes ending in a fall | 50/60 | 38/60 | 42/60 |
| Worst push direction (fall rate within 2 s) | **from behind 43%** (others 20–28%) | from the front 29% | from the sides 26–28% |
| Time push → fall (median) | 0.59 s | 0.56 s | 0.80 s |
| Took 2+ steps before falling | 86% | 84% | 86% |
| Ended by pelvis sinking (vs tilting) | **48 / 50** | 24 / 38 | 34 / 42 |
| Motors at torque limit during the fall | **hip roll 26–33%, knee 31%, hip pitch 18%** (4× normal) | ≤3% | ankle pitch 12% |
| Typical pattern | pushed from behind/right → topples right, twists ~50° | pushed forward → falls backward (over-correction) | pushed sideways → falls to the other side |

**What it means for Asimov:** it *does* step (avg 5.8 lift-offs before falling) — it doesn't fall for lack of
stepping. It falls by **sinking into a lunge / split** while stepping (GIF), because its **hip-roll and knee motors hit
their 45 Nm torque limit** during the recovery. The G1 (up to 139 Nm) and H1 (200–300 Nm hips/knees) almost never max
out their motors. So Asimov's hard-push weakness is mainly **motor strength relative to its body**, not range of motion
(explains why widening hip yaw/knees didn't help, §5.11). The repo gives no motor specs beyond these MJCF limits,
so they're treated as real.

**Ideas this points to:** (a) a torque-aware reward — penalize running motors at their limit and reward keeping the
pelvis up while stepping, so the policy learns shorter, quicker, less load-heavy steps; (b) a less crouched stand pose
for Asimov (straighter knees need less torque); (c) more Asimov share in the body mix; (d) push-from-behind cases.

### 5.13 Runs 22–23 — torque-aware reward (`teacher_v5`, `student_v5`, `--task recover2`)

**Why:** fall study (§5.12): Asimov sinks into a lunge as its 45 Nm hip-roll/knee motors max out.
**Reward additions** (`stand_env._torque_aware_terms`): (1) effort penalty Σ clip((|τ|/τmax − 0.8)/0.2, 0, 1)² (each
motor above 80% of its — possibly randomized — limit costs up to −1); (2) when disturbed, +0.5·exp(−dz²/0.002) for
staying near stand height and −5·(sink below −6 cm). Sanity check on student_v3 rollouts: effort penalty ≈ 0.53/step
on Asimov vs ≈ 0.015 on G1/H1 — it targets Asimov. Started from teacher_v3; ±0.5 rad; pushes 1.0→1.6 m/s.
Student imitation loss ended ~0.24 (student_v3: ~0.15).

**50-episode paired evaluation, student_v5 vs student_v3** (▲ better, ▼ worse, · no clear difference;
`evals/stats/report_v5_*.txt`):

| Body | 0.6 | 1.0 | 1.4 | 1.6 |
|---|---|---|---|---|
| Asimov | · | · (18.0) | **▲ +2.5 s (11.9)** | **▲ +1.7 s (8.3)** |
| Asimov ±25% | · | · | · (+0.5) | · (+1.2) |
| G1 | · | **▼ −2.0 s** | · (−1.4) | · (−1.1) |
| G1 ±25% | · | · | · (−1.1) | · (−1.3) |
| H1 | · | **▼ −2.9 s** | · (−1.5) | · |
| H1 ±25% | · | **▼ −2.8 s** | · (−1.4) | · (+0.9) |

**Fall study, student_v3 → student_v5** (`evals/falls/student_v5_push1.4.txt`, same seeds): Asimov falls 50 → 43 / 60,
falls after pushes from behind 43% → 27%, twist while falling 52° → 30°; but its motors still max out about as often
*when* it falls (knee ~30%, hip roll ~29%). G1 falls 38 → 47 / 60 (now all by sinking; right-side pushes 16% → 36%).
H1 42 → 45.

* **Asimov improved** — first change that clearly helps Asimov at 1.4–1.6 m/s. It seems to avoid the overloaded
  situations rather than recover with less effort.
* **G1 and H1 got clearly worse at 1.0 m/s** — likely the "stay tall while stepping" term (applies to all bodies),
  which may force a stiffer recovery that doesn't suit them; the effort penalty barely touches them.
* **Verdict:** another body trade-off. **student_v3 remains the best all-rounder**; **student_v5 is the best Asimov
  policy** at hard pushes. Next test: keep only the effort penalty (drop the stay-tall term), or weight it per body.

### 5.14 Run 24 — self-sense (`selfsense_v1`)

**Question:** is the student's 0.5 s memory really recognising the body? Probe of student_v3 (`selfsense_probe.py`,
75 randomized episodes): **which-robot accuracy 100%** after 0.5 s, but it reveals little of the *within-robot*
details — R² mass 0.46–0.82, friction 0.17–0.22, motor stiffness 0.15–0.32, motor strength 0.02–0.12. Risk: with
only 3 robots it may be a 3-way lookup.
**Change (`rma_student.py --history 25 --stride 2 --aux-weight 1.0`):** 1 s of feel history (1,875 inputs) and a
second head that estimates the 8 body facts directly (teacher-normalized MSE), 6M steps, same teacher (teacher_v3).
The self-sense is still a separate network feeding the same controller; not a mixture of experts.

**Probe (student_v3 → selfsense_v1; R², asimov / g1 / h1, 1 = fully):**

| | student_v3 | **selfsense_v1** |
|---|---|---|
| body-code error after 0.5 s | 47% | 44% |
| which robot | 100% | 100% |
| mass | 0.82 / 0.52 / 0.46 | 0.84 / 0.58 / 0.52 |
| friction | 0.22 / 0.17 / 0.20 | 0.22 / **0.40 / 0.43** |
| motor stiffness | 0.32 / 0.21 / 0.15 | **0.38 / 0.37 / 0.36** |
| motor strength | 0.12 / 0.09 / 0.02 | **0.20 / 0.22** / 0.07 |

**50-episode paired evaluation vs student_v3** (`evals/stats/report_ss1_*`): **no clear difference** in 23 of 24
cells; one clearly worse (H1 1.0 m/s, −1.4 s); small non-significant ups at 1.6 m/s on G1/H1 (+0.7 to +1.4 s).

* **Self-sense improved** — it now senses friction and motor stiffness/strength 2–3× better (G1/H1).
* **Balance did not change** — consistent with §5.7/§5.8 (student ≈ teacher): the controller, not recognition, sets
  the performance ceiling right now. Better self-sense should matter more for **new, unseen bodies** — untested yet.
* Still not proven that it isn't a "3-robot lookup": needs a **hold-out robot** test (e.g. H1-2 / G1-23dof from
  unitree_mujoco, or a scaled Asimov).

### 5.15 Quiet-stance quality and runs 25–26 — posture rewards (`teacher_v6`, `student_v6`)

**Stance check** (`stance_quality.py`, 10 × 18 s, no pushes) of student_v3: stable (0 falls, ~1° lean, no jitter,
8–13% motor load) but **not proper**: feet spread 2–2.5× the start width (Asimov 22→47 cm, G1 24→62, H1 41→63), legs
and feet twisted ~25–30° (both hip yaws same way; waist up to 29°), one foot 5–17 cm ahead, uneven knees; H1 drifts
9 cm and turns 11° in 18 s. Cause: constant pushes since run 16 rewarded a braced "boxer" stance; the calm
"return to pose" term was weak.

**recover3:** when calm, bonuses for normal stance width (±5 cm), feet side by side, feet pointing forward (±9°),
untwisted hips/waist, staying on the spot (±10 cm); plus `--quiet-frac 0.3` (30% of episodes push-free). Quiet-episode
draws only happen when enabled, so evaluation seeds are unchanged (verified: identical student_v3 numbers).

**Stance, student_v3 → student_v6:** feet side by side ✅ (Asimov 4.9→0.3 cm, H1 17.2→0.5 cm); drift ✅ (H1 9.0→1.1 cm,
turn 11→2°); width partly (Asimov 47→35 cm; G1 62→54; H1 63→59); **twist / toe-out unchanged (~25–30°)**.
Why twist didn't move: the twist and feet-forward bonuses were too tight (≈0 at 28° off → no learning signal).

**Push recovery (50-episode paired, vs student_v3): clearly worse in 21/24 cells** — e.g. at 1.0 m/s Asimov
17.8→12.9 s, G1 18.8→15.1 s, H1 19.7→12.6 s. teacher_v6 dropped equally (it's the reward, not distillation).
Likely cause: right after a recovery the robot slows down, counts as "calm", and is immediately penalized for
staggered/wide feet → it learned that stepping to recover is punished. **Not adopted; student_v3 stays best.**

**Next (recover4):** gradual penalties for twist/toe-out/width (always a gradient) and a **grace period** — posture
terms off for 1 s after any push, ramping in over the next 1 s; restart from teacher_v3.

### 5.16 Runs 27–28 — posture v2 (`recover4`) — reward hacking

**Change vs recover3:** gradual penalties for hip/waist twist (−0.5/rad), toe-out (−0.5/rad) and stance width/stagger
(−3/m), always non-zero (≈ −1.7 to −2.4 per calm step at student_v3's stance), plus a grace period: posture terms off
for 1 s after a push, ramping in over the next 1 s. Restarted from teacher_v3.

**Stance (student_v7 vs student_v3, `evals/stance/v3_vs_v7.txt`):**
* **Asimov:** genuinely better — width +25 → +13 cm, stagger 4.0 → 2.0 cm, toe-out 29 → 22°, twist 22 → 18°, still.
* **G1 / H1: reward hacking.** They never settle: G1 98 foot lift-offs / 10 s, turns ~860° in 18 s; H1 drifts ~4 m,
  joint speed ~1.6 rad/s (v3: 0.02–0.05). Posture terms only apply when *calm* (pelvis speed < ~0.3 m/s), so
  constantly marching / spinning keeps them "not calm" and avoids the penalties.

**Push recovery (50-episode paired vs student_v3):** clearly worse in 17/24 cells (e.g. H1 1.0 m/s 19.7 → 12.2 s,
G1 1.4 m/s 14.0 → 7.8 s). **Not adopted; student_v3 stays best.**

**Lessons:** (1) never gate a penalty on a state the policy can choose to avoid (here "calm" = slow) — gate posture on
*time since the last push* instead, and penalize moving when nothing has pushed it; (2) posture terms heavy enough to
change the stance (~2/step) also cost push recovery — the two goals compete under one reward.

### 5.17 Runs 29–30 — posture v3 (`recover5`): loophole closed, same trade-off

**Change:** posture terms gated by *time since the last push* (off 1 s, ramp 1 s; on in push-free stretches) instead of
"calm"; stand-still penalty when settled (2·|pelvis speed| + 0.5·|yaw rate| + 0.5 if a foot is up); posture penalties at
half strength. Verified beforehand that student_v7's marching now scores −0.06/step vs 2.14 for a still stance.

**Stance (student_v3 → student_v8, `evals/stance/v3_vs_v8.txt`):**
* **Stillness ✅ (no hacking):** H1 drift 9.0 → 0.6 cm, turn 11 → 0.5°, sway 2.8 → 0.1 cm; Asimov perfectly still;
  G1 slightly worse (drift 3.6 cm, turn 6.7°).
* **Width partly:** Asimov +25 → +15 cm, H1 +21 → +14 cm, G1 +34 → +31 cm. Stagger: G1 6.4 → 2.2, H1 19 → 8 cm.
* **Twist / toe-out unchanged** (~23–30°) — no posture version (v1–v3) has moved it.

**Push recovery (50-episode paired vs student_v3): clearly worse in 20/24 cells** — e.g. 1.0 m/s: Asimov −2.4 s,
G1 −5.7 s, H1 −6.4 s; varied G1 even at 0.6 m/s (−5.5 s). **Not adopted.**

**Conclusion after three posture attempts (v1–v3):** inside one reward, every posture term strong enough to change the
stance costs 2–7 s of push recovery, and the ~28° twist never moves (the braced, twisted stance is likely part of how
these policies recover). Next: decouple the two — keep student_v3 for recovery and add a **separate settle behaviour**
that returns to a proper stance once ~1 s passes without a push.

### 5.18 Runs 31–32 — strong untwist rewards (`recover6`): the twist finally moves

**Change (on top of recover5):** for hip yaw + waist yaw twist τ (rad, summed) and toe-out φ (rad, both feet):
`gate · (1.0·exp(−τ²/0.5) − 0.75·τ + 0.5·exp(−φ²/0.5) − 0.5·φ)`, gate = 0.25 during recovery → 1.0 once settled.
Wide bonuses still reward partial correction at ~30°; the linear penalties always pull toward square. A 2× stronger
version was rejected because it made total reward negative while twisted (risk: learning to fall to end penalties).
Started from teacher_v8 (action std had narrowed to 0.27).

**Stance (student_v3 → v8 → v9, `evals/stance/v3_v8_v9.txt`, snapshots `evals/stance/v3_vs_v9.png`):**

| | Asimov | G1 | H1 |
|---|---|---|---|
| feet wider than start | +25 → +15 → **+13 cm** | +34 → +31 → +29 cm | +21 → +14 → **+4 cm** |
| hip/waist twist | 22 → 23 → **12°** | 29 → 29 → 29° | 25 → 26 → **20°** |
| feet turned | 29 → 30 → **15°** | 31 → 30 → 30° | 24 → 24 → **16°** |
| drift over 18 s | 1.7 → 0.0 → 0.1 cm | 0.8 → 3.6 → 1.4 cm | 9.0 → 0.6 → 1.9 cm |

**Push recovery (50-episode paired vs student_v3): clearly worse in 21/24 cells**, larger than v8 (e.g. 1.0 m/s:
Asimov −4.6 s, G1 −6.5 s, H1 −8.8 s).

* **First version that fixes the twist** (Asimov roughly halved, H1 −20 to −35%) and gives the H1 a near-normal width.
* **G1 didn't move** — its twist includes the waist and seems most tied to its balance.
* **The trade-off is now very clear:** the more square/untwisted the stance, the worse the push recovery. The wide,
  twisted stance is part of how these policies recover. One policy can't currently do both.
* **We now have both behaviours:** student_v3 (best recovery) and student_v9 (best quiet stance). Both use the same
  inputs (13 × 2 feel history), so they can be combined with a **mode switch** — no new training needed.

### 5.19 Mode switch — best of both (`switch_policy.py`, `runs/switch_v1..v3`)

Posture runs 25–32 showed one policy can't have both a proper quiet stance and strong push recovery. But student_v3
(best recovery) and student_v9 (best quiet stance) use identical inputs, so `switch_policy.py` runs both every step:
**RECOVER** (student_v3) whenever pelvis speed > `lin_thresh`, roll/pitch rate > `ang_thresh` or tilt > `tilt_thresh`;
after `calm_s` = 1 s without that, blend linearly to **STAND** (student_v9) over `blend_s`. Thresholds from measured
sensor ranges (quiet standing ≤ 0.04 m/s, ≤ 0.09 rad/s, ≤ 1.5°; just after a push ~0.4 m/s). `policy.load_policy`
loads `"type": "switch"` run folders, so evaluate/eval_stats/play/stance_quality work unchanged.

| setting | lin / ang / tilt / blend | quiet stance (width, twist) | push recovery vs student_v3 |
|---|---|---|---|
| switch_v1 | 0.12 m/s / 0.4 rad/s / 4° / 0.5 s | flip-flops: v9 steps the feet in → trips detector → v3 widens again (H1 drifts 29 cm) | 24/24 no clear difference |
| switch_v2 | 0.25 / 0.8 / 6° / 1.0 s | better (H1 +10 cm, drift 11 cm) | – |
| **switch_v3** | **0.35 / 1.2 / 8° / 1.0 s** | **Asimov +19 cm, twist 11°, toe 15°; H1 +5 cm, twist 20°, drift 1.7 cm; G1 +37 cm, 29°** | **23/24 no clear difference** (H1 1.0 m/s −1.4 s) |

(student_v9 alone: Asimov +13 cm / 12°, H1 +4 cm / 20°, G1 +29 cm / 29°; student_v3: Asimov +25 / 22°, H1 +21 / 25°,
G1 +34 / 29°.) Reports: `evals/stance/v3_v9_switch.txt`, `evals/stats/report_switch_*`, `report_switch3_*`.

* **First approach that improves the stance without costing push recovery** — decoupling the two goals worked.
* **G1 still wide/twisted** — student_v9 never fixed it either; needs its own fix.
* Caveat: detection uses pelvis speed, which a real robot must estimate (IMU + leg odometry).

### 5.20 Stand-only policy round 1 (`stand_teacher_v1`, `stand_student_v1`) and `switch_v4`

In the switch the STAND policy never has to handle big shoves (student_v3 does), so it can be trained for posture
only. **G1 diagnosis:** its twist (hips ~28° one way, waist ~29° the other) is the policy's choice — joints track their
commands, no self-collision (an earlier "jam" reading was a double-applied sign in my diagnostic).
**Training:** from teacher_v9, `recover6`, bodies **4× G1 / 1× Asimov / 1× H1**, 70% push-free, light pushes
(0.3→0.6 m/s), exploration re-opened (`--min-std 0.45`), 6M steps; student 3M.
Teacher stance (summed twist / toe-out): Asimov 36→**4°** / 26→**3°**; G1 84→58° / 63→32°; H1 60→53° / 34→27°.

**switch_v4** = switch_v3 with STAND = stand_student_v1 (quiet stance, `evals/stance/switch3_vs_switch4.txt`):

| | Asimov | G1 | H1 |
|---|---|---|---|
| twist | 11 → **2°** | 29 → **19°** | 20 → 18° |
| feet turned | 15 → **2°** | 31 → **15°** | 16 → 14° |
| wider than start | +19 → **+9 cm** | +37 → **+26 cm** | +5 → +10 cm |
| drift / turn (18 s) | 1.5 cm / 2° | 2.3 → **13 cm / 39°** ✗ | 1.7 → 3.3 cm / 2.5° |

**Push recovery (50-episode paired vs student_v3, `report_switch4_*`):** no clear difference in **23/24** cells
(G1 1.0 m/s −1.7 s). Viewer session: 11 full episodes, 0 falls on the three robots.
**User observation:** Asimov looks good; G1 and H1 still visibly twisted.

**Round 2 (planned, started then stopped at 2.3M/10M steps, discarded):** continue from stand_teacher_v1 with bodies
3× G1 / 2× H1 / 1× Asimov, turning penalty ×3 (`--yaw-still 1.5`), 10M steps → stand_student_v2 → switch_v5.

### 5.21 Stand policy rounds 2–3 and `switch_v6`

**Round 2 (not adopted):** from stand_teacher_v1, 3 G1 / 2 H1 / 1 Asimov, turning penalty ×3, 10M steps. Teacher
improved G1 (summed twist 57→35°, toes 32→12°) but not H1; the **student failed to copy it** (5.5 s mean episode at the
end of training) → switch_v5 stance worse (G1/H1 drift 35–39 cm); pushes still 23/24 equal.
**Diagnosis:** stand teachers are fragile on their own (light pushes: v1 ~9 s on G1/H1, v2 ~5 s) — mostly-calm training
made them posture-good but balance-weak; and the student only practised with pushes (never calm/twisted starts).

**Speed-ups:** `g1fast` (arm/hand collisions off, 14 finger joints welded, same mass: G1 env +59%, behaviour equal within
noise on stance and pushes) and 8 envs → ~4,000 steps/s (+33%). Train on g1fast, evaluate on normal g1.
**Round 3:** from stand_teacher_v1, 8 envs (3 g1fast / 3 H1 / 2 Asimov), 60% push-free, **50% twisted starts**
(`--bad-start`: both hip yaws ±0.2–0.55 rad, waist yaw, wider hip roll, one foot ahead; reference = proper stance),
8M steps. Student: `--beta-frac 0.5`, 50% calm, 50% twisted starts, 4M steps → copying fixed (17.7 s mean episode,
imitation loss 0.033 vs 0.06).

**switch_v6** (student_v3 recover + stand_student_v3), quiet stance vs switch_v4 (`evals/stance/switch4_vs_switch6.txt`):

| target | Asimov | G1 | H1 |
|---|---|---|---|
| twist < 8° | 2 → **1°** ✅ | 19 → 13° | 18 → 10° |
| feet turned < 8° | **2°** ✅ | 15 → **5°** ✅ | 14 → 13° ✗ |
| wider < +10 cm | +9 → **+5** ✅ | +26 → +26 ✗ | +10 → **+2** ✅ |
| turning still < 5° | **0°** ✅ | 39 → 8° | 2.5 → **3.7°** ✅ |

**Push recovery:** 23/24 no clear difference vs student_v3 (H1 1.0 m/s −1.6 s). **New best.**

### 5.22 Stand policy round 4 (`stand_teacher_v4`, `stand_student_v4`) and `switch_v7`

Aim: the last posture gaps after switch_v6 — G1 too wide (+26 cm) and H1 toe-out (13°).
**Changes:** resume from stand_teacher_v3, same 8 envs (3 g1fast / 3 H1 / 2 Asimov), stance-width weight ×3
(`--w-width 3.0`), feet-forward weight ×2 (`--w-toe 2.0`), extra-wide bad starts up to 0.4 rad hip roll
(`--bad-wide-max 0.4`, was ~0.25), 8M steps. Rewards stayed positive on all bodies (+4 to +7/step). Student as round 3
(4M steps) — copied a little less well than round 3 (14.1 s mean episode, imitation loss 0.053 vs 17.7 s / 0.033).

**switch_v7** (student_v3 recover + stand_student_v4), quiet stance vs switch_v6 (`evals/stance/switch6_vs_switch7.txt`):

| target | Asimov | G1 | H1 |
|---|---|---|---|
| twist < 8° | 1 → **2°** ✅ | 13 → 12° ✗ | 10 → **2°** ✅ |
| feet turned < 8° | **2°** ✅ | 5 → **4°** ✅ | 13 → **2°** ✅ |
| wider < +10 cm | +5 → **+3** ✅ | +26 → +17 ✗ | **+2** ✅ |
| turning still < 5° | 0 → **3.7°** ✅ | 8 → 14.9° ✗ | 3.7 → **2.5°** ✅ |

**H1 now meets every target** (also far stiller: sway 0.95 → 0.16 cm). Asimov still meets all. **G1 is the only robot
left:** narrower but still +17 cm wide, still 12° twisted, and it turns *more* while standing (8 → 15°), with more sway
(0.9 → 2.0 cm) and foot sliding (0.9 → 1.4 cm/s).
**Push recovery:** 23/24 no clear difference vs student_v3 (Asimov ±25% at 1.0 m/s −2.4 s, worse); mean difference
−0.49 s vs −0.23 s for switch_v6 — both within noise. Briefly adopted on the numbers (9/12 posture targets vs 7/12),
then **rejected after watching it in the viewer (2026-11-30) — switch_v6 stays best; do not build on switch_v7 /
stand_student_v4.**
**Next:** a G1-focused round (G1 turning/sliding while standing, width, twist) — e.g. more G1 envs and a stronger
turning-while-still penalty; then the unseen-robot hold-out test.

### 5.23 Stand policy round 5 (`stand_teacher_v5`, `stand_student_v5`) and `switch_v8` — not adopted

Aim: the G1 (width +17 cm, twist 12°, turning 15° in 18 s). **Changes vs round 4:** 4 of 8 envs are G1
(`g1fast,h1,asimov,g1fast,h1,g1fast,g1fast,asimov`), turning-while-still penalty ×3 (`--yaw-still 1.5`), rest equal;
8M + 4M steps (`scripts/round5_chain.sh`). The teacher ended *less* stable than round 4 (14.2 s vs 16.7 s mean episode);
the student copied it well (imitation loss 0.032).

**switch_v8 vs switch_v7**, quiet stance (`evals/stance/switch7_vs_switch8.txt`):

| | Asimov | G1 | H1 |
|---|---|---|---|
| twist | 2 → 2° | 12 → 12° ✗ | 2 → 2° |
| feet turned | 2 → 3° | 4 → 4° | 2 → 3° |
| wider | +3 → −1 cm | +17 → +14 cm ✗ | +2 → +4 cm |
| turning still (18 s) | 3.7 → **0.0°** | 14.9 → **22.8°** ✗ worse | 2.5 → 0.4° |

G1 got more restless, not less: sway 2.0 → 3.5 cm, foot lift-offs 0.8 → 1.8 per 10 s, sliding 1.4 → 2.1 cm/s.
**Push recovery:** 20/24 no clear difference, but **Asimov clearly worse in 4 cells** (exact 0.6/1.0 m/s −1.4/−2.7 s,
±25% 0.6/1.0 m/s −3.0/−2.8 s) — the stand policy now hurts Asimov when a shove arrives while it is in control.
**Not adopted.**

**Diagnosis:** the G1 turning is *not* a g1fast/g1 mismatch — on g1fast it is worse (switch_v8 turns 40°, 3.7 lift-offs
per 10 s; `evals/stance/switch7_vs_switch8_g1fast.txt`). The G1 stand policy shuffles its feet (lift-offs + sliding),
and the turning comes from that shuffle. A bigger turning penalty does not remove it. Next: find out *why* the G1
shuffles — check whether the bare PD pose stands still on the G1 (`play.py --pd-only --robot g1`), look at which joints
jitter, and check G1 foot contact/friction — before another reward change.

### 5.24 Debounced switch (`switch_v6_db3i`), round 6 (`stand_teacher_v6`, `stand_student_v6`, `switch_v9/v9i`)

**Why the G1 turned (switch_v6):** during quiet standing the switch handed control back to the recovery policy
(student_v3) ~3% of the time on G1/H1 (0% Asimov), each time from a single-step spike in roll/pitch rate (> 1.2 rad/s).
Those flips were 6% of G1 standing time but ~60% of its turning and all its foot lift-offs.
**Fix, no training:** `switch_policy.py` options `trigger_steps` (motion must exceed a threshold for N steps in a row)
and `instant_lin` (body speed > threshold still switches at once, because a real shove shows up as speed).
`switch_v6_db3` = switch_v6 + trigger_steps 3; `switch_v6_db3i` = + instant_lin.

| quiet stance, G1 | switch_v6 | db3 | **db3i** |
|---|---|---|---|
| turning in 18 s | 8.0° | 3.6° | **4.5°** ✅ |
| wider | +26 cm | +17 | +18 |
| twist | 13° | 11° | 11° |
| sway / drift | 0.9 / 5.0 cm | 0.3 / 1.4 | 0.4 / 2.4 |

Asimov and H1 unchanged. Push recovery vs student_v3 (50 paired episodes): db3 22/24 equal but Asimov worse in 2
(the 60 ms delay only costs on Asimov); **db3i: 21/24 equal, 2 better (G1 ±25% 1.0 m/s, H1 ±25% 1.4 m/s), 1 worse
(H1 1.0 m/s −2.0 s, the same cell switch_v6 lost)**. **New best: `switch_v6_db3i`** (switch_v7 was rejected by the user).

**Round 6** (`scripts/round6_chain.sh`): from stand_teacher_v3, same 8 envs as round 3, new `--w-twist` knob;
width ×2, toe ×2, twist ×2, extra-wide starts (0.4 rad), 8M + 4M steps. switch_v9 (db3) / switch_v9i (db3i) with
stand_student_v6: **H1 fully fixed** (twist 10→1°, toes 13→2°, width −1 cm, turning 0.5°), Asimov fine, but **G1 the
same or worse** (width +16 cm, twist 11°, turning 13° in v9i, 1 quiet-standing fall in v9); Asimov pushes worse in
4/8 (v9) and 1/8 (v9i). Not adopted.

**Root cause of the G1 width (`evals/stance/teacher_vs_student_v3_v6.txt`):** on its own the round-6 stand policy
holds the G1 near normal width (teacher +1 cm, student +2 cm; twist 8–9°). Inside the switch, the recovery policy
takes over (after a shove, or at the episode-start drop) and **spreads the G1's feet 24–37 cm within 1 s**; the stand
policy can then only creep them back (~1 cm/s) because the posture reward penalises lifting/sliding a foot while calm.
The H1 barely gets spread. **Next idea: a corrective step** — no lift-off penalty while the stance is clearly wrong,
a reward for a step that lands nearer the nominal foot position, and practice from realistic post-recovery stances.

### 5.25 Round 7 — corrective step (`recover7`, `stand_teacher_v7`, `stand_student_v7`, `switch_v10`)

**Idea (from §5.24):** after a shove the feet end up far from their place, and the stand policy was not allowed to
step them back. `--task recover7` = recover6 + (a) lifting a foot is free while the stance is clearly wrong (foot error
4 → 10 cm, `step_wrong`), (b) a step (> 0.1 s in the air) that lands nearer the proper foot place earns up to +1 per
10 cm (−0.5 if worse), only once settled after a push; plus `--bad-flat` (wide practice starts with the feet flat).
From stand_teacher_v6, same 8 envs, weights 2/2/2, 8M + 4M steps (`scripts/round7_chain.sh`).
New test `step_back_test.py`: start wide/twisted (hip roll up to 0.4 rad, feet flat), foot error after 1–10 s.

**Step-back** (`evals/stance/step_back_round7.txt`, foot error cm at start → 10 s):

| | Asimov | G1 | H1 |
|---|---|---|---|
| switch_v6_db3i | 44 → 24 | 49 → 28 | 67 → 40 |
| stand_student_v6 alone | 45 → 22 | 52 → 11 | 70 → 47 |
| **stand_student_v7 alone** | 45 → **12** | 50 → **9** (twist 3°) | 67 → 42 (does not step) |
| switch_v10 | 45 → 24 | 50 → 27 (10 lift-offs) | 67 → 42 |

**Quiet stance, stand policy alone** (`evals/stance/stand_student_v6_vs_v7_alone.txt`): **stand_student_v7 meets every
posture target on all three robots** — G1 width 0 cm, twist 1°, toes 2°, turning 1.8° (v6 alone: twist 9°, turning
7°); Asimov and H1 likewise. 1 quiet-standing fall in 10 on the G1 (also v6) — watch item.

**Inside the switch (switch_v10)** the G1 gets restless again (turning 10.8°, toes 9°, width +14 cm, stagger 8 cm,
1.4 lift-offs/10 s): its corrective steps move the body, the switch hands control to the recovery policy, which
spreads the feet again. H1 and Asimov meet every target in switch_v10. Push recovery 23/24 equal to student_v3
(Asimov ±25% 1.0 m/s −1.6 s). Not adopted as best switch (G1 worse than switch_v6_db3i).

**Conclusion:** the stand skill is now complete on its own; **the two-policy switch is the remaining problem.**
Next (also needed as the walking base): merge recovery + stand into ONE network.

### 5.26 Unseen robots, zero-shot (`evals/holdout/`) — first hold-out test

Three Unitree humanoids from `../unitree_mujoco` never used in training, wired like G1/H1 (`robots.py`
`build_holdout_spec`: own motor torque limits, H1-like PD gains for the big ones / G1-like for R1, 4 foot contact
spheres, same physics): **H1-2** (67 kg, pelvis 1.11 m, has ankle roll), **H2** (71 kg, 1.03 m), **R1** (29 kg, 0.73 m).
No policy: all fall in 1.2–2.0 s.

| | H1-2 | H2 | R1 |
|---|---|---|---|
| quiet standing, falls /10 (student_v3 / switch_v6_db3i / stand_student_v7) | 10 / 10 / 10 | 10 / 10 / 10 | 1 / 2 / 8 |
| 0.6 m/s shoves, mean s of 20 (student_v3 / switch) | 1.5 / 1.5 | 1.7 / 1.7 | 13.5 / **15.3** |
| 1.0 m/s shoves (student_v3 / switch) | 1.4 / 1.4 | 1.7 / 1.7 | 9.0 / 8.5 |

* **R1 (small, light — like Asimov/G1): partly transfers.** The switch stands it (2 falls in 10) and catches light
  shoves half the time, but it marches and spins in place (43 lift-offs / 10 s, turns ~230° in 18 s, 20° twist).
  stand_student_v7 alone gives a proper stance on R1 (width −1 cm, twist 1°, turning 2°) but falls 8/10.
* *(H1-2 numbers here are invalid — foot-size bug, see §5.27.)*
* **H1-2 and H2 (heavy, tall): no transfer at all** — every policy falls as fast as no policy. Not a wiring bug:
  feet sit on the floor, gains/limits match the H1; hiding their ankle-roll joints (to look like the H1) or stiffer
  ankles (kp 100) does not help (1.1–2.5 s). They are outside the trained body range (heavier than every training robot).
* **Conclusion:** "universal" so far means "close to a training body". To generalize, train on many more bodies
  (procedurally varied link lengths/masses, more robots) — part of the realism step.

### 5.27 Body variants + ONE policy (`teacher_v10`, `stand_teacher_v8`, `one_student_v1`) — paused 2026-12-02

**Goal (user):** one policy that makes the **unseen** robots H1-2, H2, R1 stand; they are never used in training.
**Body variants** (`robots.py` `make_variant` / `sample_variants`, `VARIANT_RANGES`, env `set_variants`, `--variants N`):
every episode a new procedurally varied copy of Asimov / G1 / H1 — size ×0.85–1.2, extra mass ×0.75–1.35, upper body
×1.0–1.5, motors size-matched (kp and torque × mass ratio × size) then ×0.6–1.4 stiffness, ×0.6–1.5 torque. Ranges
fixed in advance from physics (not fitted to the exam robots). Teacher privileged kp/torque facts include the factors.
**Runs** (`scripts/variants_teachers_chain.sh`, `scripts/one_student_chain.sh`): `teacher_v10` (recovery, from
teacher_v3, 16 variants/robot, pushes 0.6→1.6, 12M; ends 8.1 s mean episode at 1.6 m/s), `stand_teacher_v8` (recover7,
from stand_teacher_v7, 16 variants, 10M; 15.0 s). **`one_student_v1`** (`one_student.py`): its OWN full network (feel
history → 13 joint commands, no switch, no body info), DAgger from both teachers: recovery teacher's action for 1.5 s
after a shove or while moving > 0.5 m/s / tilted > 12°, then a 1 s blend to the stand teacher; 8M steps, loss 0.031.

**Exam vs switch_v6_db3i** (`evals/one_policy/`):
* Training robots, quiet stance: one_student_v1 twist 1° / toes 2° on all three, turning 0.1–5.6°, but **feet +16–17 cm
  wide on all three** (switch: Asimov +5, G1 +18, H1 +2). Pushes (50 paired): 7/9 no clear difference, G1 and H1 at
  1.4 m/s −2.2 s (worse). Step-back: about as poor as the switch (24–44 cm after 10 s).
* **R1 (unseen): much better** — quiet standing 0 falls (switch 2/10), drift 14 cm (91), turning 16° (234°), 2.6 lift-offs
  per 10 s (42), twist 4°, width +9 cm. Pushes equal to the switch (0.6 m/s ~15 s).
* **H1-2 (unseen): the earlier failure was MY BUG** — `build_holdout_spec` read the foot-mesh bounding box in the mesh's
  rotated frame, so its contact points spanned 7 cm heel-to-toe instead of the real 26 cm. Fixed (sole extent from the
  mesh vertices in the body frame). With real feet (5 episodes): one_student_v1 14.6 s, switch 13.1 s, teacher_v10 8.5 s
  (were all ~1.5 s). Quiet stance (10 ep): both 2 falls; one_student_v1 width +20 cm, twist 8°, but spins 418° in 18 s
  (switch +34 cm, 18°, 78°). Push tests with the fixed feet not yet run. **The §5.26 H1-2 numbers are invalid.**
* **H2 (unseen): still falls in ~1.2–1.7 s with every policy, even the privileged teacher.** Ruled out: body-1/pelvis
  frame, joint sign mapping (same as G1/R1/H1-2), foot contact (its own 6 spheres, 22 cm), joint damping/armature,
  ankle torque (120 Nm), arm mass/stiffness, joint friction. Waist roll/pitch ×5 stiffer: 2.1 s; leg kp ×2: 3.5 s.
  Candidates left: its 30°-tilted hip-pitch axis + heavy high torso (18.5 kg) on extra waist joints; look at it in the
  viewer and render the first second.

### 5.28 ONE policy round 2 — start-in-stand fix and per-motor weak variants (`one_student_v2`, `teacher_v11`, `stand_teacher_v9`, `one_student_v3`)

**Two causes found** (before this round):
* **one_student_v1 stood +17 cm wide because of a labelling bug:** the calm counter started at 0, so the first 1–2 s of
  every episode used the recovery teacher's labels (teacher_v10 stands +14–34 cm wide, 23–29° twist; stand_teacher_v8
  stands 0–3 cm, 1°). Fix: episodes start in STAND mode (`calm = blend_steps` at reset), `--init` to continue v1.
* **H2:** its ankle-roll motor is 19 Nm for a 71 kg robot — ≈0.2× a size-matched motor (training went down to 0.6×) —
  and it carries an 18.5 kg torso on soft waist roll/pitch joints. With leg kp ×2, ankles 100 Nm and a stiff waist the
  privileged teacher stands 8.0 s of 10 (was 1.3 s). Ruled out also: timestep, CoM, joint signs, damping.
  Fair fix (no H2 data): per-motor random factors in the body variants (`JOINT_RANGES` torque ×0.25–1.3, kp ×0.6–1.4,
  `--variant-joints`).

**Runs** (`scripts/round_one_policy_2.sh`): A) `one_student_v2` (from v1, same teachers, start-in-stand, 6M);
B) `teacher_v11` (from v10, per-motor factors, pushes 1.0→1.6, 8M; ends ~6 s mean episode at 1.6 m/s),
`stand_teacher_v9` (from v8, recover7, per-motor factors, 8M; ~11–14 s), `one_student_v3` (from v2, new teachers,
per-motor factors, 6M; loss 0.036).

**Exam vs switch_v6_db3i** (`evals/one_policy_v2/`, `evals/one_policy_v3/`; stance 10 ep × 18 s, pushes 50 paired):

| quiet stance | Asimov | G1 | H1 | R1 | H1-2 | H2 |
|---|---|---|---|---|---|---|
| falls /10 — switch / v2 / v3 | 0/0/0 | 0/0/0 | 0/0/0 | 2/2/3 | 2/4/9 | 10/10/10 |
| feet wider, cm — switch / v1 / v2 / v3 | 5/17/1/0 | 18/16/5/3 | 2/17/1/1 | 23/9/3/3 | 34/20/11/27 | – |
| turn in 18 s, ° — switch / v2 / v3 | 0/0/0 | 4.5/2.0/1.7 | 3.6/1.1/0.3 | 234/7/33 | 78/197/313 | – |

* **The width bug is fixed:** v2/v3 stand 0–5 cm wide, twist 1°, on all training robots. Step-back after 10 s:
  v1 24–44 cm, v2 17–35 cm, v3 11–30 cm.
* **Pushes, training robots:** v2 clearly worse than the switch at 1.0–1.4 m/s (−2 to −6 s). **v3 recovers most of
  it:** Asimov and H1 no clear difference at any speed (H1 1.4 m/s +1.4 s); G1 still worse at 1.0 (−3.1 s) and
  1.4 m/s (−5.9 s).
* **R1:** stands well (v2: 2 falls, drift 23 cm, turn 7°; v3: 3 falls, turn 33°) but under pushes both are worse than
  the switch at 0.6 m/s (−3 to −4 s).
* **H1-2 (now with correct feet):** all policies fall under every push (≤6 s). Quiet: v2 4/10 falls, **v3 9/10 —
  worse**; it hops (47–82 lift-offs/10 s) and spins.
* **H2: per-motor weak variants did NOT fix it** — still 2.0–2.2 s with every policy (switch 1.7 s).

**Verdict:** `one_student_v3` is the best single policy for the training robots (stance better than the switch, pushes
equal on Asimov/H1). It does **not** reach the goal: none of the unseen robots stands reliably, and the weak-motor
variants did not transfer to H2. Best switch stays `switch_v6_db3i`.

### 5.29 Round 3 — direct PPO on 9 robots and 225 randomized bodies (`ppo_omni_v1`)

**Method** (from LocoFormer / URMAv2, methodology only, our own code): more base robots, extreme body randomization
with one difficulty d per body, a per-robot performance curriculum, PPO directly on the single policy with a
privileged critic, longer episodes.
* **6 Menagerie training robots** (`robots.EXTRA`): T1, N1, Adam Lite, Apollo, Berkeley Humanoid, OP3 — fixes: Apollo's
  floor had contype 0 (feet sank), Berkeley's sole spheres computed in the world frame. Zero-shot `one_student_v3`
  (5 × 20 s, `logs/menagerie_zero_shot_one_student_v3.log`): N1 19.1 s, Adam Lite 19.2 s, Berkeley 8.7 s,
  T1 2.6 s, Apollo 2.0 s, OP3 1.1 s (pose only 1.3–2.6 s).
* **Extreme bodies** (`robots.make_extreme_variant`, `EXTREME`): at d = 1 size ×0.7–1.3, mass ×0.6–1.4, upper body
  ×0.6–2.5, all motors kp/torque ×0.55–1.45, per-motor torque ×0.25–1.3, non-policy joints (waist roll/pitch, arms)
  stiffness ×0.4–1.3, thigh/shin ×0.75–1.25, foot ×0.7–1.3, leg joint axes tilted ≤ 8°. Hold-out robots can't be built.
* **Body pool** (`build_pool.py`, `logs/build_pool_v1.log`): 9 × 25 bodies, d spread over [0, 1], compiled once to
  `bodies/pool_v1/*.mjb` (3.4 GB, not in git). Display-only meshes stripped after freezing mass/inertia — identical
  physics (`logs/strip_visual_check.log`), files 236 → 11 MB for Asimov. Building in each env needed ~3 GB RAM peak.
* **Env** (`stand_env.py`): `set_body_pool`, per-robot `set_beta` (largest d drawn), `set_episode_seconds(40)`,
  `set_mid_change(0.002)` (mass/friction/motors re-drawn mid-episode), `set_push_by_height` (shove ×√(height/0.75)).
  **Bug fixed:** `reset()` grabbed `self.model/self.data` *before* switching body, so a newly picked variant was reset
  on the OLD body's data — it started where it last stopped and skipped bad-stance starts. This affected all earlier
  variant runs (teacher_v10/11, stand_teacher_v8/9, one_student_v1–v3).
* **Trainer** (`ppo_direct.py`): actor = OnePolicy from one_student_v3 + learnable noise (0.15); critic sees the
  0.5 s history + 16 privileged numbers; 40 updates critic-only warm-up; actor lr 5e-5, KL limit 0.01; curriculum
  per robot: d +0.1 when mean survival > 80 %, −0.1 when < 40 %. `--resume` continues policy, critic, noise and d.

**Training** (`logs/ppo_omni_v1.log`, 2M steps, ~2,100 steps/s): mean episode 19 s of 40, 40 % full. End of run,
seconds survived | difficulty: Asimov 33.8|1.0, G1 35.3|0.8, H1 40.0|1.0, Berkeley 29.1|0.0, Adam Lite 19.7|0.0,
N1 14.3|0.0, T1 2.4|0.0, Apollo 1.7|0.0, OP3 1.2|0.0. Noise stayed 0.150 (KL limit kept updates small).

**Exam** (`exam_round3.py`, `evals/exam_round3_v1.txt`; same seeds; stayed up / runs, 20 s; still = no shoves,
shoves = 0.6 m/s, 1 %/step):

| robot | still v3 → ppo_v1 | shoves v3 → ppo_v1 |
|---|---|---|
| R1 (unseen) | 3/10 → 5/10 | 10/20 → 6/20 |
| H1-2 (unseen) | 6/10 → 7/10 | 0/20 → 0/20 |
| H2 (unseen) | 0/10 → 0/10 | 0/20 → 0/20 |
| Asimov | 10/10 → 10/10 | 18/20 → 19/20 |
| G1 | 10/10 → 10/10 | 17/20 → 20/20 |
| H1 | 10/10 → 10/10 | 19/20 → 20/20 |
| Berkeley | 5/10 → 10/10 | 5/20 → 10/20 |
| N1 | 4/10 → 8/10 | 2/20 → 4/20 |
| Adam Lite | 7/10 → 5/10 | 4/20 → 6/20 |
| T1 / Apollo / OP3 | 0/10 → 0/10 | 0 → 0 |

**Verdict:** direct PPO improved the training robots (Asimov/G1/H1 shoves, Berkeley, N1) without breaking anything
clear, but not the goal: H2 still falls in 2.5 s, H1-2 never survives shoves. T1, Apollo and OP3 fall in < 2 s
always, so PPO gets no signal from them — they need a diagnosis before more steps.

### 5.30 Robot split + clean round (`ppo_omni_v2`) — no gain on unseen robots

**Split (2026-12-04, user):** Menagerie robots divided — train: N1, Berkeley, Apollo; unseen: T1, Adam Lite, OP3
(`robots.UNSEEN`, refused by builder / pool / trainer). ppo_omni_v1 had trained on T1/Adam/OP3, so the clean
round restarts from one_student_v3.
**Diagnosis before it:** wiring identical to Asimov on all 9 robots (`logs/check_conventions.log`); policy-off all
robots tip over rigidly in 1.5–2.3 s (`logs/diagnose_stand.log`); solo PPO 300k on T1 2.7→3.7 s, Apollo and OP3 no
change (`logs/solo_*.log`). Ankle stiffness vs gravity (`logs/stiffness_check.log`) does NOT explain who fails
(H1 ratio 0.16 stands, OP3 0.88 falls).

**Exam** (`evals/exam_round3_v2.txt`, stayed up / runs, 20 s, v3 → ppo_omni_v2):

| unseen | still | shoves | trained | still | shoves |
|---|---|---|---|---|---|
| R1 | 3 → 4 /10 | 10 → 3 /20 | Asimov | 10 → 9 | 18 → 18 |
| H1-2 | 6 → 6 | 0 → 0 | G1 | 10 → 10 | 17 → 17 |
| H2 | 0 → 0 | 0 → 0 | H1 | 10 → 9 | 19 → 19 |
| T1 | 0 → 0 | 0 → 0 | N1 | 4 → **1** | 2 → 0 |
| Adam Lite | 7 → **4** | 4 → 1 | Berkeley | 5 → **9** | 5 → 8 |
| OP3 | 0 → 0 | 0 → 0 | Apollo | 0 → 0 | 0 → 0 |

**Verdict:** 3M steps of direct PPO did not help any unseen robot (Adam Lite and R1-shoves got worse) and even hurt
N1, a training robot. Training survival oscillated 15–24 s without trend. Robots that fall fast give few samples
(samples ∝ survival time), so Asimov/G1/H1 dominate the updates; N1 and Apollo stayed at difficulty 0.

### 5.31 Need-based robot sampling (`ppo_omni_v3`) — first real gain on unseen robots

**Change (user's idea):** robots that struggle get more training data, robots that already stand get less.
`ppo_direct.py --need-sampling`: each robot's share of STEPS ∝ max(5 %, 1 − mean survival / 40 s), updated every
batch; episodes are drawn ∝ share / mean episode length (a robot falling in 2 s needs ~20× more episodes for the same
steps). Typical shares: Apollo 30–50 %, N1/Berkeley/G1 15–25 %, Asimov/H1 2–10 %. Resumed from ppo_omni_v2, 3M steps.

**Exam** (`evals/exam_round3_v3.txt`, stayed up / runs, 20 s, ppo_omni_v2 → v3):

| unseen | still | shoves | trained | still | shoves |
|---|---|---|---|---|---|
| R1 | 4 → **6** /10 (15.3 s) | 3 → 4 /20 | Asimov | 9 → 10 | 18 → 17 |
| H1-2 | 6 → **9** /10 (19.8 s) | 0 → 0 | G1 | 10 → 10 | 17 → 15 |
| H2 | 0 → 1 (4.5 s) | 0 → 0 | H1 | 9 → 8 | 19 → **13** |
| T1 | 0 → 0 | 0 → 0 | N1 | 1 → **10** | 0 → 3 |
| Adam Lite | 4 → 2 | 1 → 0 | Berkeley | 9 → 6 | 8 → 9 |
| OP3 | 0 → 0 | 0 → 0 | Apollo | 0 → **4** (first ever) | 0 → 0 |

**Verdict:** the biggest step towards the goal so far — H1-2 nearly meets it (9/10 stand 20 s), R1 improved,
N1 and Apollo learned. Survival was still rising at the end (Apollo 1.7 → 4.0 s). Cost: shoves on the robots that
were already good dropped (H1 19 → 13) — the 5 % floor is too low. H2, T1, OP3 still fall; Adam Lite got worse.

### 5.32 Standing focus + behaviour watching (`ppo_omni_v4`) — worse; v3 stays best

**New tools:** per-episode behaviour in the env (`behaviour` in info: seconds, fall direction forward/back/left/right/
sink, stance-width change, feet sliding, drift, turn, max tilt), printed per robot every 10 updates; `watch_training.py`
tests every saved checkpoint standing still on all 12 robots (observation only; `logs/watch_ppo_omni_v4.log`,
145 checks).

**Exam** (`evals/exam_round3_v4.txt`, v3 → v4): unseen still — R1 6 → 4, H1-2 9 → 7, H2 1 → 0, Adam Lite 2 → 0,
T1/OP3 0; unseen shoves all ~0. Trained: H1 still 8 → 10, Apollo 4 → 5, Berkeley 6 → 8, but shoves dropped
(G1 15 → 5, Berkeley 9 → 0). **Less shove practice made standing on unseen robots worse, not better.**

**What the robots do** (behaviour lines + watcher):
* **Unseen robots fall sideways, mostly to the RIGHT** — H2 right 121 / forward 57 / sink 65, T1 right 142 / left 31,
  OP3 right 145 / left 78, R1 right 53 / forward 52. Five different bodies with the same side bias → suspect a
  systematic lateral problem. `check_conventions.py` could not test the ankle joints (foot origin barely moves), so
  **ankle-roll signs are unverified** on every robot.
* Unseen robots did not improve during training: H2 ~2 s, T1 ~2 s, OP3 ~1 s throughout; Adam Lite 6 → 2 s.
* "Standing" on trained robots is not still: G1's feet slide 8–15 m per 40 s episode (constant shuffling), feet end
  +10–30 cm wider on Asimov/G1/H1, H1 drifts 1–2 m.
* Apollo never lasted 40 s in training (falls back), Berkeley falls left, N1 falls right.

### 5.33 Formula bodies + feet fix (`ppo_formula_v3`) — worse than v2; v2 stays best of the formula rounds

Setup: resumed `runs/ppo_formula_v2_backup` on `bodies/pool_f1` (formula bodies, training robots only), 4M steps,
`--need-sampling --max-share 0.2`, new feet fix `--slide-pen 2.0 --spread-pen 3.0` (log `logs/ppo_formula_v3.log`,
backup `runs/ppo_formula_v3_backup`). Unseen robots not tested (current rounds: training robots + variants first).

| robot | v2 end: s survived / difficulty | v3 end | feet slide per episode, v2 → v3 (last 60 episodes) | width change v2 → v3 |
|---|---|---|---|---|
| Asimov | 32.2 / 1.0 | 21.7 / 1.0 | 184 → 152 cm | +16 → +4 cm |
| G1 | 29.8 / 0.4 | **7.0 / 0.0** | 1084 → 467 cm | +25 → +23 cm |
| H1 | 31.3 / 0.8 | 21.5 / 0.6 | 156 → 142 cm | +16 → +6 cm |
| N1 | 26.7 / 0.7 | 22.5 / 0.9 | 226 → 169 cm | +9 → +8 cm |
| Berkeley | 18.9 / 1.0 | 30.0 / 0.9 | 317 → 222 cm | -1 → -5 cm |
| Apollo | 3.1 / 0.0 | 2.8 / 0.0 | 49 → 48 cm | +11 → +12 cm |

Full-40 s episodes fell from ~30 % (start) to ~9 % (end). **The penalties cut sliding and spreading somewhat but cost
standing**: G1 now falls forward almost every episode (forward 19 of 22 at the end) and its difficulty dropped to 0.
Slide stays metres per episode while drift is only ~0.5 m → the "slide" is mostly feet jittering in place, not
walking away; a slide penalty alone does not stop it. Apollo unchanged (~3 s, never stands): needs the harness.

### 5.34 Feet diagnosis, trained-robot exam, Apollo harness (2026-12-05)

**Feet** (`diagnose_feet.py`, `logs/diagnose_feet.log`; v2 policy, robots as built, no shoves, per 40 s): G1's sole
really slips 190 cm while the pelvis drifts only 11 cm, 36 % of its action power is above 5 Hz and the feet rock
255 deg → **feet buzz in place from jittery commands**. Asimov/N1 are calm (8 cm slip, ~15 % >5 Hz). The behaviour
"slide" uses the ankle point, so it also counts rocking. Fix to try: smoother actions (action-rate / low-pass), not a
slide penalty.

**Trained-robot exam** (`evals/exam_trained_formula.txt`, still /10 and shoves /20; omni_v3 | formula_v2 | formula_v3):
Asimov 10,17 | 10,15 | 9,11 · G1 10,15 | 9,12 | **2,7** · H1 8,13 | 5,2 | **1,1** · N1 10,3 | 7,3 | 9,6 ·
Berkeley 6,9 | 10,3 | 10,4 · Apollo 4,0 | 3,0 | 0,0. **The formula rounds lost H1 and G1; `ppo_omni_v3` is still the
best on the training robots** (Berkeley still-standing is the formula rounds' one gain).

**Apollo harness** (`stand_env.set_harness`, `ppo_direct --harness apollo:0.75 --harness-step 0.1`): spring-damper
lift + upright torque on the pelvis, recomputed every 5 ms substep (once per 20 ms was unstable at full strength),
policy never sees it; fades by 0.1 when Apollo survives >80 %, Apollo's difficulty frozen and data share kept while
harnessed. Check (`logs/harness_check.log`, v2, shoves + bad starts, 6 x 20 s): 0 → 1/6, 0.25 → 1/6, 0.5 → 6/6,
0.75 → 6/6, 1.0 → 4/6.

### 5.35 `ppo_harness_v2` + good-vs-bad episode study (2026-12-05)

`ppo_harness_v2` (resume harness_v1, 4M, harness auto from saved state): Apollo harness again stuck at 0.25–0.40,
every Apollo fall below that a "sink" with feet splaying +40–70 cm. Exam (`evals/exam_trained_harness_v2.txt`,
still /10 · shoves /20): Asimov 10·8, H1 10·7, G1 6·7, N1 9·1, Berkeley 10·14, Apollo 0·0. Only Berkeley improved
(best of all policies); shove recovery fell on Asimov/G1 → **`ppo_omni_v3` stays best overall**.

**Good-vs-bad study** (`study_episodes.py`, harness_v2, 40 x 40 s per robot, training conditions, no harness,
`logs/study_episodes_harness_v2.log` + `.json`). Stood/fell: Asimov 22/18, G1 18/22, H1 21/19,
N1 18/22, Berkeley 31/9, Apollo 0/40. Findings:
- **Pushes cause most falls, and the robot falls WITH the push**: falls ≤1.5 s after a push Asimov 12/18 (all with
  the push), N1 14/22 (12 with), H1 11/19. Quiet episodes almost never fail. → the push response (stepping) fails.
- **Bad episodes = stepping/shuffling**: time on one foot 15–32 % vs 2–4 %, foot lift-offs 17–46 /10 s vs 3–12,
  action jitter 4–10x, feet slide 4–10x. Good episodes keep both feet down.
- **Forward is the main fall** for G1 (10/22), H1 (13/19), N1 (10/22), Berkeley (5/9): last second CoM ~0.21–0.44 leg
  lengths ahead of the feet, moving forward, motors NOT at their limit (0–5 %) → a strategy problem, not strength.
- **Left foot lifts first** in most falls: Asimov 15/18, G1 14/22, N1 15/22, Apollo 29/40 → left/right asymmetry.
- **Bad start is not a cause** (more bad starts among good episodes for every robot).
- **Body only matters for Berkeley** (failing bodies: higher d 0.73 vs 0.35, weaker ankles 0.198 vs 0.241 MgL,
  lower kp/torque) and a little for G1 (narrower hips 0.21 vs 0.25 L, heavier arms; G1 "sinks" with feet +42 cm).
- **Apollo without harness**: 33/40 fall in <3 s, mostly LEFT (23), left foot up first 29/40.

Next ideas from this: (1) left/right mirror symmetry in training, (2) a CoM-over-feet (capture point) term so it
doesn't drift forward, (3) penalise lifting a foot / jitter when a small push can be taken with ankles+hips,
(4) push curriculum that trains the step direction, (5) Apollo: fix the left tip before fading the harness.

Training printout now shows, every 10 updates per robot, a GOOD line and a BAD line (feet width, slide, drift,
turn, max tilt, time on one foot, steps/10 s, jitter, mean d, bad starts; for BAD also fall direction, when,
after-push count, first foot up). New fields come from `stand_env._behaviour_summary` (logs only).

### 5.36 Mirror symmetry + capture-point reward (ppo_mirror_com_v1)

Why: the 5.35 study showed falls come from pushes (the robot steps WITH the push, mostly forward), a left-foot-first
asymmetry, and motors that are not saturated (a strategy problem, not a strength problem).

- `mirror.py`: left/right mirror of the observation history and actions. In canonical space every L<->R leg pair
  and the waist yaw mirror with sign -1 (checked from the joint axes on all 6 robots). Gravity and linear
  velocity flip y; angular velocity flips x and z.
- `test_mirror.py` (logs/test_mirror.log) runs an action sequence and its mirror from the stand pose. Error
  relative to no mirroring: Asimov 0.0002, G1 0.0008, H1 0.018, N1 0.036, Berkeley 0.021 (vs 0.7-0.9), so the
  map is right. Apollo has error 0.21; its model or stand pose is likely not quite symmetric (it tips left on
  its own).
- Trainer: `--mirror-w` adds `w * mean|actor(mirror(o)) - mirror(actor(o))|^2` to the actor loss.
- Env: `set_com_weight(w, sigma2)` / `--com-w` adds a reward `w * exp(-|xi|^2/sigma2)`, where
  xi = (CoM - mid-feet, relative to the stand pose) + v/omega (capture point), with
  omega = sqrt(g / CoM height), in pelvis heights, and sigma2 = 0.003.
- Round: resume ppo_omni_v3_backup, pool_f1, need-sampling, max-share 0.2, mirror-w 1.0, com-w 1.0, 4M steps.
  Log: logs/ppo_mirror_com_v1.log. At start the policy's symmetry error is sym 0.68 (it is quite asymmetric).

**Result of ppo_mirror_com_v1 (4M steps, backup runs/ppo_mirror_com_v1_backup): worse.**
Training is read from logs/ppo_mirror_com_v1.log. Each cell is seconds survived / difficulty.

| robot    | ~upd 50  | end (upd 970) |
|----------|----------|---------------|
| Asimov   | 35 / 1.0 | 30 / 1.0      |
| G1       | 30 / 0.4 | 15 / 0.0      |
| H1       | 26 / 1.0 | 15 / 0.0      |
| N1       | 27 / 0.0 | 13 / 0.0      |
| Berkeley | 19 / 0.1 | 24 / 0.0      |
| Apollo   | 5.5      | 3             |

The decline started around update 250 (about 1M steps); full-40 s episodes fell from 25-28% to about 12%.

- The symmetry loss itself worked: sym fell from 0.68 to about 0.01.
- **New failure mode, "sink".** H1 and Berkeley falls became mostly "sink" (the pelvis lowers, the robot does not tip); before this round they were tips.
  - Likely cause: the capture-point reward pays for crouching. A lower CoM gives a bigger omega, so v/omega and xi get smaller and the reward goes up. Only the weak height term (0.5) resists this.
- **Asymmetry still there.** N1 BAD episodes often still lift the left foot first (e.g. 15 left vs 3 right), so the mirror loss did not remove it there.
- Apollo is unchanged: about 3 s, with lots of stepping (90 steps/10 s).
- Exam: evals/exam_trained_mirror_com_v1.txt. Study: logs/study_episodes_mirror_com_v1.log.
- Next idea (not done): keep mirror only (com-w 0), or make the CoM term height-safe (fixed omega from the stand height, plus a stronger height term).

**Exam of ppo_omni_v3 vs ppo_mirror_com_v1** (evals/exam_trained_mirror_com_v1.txt). Each cell is shoves survived out of 20.

| robot    | ppo_omni_v3 | ppo_mirror_com_v1 |
|----------|-------------|-------------------|
| Asimov   | 17          | 0                 |
| H1       | 13          | 0                 |
| G1       | 15          | 0                 |
| N1       | 3           | 0                 |
| Berkeley | 9           | 0                 |
| Apollo   | 0           | 0                 |

Standing still is about the same for both policies. The new policy forgot shove recovery completely.

### 5.37 Drop Berkeley (ppo_no_berkeley_v1)
User decision (2026-12-05): set Berkeley aside.
- Reason: it has no waist/pelvis yaw, and training on it seemed to cost the other robots their shove recovery.
- Round setup:
  - resumes from ppo_omni_v3_backup;
  - bases asimov,g1fast,h1,n1,apollo; pool_f1 (Berkeley bodies are skipped through --bases);
  - need-sampling, max-share 0.25, 4M steps;
  - **no** mirror or CoM terms, so the only change from omni_v3 is removing Berkeley.
- Log: logs/ppo_no_berkeley_v1.log.

**Result: worse than omni_v3; omni_v3 stays the best policy.**
- Backup (read-only): runs/ppo_no_berkeley_v1_backup.
- Exam (evals/exam_trained_no_berkeley_v1.txt). Still stood /10 and shoves survived /20, omni_v3 | no_berkeley_v1:

  | robot | omni_v3 still | omni_v3 shoves | no_berkeley_v1 still | no_berkeley_v1 shoves |
  |---|---|---|---|---|
  | Asimov | 10 | 17 | 10 | 18 |
  | G1 | 10 | 15 | 10 | 13 |
  | H1 | 8 | 13 | **2** | **1** |
  | N1 | 10 | 3 | 7 | 3 |
  | Apollo | 4 | 0 | 1 | 0 |
  | Berkeley (not trained) | 6 | 9 | 1 | 0 |

- Training: curriculum stepped back (h1 1.0 → 0.6, g1fast 0.4 → 0.3). Apollo stood 0 of every batch (~3 s episodes) while taking the 25% max data share.
- Study (logs/study_episodes_no_berkeley_v1.log):
  - H1: 27/40 fell, 19 to the left, CoM behind the feet (-0.27 L); 13 falls came after a bad start; only 4 came after a push. It is losing balance on its own, not from shoves.
  - N1: 11 of its 20 falls came within 1.5 s of a push.
  - Apollo: 40/40 fell, 24 of them in under 3 s.
- Reading: removing Berkeley alone did not help. Every round resumed from omni_v3 (formula, mirror+CoM, no-Berkeley) has ended worse than omni_v3. The common factors are continued training itself and Apollo taking a quarter of the data with no success signal.

### 5.38 Bigger body pool (ppo_bigpool_v1)
User decision (2026-12-06): more body variants per robot, and longer training.
- Viewer check of no_berkeley_v1: Apollo falls most; most robots stand with one foot forward, and a few roll their feet slightly inward.
- New pool `bodies/pool_f2`: 61 formula bodies per robot (was 25), asimov,g1fast,h1,n1,apollo = 305 bodies. Log: logs/body_formula_pool_f2.log.
- Round: resume ppo_omni_v3_backup, pool_f2, need-sampling, max-share 0.25, **10M steps** (was 4M). Learning rate unchanged (raising it would likely speed up the forgetting seen in 5.35-5.37). No stance penalties: the earlier stagger penalty (formula_v3, spread-pen) made things worse.
- Log: logs/ppo_bigpool_v1.log.
- End of training: asimov 40.0 s at d 1.0, g1fast 30.8 s at d 0.6, h1 27.4 s at d 0.6, n1 26.8 s at d 0.2, apollo 4.2 s at d 0.0 (0/45 stood).
- Exam (evals/exam_trained_bigpool_v1.txt), omni_v3 → bigpool_v1, still /10 · shoves /20:
  - asimov 10 · 17 → 10 · 18
  - g1 10 · 15 → 9 · 13
  - h1 8 · 13 → 9 · 17
  - n1 10 · 3 → 10 · 11
  - apollo 4 · 0 → 8 · 0
  - totals (5 trained): still 42 → 46 /50, shoves 48 → 59 /100
  - berkeley (not trained): 6 · 9 → 10 · 8
- **First round to beat omni_v3 overall.** It is the new best policy. Big gains: n1 shoves (3 → 11) and h1 shoves (13 → 17). Apollo now mostly stands still but still survives no shoves. g1 is slightly worse.
- Study (logs/study_episodes_bigpool_v1.log; pool_f1, 40 episodes each), stood the full time, no_berkeley_v1 → bigpool_v1: asimov 27 → 24, g1fast 33 → 30, h1 13 → 29, n1 20 → 29, apollo 0 → 4. Apollo's falls: mostly left (18/36) and mostly early (22 within 3 s). Its left foot lifts first in 24/36 falls, and failing episodes spend 53% of the time on one foot.
- Reading: more body variety plus longer training fixed the forgetting seen in 5.35–5.37. Apollo is still the weak robot. It falls in the first seconds by stepping, not from shoves.

### 5.39 More focus on Apollo (ppo_apollo_focus_v1)
User decision (2026-12-06): another round with a little more focus on Apollo.
- New ppo_direct options: `--focus apollo --focus-share 0.35` give Apollo a 35% data cap, while the others stay capped at 0.25. With the last round's survival times the split is asimov 4%, g1fast 16%, h1 22%, n1 23%, apollo 35% (was 4/20/25/25/25).
- Round: resume ppo_bigpool_v1_backup, pool_f2, need-sampling, 10M steps. Everything else is the same as 5.38.
- Log: logs/ppo_apollo_focus_v1.log.
- End of training: asimov 40.0 s at d 1.0, g1fast 19.2 s at d 0.5, h1 24.9 s at d 0.6, n1 14.2 s at d 0.0, apollo 3.5 s at d 0.0 (0/87 stood).
- Exam (evals/exam_trained_apollo_focus_v1.txt), bigpool_v1 → apollo_focus_v1, still /10 · shoves /20:
  - asimov 10 · 18 → 10 · 13
  - g1 9 · 13 → 9 · 5
  - h1 9 · 17 → 8 · 5
  - n1 10 · 11 → 2 · 2
  - apollo 8 · 0 → 2 · 0
  - totals (5 trained): still 46 → 31 /50, shoves 59 → 25 /100
  - berkeley (not trained): 10 · 8 → 8 · 0
- Study (logs/study_episodes_apollo_focus_v1.log), stood the full time, bigpool_v1 → apollo_focus_v1: asimov 24 → 21, g1fast 30 → 22, h1 29 → 23, n1 29 → 9, apollo 4 → 3.
- **Much worse everywhere, including Apollo.** bigpool_v1 stays the best policy. Extra Apollo data with no success signal mostly pulls the shared policy toward Apollo's failing behaviour, and N1 is hurt most. More data for Apollo is not the fix. It needs an easier way to first succeed (e.g. support/harness or an easier start), not more of the same.
- Why everyone got worse (one shared policy, no body ID):
  1. Apollo stood the full time in 0/87 training episodes, so 35% of each update came from episodes with nothing to copy.
  2. The policy guesses the body from motion, so changes made for Apollo apply to every robot. In failing episodes, foot lifts rose for the other robots too (H1 26 → 44 per 10 s).
  3. The others got less data (H1 25% → 16%), and unpractised skills fade, shove recovery first.
  4. As N1 fell more, its curriculum difficulty dropped from 0.2 to 0. It saw fewer of its harder bodies and fell further.
- Why Apollo itself got worse (still 8 → 2 /10):
  1. With no success, the only reward left was falling later, which it does by stepping. Failing Apollo episodes went from 73 to 94 foot lifts per 10 s and from 43% to 55% of the time on one foot. Stepping buys a second or two after a shove or bad start but ruins quiet standing, which is exactly the exam's still test.
  2. In bigpool_v1, Apollo's standing came mostly from what the policy learned on the other robots. When they got worse, Apollo lost what it had borrowed.
- Lesson: extra data helps only a robot that sometimes succeeds. Apollo needs real standing successes first (harness, or easy starts without bad poses or shoves), then extra data.

### 5.40 Reward flaw, formula bug, and a proper benchmark (2026-12-07)
**Reward flaw** (user: "this is wrong reward"). The recover reward pays about +5 per step just for being up (flat +1 alive plus always-positive terms), about 240 per second. A fall costs only -50, the same as 0.2 s of standing. So delaying a fall by any means, stepping included, pays. The step bonus `3.0 * disturbed * step_rew` gates on pelvis speed, not on a real push. A wobbling robot (Apollo) is therefore "disturbed" and earns up to +2.7 per step, a wobble → step → wobble loop. Proposed fix, not done yet: no flat alive bonus, reward quiet standing quality, step bonus only after a real push, penalty for foot lifts with no push, fall cost about equal to a few seconds of good standing.

**Formula bug** (body_formula.py). The motor step SET all 3 hip motors to the hip-pitch value and ankle-roll kp to the ankle-pitch kp. So even d = 0 "real" bodies were not the real robots:
- Apollo hip roll torque 494 → 342 Nm (hip yaw 120 → 342)
- G1 hip roll 139 → 88 Nm
- N1 hip roll/yaw 54 → 95 Nm
- Asimov hip yaw kp 80 → 150 and ankle roll kp 50 → 100
Every body in pool_f1 and pool_f2 has this, so the exam robots (real) differed from the training bodies. Apollo, trained only at d = 0, trained with 31% weaker hip roll, and it mostly falls sideways. Fix: scale each motor by its type's target/current ratio, keeping each joint's own ratio. Verified: d = 0 now matches the real robot exactly for all 5 robots, and d = 1 bodies keep the real hip roll/pitch ratios. Build accuracy was already fine (mean target-vs-got error < 1%, logs/body_formula_pool_f2.log). Also note: the ranges still include Berkeley's numbers (measure_segments.TRAIN). pool_f1/pool_f2 were NOT rebuilt.

**Benchmark** (bench.py). Method from push-recovery literature (methodology only):
- Swept push size × directions, a fixed recovery rule, and success per size.
- V80/V50 = the largest push survived 80%/50% of the time (like J80/F50 in papers).
- Bodies: bodies/bench, the real robot (d = 0) + 4 held-out formula bodies per training robot (seed 77, fixed formula, never trained on). No randomization, no bad starts. Fixed seeds.
- Quiet test: 3 × 30 s. Reports stood, pelvis sway (cm and % of L), foot touch-downs/min, time on one foot, final stance error.
- Push test: 8 directions × dv 0.2–1.6 m/s after 2 s of standing, then 6 s.
- Recovered = no fall AND, for the last 0.5 s, both feet down, tilt < 10°, pelvis speed < 0.1 m/s. Also records recovery time and steps taken.
- Scores: AUC, V80, V50, and V80/sqrt(gL).
- First run: omni_v3 vs bigpool_v1 vs apollo_focus_v1 → evals/bench_v1.txt / .json. Bodies log: logs/body_formula_bench.log.
- bench_v1 overall (25 bodies), quiet stood /75 · steps/min · push AUC · V80 · V50:
  - omni_v3: 62 · 110 · 34% · 0.14 · 0.54 m/s
  - bigpool_v1: 62 · 102 · 35% · 0.21 · 0.61 m/s
  - apollo_focus_v1: 49 · 121 · 26% · 0.10 · 0.37 m/s
- Reading: by the strict rule (must end standing still), bigpool_v1 is only slightly better than omni_v3. Its big exam gain was mostly "did not fall".
  - Even the smallest push (0.2 m/s) is recovered only 63–68% of the time.
  - In quiet standing the policies step about 100 times a minute on average. H1 variants step about 360–400/min and Apollo (omni_v3) about 300/min.
  - Stance error is 10–44 cm.
  - Apollo push success is 2–10%.
  - Sideways pushes are weakest (right 19–20%).
  - This matches the reward flaw: the policies learned to stay up by stepping, not to stand.

### 5.41 Reward that pays for standing properly (ppo_proper_v1)
User decision (2026-12-07): "make the reward pay for staying up properly than standing by any means". No training from scratch: continue from bigpool_v1.
- New task `recover8` (stand_env._proper_stand_reward). There is no flat alive bonus.
  - Being up earns only 0.3.
  - The main reward, 2.5, is QUIET standing: both feet down, pelvis still, feet in their proper place (no stagger), near the stand pose. It is gated by time since the last REAL push.
  - For 2 s after a real push: 0.5 for being up + the step bonus.
  - Corrective steps still pay. Penalties for sliding, jitter and effort are kept.
  - Fall penalty 200 (was 50); new `--fall-pen` option.
- ppo_direct: `--task`, `--fall-pen`. When the reward changes on resume, the return stats are reset and the critic warms up for 40 updates (actor frozen).
- Sanity check with bigpool_v1 (bench bodies, quiet, 20 s), reward per step:
  - old: asimov 5.9, n1 5.9, apollo 5.4, g1 4.7; H1 variant flailing 1.1 (645 steps/min) before it falls.
  - new: asimov 0.92, n1 0.94, apollo 0.75, g1 0.36; H1 flailing -0.43.
  - Perfect quiet standing would be about 2.8, so today's standers have room to grow. Most of what is missing is foot placement: stance error 7–21 cm, mostly stagger (one foot 5–13 cm forward), as seen in the viewer.
- First try had a stance width of 5 cm and paid ~0 even to good standers (no gradient). Widened: stance exp(-err/10 cm), pose exp(-err²/1.0).
- Pool `bodies/pool_f3`: 61 bodies per robot built with the FIXED formula (5.40), seed 0. Log: logs/body_formula_pool_f3.log.
- Round: resume ppo_bigpool_v1_backup, recover8, fall-pen 200, pool_f3, need-sampling, max-share 0.25, 10M steps. Log: logs/ppo_proper_v1.log. Judge with bench.py against bigpool_v1.
- 2026-12-07: the Mac switched off at 2.0M steps (checkpoint 2,007,040 steps, saved read-only as runs/ppo_proper_v1_part1_backup; log logs/ppo_proper_v1_part1.log). A first restart died after 1 update. Restarted from part1_backup for the remaining 8M steps; log logs/ppo_proper_v1_part2.log. Difficulty at the stop: asimov 1.0, g1fast 0.8, h1 0.7, n1 0.4, apollo 0.0 (it started at 1.0/0.6/0.6/0.2/0.0).
- Speed drops were Mac sleep on screen lock (2,200 steps/s when awake). Fixed with `caffeinate -i -s -w <pid>`. Stopped by the user at part2 5.28M steps (total about 7.3M of 10M); saved read-only as runs/ppo_proper_v1_part2_backup. Difficulty then: asimov 1.0, g1fast 1.0, h1 0.9, n1 0.6, apollo 0.0. Training survival: asimov 27 s, g1 29 s, h1 27 s, n1 20 s, apollo 5 s (0/26 stood).

### 5.42 Why ppo_proper_v1 shows mostly BAD (diagnosis, 2026-12-08)
Stopped by the user at part3 778k steps (total about 8.07M of 10M); saved read-only as runs/ppo_proper_v1_part3_backup. Log logs/ppo_proper_v1_part3.log.
- **The BAD lines over-count falls.** They list episodes that ENDED in the last 10 updates. Apollo falls every ~4 s with 25% of the data, so it alone adds 40–67 BAD lines per window, while a robot that stands 40 s adds 1–3.
- **The reward per step never rose:** about 0 from start to end of 8M steps (bigpool's recover7 was about 5).
- **Reward breakdown** (reward_breakdown.py, logs/reward_breakdown_proper_v1.log; training conditions, 20 episodes per robot):
  - The bottleneck is foot placement: stance error 16–28 cm even when standing, so the quiet factor is 0.08–0.22 and the 2.5 quiet reward pays only 0.16–0.48.
  - Training is very hard: stood 40 s asimov 12/20, g1 10/20, h1 10/20, n1 3/20, apollo 1/20. Falls are on harder bodies (d about 0.6 vs 0.35 for stands).
- **Apollo isolation** (real body, 10 × 20 s, stood the full 20 s):

  | Condition | bigpool_v1 | proper_v1 |
  |---|---|---|
  | Clean, no pushes | 7/10 | 0/10 (falls in about 5 s) |
  | Pushes only | 0/10 | 0/10 |

  With pushes, even bigpool falls in about 6 s: one push (up to ~0.7 m/s with height scaling) is enough. Apollo never gets a success to learn from.
- **Bench** (evals/bench_proper_v1_8M.txt), bigpool_v1 → proper_v1: quiet stood 62 → 55 /75, steps/min 102 → 137, push AUC 35 → 26%, V50 0.61 → 0.38 m/s.
  - **What worked (posture):** real G1 stance error 32 → 8 cm and steps/min 66 → 5. Real H1 37 → 13 cm and 8 → 3 steps/min, with V80 0.0 → 0.8. Asimov 18 → 12 cm.
  - **What got worse:** push recovery, especially big pushes (1.0 m/s: 30 → 17%). Real N1 stood only 1/3 (3/3 before). Apollo got worse (steps/min 7 → 179 on its real body).
- Reading:
  1. The new reward does teach proper standing to robots that can already stand.
  2. It makes recovery worse: after a push, being up pays only 0.5 for 2 s, while settled quiet standing pays up to 2.8, so steps that save the robot pay too little.
  3. Apollo (25% of the data, ~0 successes) and too-hard training conditions (frequent pushes + bad starts + randomization + bodies up to d 1.0) keep most episodes failing, which drowns the signal.
- Fix ideas:
  - (a) Pay more for being up during recovery, and for longer (e.g. 1.0 × up for 3 s after a push).
  - (b) Take Apollo out of training for now, or give it the harness, so it stops pulling the shared policy.
  - (c) Cap the curriculum difficulty (e.g. 0.6) until robots stand reliably, and use fewer or gentler pushes early.

### 5.43 Reality-gap test without a robot (realgap.py, 2026-12-08)
User: "How can we check the real world usefulness of our policy but i dont have the physical robot" → "try these now".
- realgap.py tests 10 bench bodies (real d = 0 + one held-out variant per robot), 2 × 20 s quiet + 8 directions × 0.4/0.8/1.2 m/s pushes, with the bench recovery rule. Each condition is compared with clean:
  - sensor noise; a body-velocity estimate (bias ±0.1 + noise 0.1 m/s); a height estimate (±2 cm + 1 cm)
  - 20 and 40 ms delay; motor mismatch (kp ×0.8–1.2, torque −20%, joint friction)
  - +10% payload with the CoM shifted; slippery ground (×0.5); soft floor
  - another solver (PGS + pyramidal) and another integrator (Euler); all-real = sensors + velocity + height + 20 ms + motors + payload
  - Motion safety: action power above 5 Hz, time at the torque limit, max joint speed, mechanical power.
- **Observation problem found:** the policy reads EXACT body linear velocity and EXACT pelvis height (stand_env._frame), which a real robot only has as estimates.
- Results (evals/realgap_v1.txt), pushes recovered, bigpool_v1 | proper_v1:
  - clean 44% | 31%
  - sensors 25 | 19; velocity estimate 12 | 5; height 47 | 28
  - delay 20 ms 24 | 19; delay 40 ms 2 | 4
  - motors 42 | 33; payload 33 | 16; soft floor 41 | 31
  - PGS 39 | 30; Euler 36 | 20
  - **all-real 3% | 0%**; quiet stood with all-real 5/20 | 3/20
- Slippery: the first run was a test bug (only the floor was halved, but MuJoCo uses the higher friction of the two). After the fix: bigpool quiet 17 → 11 /20, pushes 44 → 42%. The proper_v1 rerun was interrupted after 5 bodies (evals/realgap_v1_slippery.txt).
- G1 depends on simulator details: bigpool G1 pushes clean 48% → PGS 8% → Euler 0%.
- Motion safety (clean): 25–57% of action power is above 5 Hz (jittery; real motors would buzz and heat). Max joint speed reaches 22 rad/s on G1. Torque saturation is low (≤3%) except in falls.
- Reading: **not deployable yet.** The two biggest killers are the body-velocity estimate (−32 points) and delay (−20 at 20 ms, −42 at 40 ms), then sensor noise (−19). Robust to: height noise, motor mismatch, soft floor, solver (except G1).
- Fixes for the next training (can resume, observation size unchanged):
  - Feed a noisy, biased velocity estimate (or zero) and a noisy height in the same slots.
  - Train with sensor noise and a random 0–40 ms delay.
  - Add an action-smoothness term or filter against >5 Hz jitter.
  - Randomize solver/contact settings.

### 5.44 Training with imperfect data (ppo_real_v1)
User decision (2026-12-08): "add these imperfect-data and lets train a round". Goal: stand AND recover from shoves even with imperfect data; bigger body pool.
- **Imperfect data in training** (stand_env.set_reality, same flaws as realgap.py). Each episode draws its own amount of each flaw, up to the current level:
  - sensor noise; a biased + noisy body-velocity and height estimate
  - 0–40 ms command delay
  - per-motor stiffness ±20%, torque −20%, joint friction
  - +10% payload with a CoM shift
  - sometimes slippery (×0.5 grip) or soft ground
  - 15% another solver (PGS), 15% Euler integrator
  The flaws are restored every episode and re-applied after mid-episode body changes. Level ramps 0 → 1 over the first 30% of the run (`--reality 1 --reality-ramp 0.3`).
- **Apollo ladder** (`--ladder apollo`). Apollo starts easy: no pushes, normal start, exact body, no imperfect data. Its ladder goes +0.1 when > 60% of its recent episodes reach full length (−0.1 below 30%). The ladder scales pushes, bad starts, randomization and imperfect data. The other robots are unchanged.
- **recover9 reward:** recover8 with stronger recovery. Free for 1.5 s after a push (was 1 s), quiet standing ramps in over 1.5 s, and being up while recovering pays 1.5 (was 0.5). This answers 5.42: recover8 made push recovery worse.
- **Pool** `bodies/pool_f4`: 121 bodies per robot (was 61), 605 total, fixed formula, seed 2. Log: logs/body_formula_pool_f4.log.
- **Round:** resume ppo_bigpool_v1_backup (best on bench and realgap), recover9, fall-pen 200, pool_f4, need-sampling, max-share 0.25, 10M steps; critic warm-up because the reward changed. Log: logs/ppo_real_v1.log. smoke_reality.py passed: flaws reset exactly; Apollo at ladder 0 gets no pushes or flaws.
- Judge with bench.py + realgap.py against bigpool_v1.

### 5.45 ppo_real_v1 broke at about 1.1M steps: simulation blow-up (2026-12-08)
- The value loss went to 0.000 at about 1.1M steps, and the saved reward scale (return variance) was 8.4e15. Cause: the Euler integrator in the imperfect-data mix blows up. Joint speeds reached 4e7 rad/s and one step gave a reward of -1.3e6, which wrecked the reward normalization so all later rewards counted as ~0.
- Fixes in stand_env:
  - Euler removed from training (PGS stays, 30% × level).
  - Guard: non-finite or > 100 rad/s → ends as a fall with the normal fall penalty, and the observation is cleaned.
  - Re-test with Euler forced: worst step -201 (a normal fall).
- ppo_direct `--reset-return-stats`: on resume, drop the saved reward scale and warm the critic up again.
- Apollo finding (not applied to this run): training exploration noise alone knocks the clean Apollo over. bigpool_v1 on clean Apollo stood 4/10 with no noise, 0/10 with noise 0.05 or 0.146. `--noise-scale apollo:0.15` was added to ppo_direct but is NOT used in this resume (the user asked to only resume).
- Resumed (user: "only do that resume the training"): from runs/ppo_real_v1_part1_backup (1,556,480 steps, read-only; log logs/ppo_real_v1_part1.log) for the remaining 8,443,520 steps with --reset-return-stats. Same settings otherwise. Log: logs/ppo_real_v1_part2.log. The imperfect-data level ramps again from 0 because the step counter restarts.

### 5.4 Zero-shot transfer (before training on the new body)

| Policy → new body | Result |
|---|---|
| stand_v3 (Asimov) → G1 | 1.2 s, 10/10 fell (= PD only) |
| mixed_v1 (Asimov+G1) → H1 | 1.4 s, 10/10 fell (= PD only) |

---

## 6. Observations & learnings

1. **PD alone can't hold a crouch.** On every robot the stand pose under PD falls in 1–4 s: the knees sag and the
   centre of mass drifts behind the heels (multi-link inverted pendulum). The policy's job is active balance.
2. **Stepping helps but is bounded.** Pure ankle/hip balance can only absorb roughly ≤0.3–0.4 m/s
   (capture point ≈ v·√(h/g) vs ~8 cm of foot in front of the ankle). The `recover` reward (v3) roughly doubled
   survival at 1.0–1.4 m/s on Asimov. Nothing survives 1.8 m/s yet.
3. **Zero-shot transfer across bodies is zero.** Different height, torque, ankle stiffness and CoM (G1 arms forward)
   break a single-body policy completely. But fine-tuning from a previous body is fast (G1 learned to stand in ~1.2M
   steps; H1 in <1M steps — earlier bodies make later ones faster).
4. **Sequential single-body training causes catastrophic forgetting**, worst between G1 and H1:
   H1-only training broke G1 standing **twice** (h1_v1: G1 4.7 s; h1_v2: G1 4.2 s) even when starting from a general model.
   G1-only training kept Asimov standing but lost hard-push recovery.
5. **Joint (mixed) training fixes forgetting fast** — forgotten skills come back in ~0.5M steps (mixed3_v1 restored G1).
6. **Hidden body randomization (mixed3_v3) was the best single improvement for generality**: Asimov 1.0 m/s
   7→3 falls; every body (including unseen ±25% variants) stands with no pushes; G1 slightly better everywhere.
   H1 did not benefit.
7. **No-body-ID trade-off:** reweighting which body gets more envs just moves performance between bodies
   (mixed3_v4: H1 up, Asimov/G1 down). H1 (no ankle roll, 3 cm feet) and G1 (wide feet, ankle roll) want different
   balance strategies; the policy must infer which body it is from motion alone, so it hedges. This is the main limit now.
8. **A short observation history alone did not break the trade-off** (run 12). The policy learned to use the
   extra frames, but within 10M steps the balance between bodies just moved again (G1 up, H1 down).
   Possible reasons: 0.08 s of history is short for identifying a body; the 256-unit first layer now has 5× the
   inputs; or the bodies genuinely need conflicting strategies and the network needs more capacity/time.
9. **Muscle feel + 0.5 s memory (run 13) helped a little, unevenly.** The bodies *are* distinguishable from effort,
   but within 10M steps the policy did not turn that into body-specific reflexes strongly enough to break the
   trade-off. Next lever is probably a teacher–student (RMA) setup, where the body-specific reflexes are learned
   first with privileged info and the student only has to learn to recognise the body.
10. **RMA teacher–student (runs 14–15) gave the best balance so far.** The student recognises the body from feel
   (it matches the teacher), and the H1 gained a lot without the G1 collapsing. But the teacher itself — with perfect
   body knowledge — is only modestly better than mixed3_v3, so the remaining limit is capability, not recognition.
11. **Lifting the leg-range cap was worth more than every perception change combined** (runs 16–17). Measure first:
   the "always at the cap" check took one minute and pointed straight at the bottleneck. Widen a cap gradually when
   the policy is saturated against it.
13. **A saturation signal is only meaningful the first time.** At ±0.25 rad, "always at the cap" pointed at the real
   bottleneck (huge gain). At ±0.5 rad the same signal reflected PPO's bang-bang habit; widening hurt G1 (runs 20–21).
12. **Small evals mislead.** With 10 episodes/cell, mixed3_v3's Asimov score was ~2.5 s too high and suggested a
   regression that wasn't there. Paired seeds + 50 episodes give ±1.5–2 s CIs at ~1 s per episode on this Mac.
13. **Engineering notes**
   * On this M1: ~1.8–5.4k env steps/s depending on body mix (H1 fastest, G1 slowest). A running MuJoCo viewer or
     TensorBoard can cut training speed by 3×.
   * MuJoCo's `noslip` solver was not the bottleneck (no speedup when disabled).
   * macOS: use `mjpython` for `play.py` (passive viewer); give `mujoco.viewer --mjcf=` an **absolute** path.
   * zsh does not word-split `$VAR` — pass multiple run dirs literally to `evaluate.py`.
   * Python prompts "find devices on local networks" for TensorBoard — not needed, deny is fine.
   * **Bug found 2026-11-26 (fixed in train.py):** `VecNormalize.load()` keeps the action/observation spaces pickled
     with the run it was saved from. Resuming passed those to PPO, so `--action-limit 2.0` silently stayed at ±1
     (SB3 clips actions to the model's action space). Every saved model reports ±1, and evaluation clipped to ±1 too,
     so measured numbers are valid — the "bigger steps" range simply never took effect.
   (Referred to as §6.8 above; it is in the engineering-notes item of §6.) Fixed by setting
     `venv.action_space = venv.venv.action_space` after loading. A future run with a real ±2 range is untested.

---

## 7. Known limitations

* Simulation only; Asimov PD gains are guesses; no actuator latency, sensor noise or delay modelled.
* Body randomization does not change limb lengths (no re-compilation per episode).
* 10 episodes per eval cell → noisy at hard pushes.
* Policy is standing / push-recovery only — no walking, no velocity commands.
* No ONNX export yet.

---

## 8. Ideas for next session

0. *(Tried: run 12, 5-frame history — no gain (§5.5); run 13, muscle feel + 0.5 s encoder — modest/uneven (§5.6).)*
0b. *(Done: RMA teacher–student, runs 14–15 — best balance so far, §5.7.)*
0c. *(Done: real ±0.5 rad range — runs 16–17, biggest gain so far, §5.8.)*
0e. *(Done: harder pushes, runs 18–19, §5.10 — G1/H1 better, Asimov flat.)*
0f. *(Tried: hip yaw + knees ±0.75 rad, runs 20–21 — negative result, §5.11.)*
0d. *(Done: 50-episode paired evaluation, §5.9 — use `eval_stats.py` for every future comparison.)*
1. **Long balanced run** from `mixed3_v3` (best all-rounder) — 2/2/2 envs, randomization on, 10M+ steps.
1b. **Longer history / recurrent policy** (e.g. 25–50 frames ≈ 0.5–1 s, or SB3-contrib RecurrentPPO) — a longer window
   is more likely to reveal which body it is.
1c. **Real ±0.5 rad action range** now that the resume bug is fixed (`--action-limit 2.0` actually applies) — may help
   stepping/recovery at 1.0+ m/s. Changes the action meaning, so start with gentler pushes.
2. **Body-description inputs** (stand height, mass, has-ankle-roll, foot width), zero-initialized so training starts
   exactly at the current policy — the change most likely to lift all three at once (user preferred not to, so far).
3. **Policy with history** (stack last N observations or an RNN) — lets it identify the body implicitly from a
   short history, without a body ID.
4. **More eval episodes** (50/cell) for less noise; add a "1.0 m/s, varied" leaderboard.
5. Sim-to-real prep: actuator latency, observation noise, ONNX export for Menlo's humanoid-policy-viewer.
6. Walking: imitation of `asimov_1_walking.npz` from menloresearch/asimov-1-amp (check licence first).

## 5.46 ppo_real_v2 — imperfect data only once a robot stands (2026-12-08)
ppo_real_v1 (resumed) stopped at 2.15M: imperfect data ramped by step count (0.84 by 2.1M) while robots
still fell (episodes ~10 s, Apollo 0/51). Start point was also the already-damaged real_v1 checkpoint.
Changes:
- Imperfect data is now per robot and success-gated: >80% full episodes raises whichever is behind
  (shoves = difficulty, or data +0.1), <40% lowers whichever is ahead. --reality-ramp removed.
- Start from ppo_bigpool_v1_backup (best stander), task recover9, fall penalty 200, pool_f4 (605 bodies).
- Apollo exploration noise x0.15 (--noise-scale apollo:0.15) plus the ladder.
Smoke (11 updates): survival 24 s (was 10 s), Apollo 2/6 stood 40 s (was 0/51).

## 5.47 Why Apollo fell in real_v2, and ppo_apollo_stand_v1 (2026-12-08)
Results of real_v2 (§5.46) vs bigpool_v1. Bench: quiet stood 48/75 vs 62/75, push AUC 29% vs 35%, Apollo quiet 0/15
vs 14/15; asimov/g1fast/h1/n1 quiet 48/60 both. Reality gap: lower push recovery in every condition that was applied.
Eval bug: the motors/payload/slippery/softfloor/physics rows equal clean because `_reality_model` reset the body each
episode and wiped realgap.py's edits. Fixed in stand_env.py (restore only what imperfect data itself changed; also
removed the unused Euler branch). Training was not affected.
Apollo check (scratch script, ladder-0 conditions, 8 x 20 s, real body | pool_f4 body):
- bigpool_v1: no noise 6/8 | 7/8 stood; noise 0.022 5/8 | 2/8; noise >= 0.05 0/8. Apollo stands, but the training
  noise (0.146) knocks it over, so it never gets a success to learn from.
- real_v2: 0/8 | 1/8 even with no noise (falls in ~2 s). The run broke Apollo.
New run ppo_apollo_stand_v1: from bigpool_v1, recover9, no imperfect data, harness apollo:0.5 fading 0.05 per step,
Apollo noise x0.3, Apollo share up to 35%. New `--until-stands apollo`: stops once Apollo stands 40 s in >= 80% of
its last 40 episodes with no harness. Smoke (10 updates): Apollo 3/3 stood with the harness.
Result (15M, never stopped early): the Apollo harness stayed between 0.30 and 0.38 the whole run, so Apollo never
trained without help. Bench (evals/bench_apollo_stand_v1.txt), bigpool_v1 -> apollo_stand_v1: quiet stood 62 -> 49/75,
push AUC 35 -> 26%, V50 0.61 -> 0.35. Apollo quiet 14/15 -> 0/15 with stance 83 cm (feet splay = leans on the
harness). g1fast quiet 11 -> 15/15, asimov 15/15 both, h1 7 -> 6/15, n1 15 -> 13/15. bigpool_v1 stays best.
Lesson: a lift harness teaches Apollo to hang in it (third time). Next: an Apollo-only teacher from bigpool_v1, then
distill it into the one policy.

## 5.48 ppo_apollo_only_v1 — Apollo trained alone (teacher) (2026-12-08)
From bigpool_v1, Apollo bodies only (pool_f4, 121), recover9, fall penalty 200, no harness, ladder apollo (starts
with no shoves / bad starts / randomization, climbs on >60% success), Apollo noise x0.1, up to 8M steps.
`--until-stands` now also needs the ladder at 1. Smoke (noise x0.15): 5/55 episodes stood 40 s at the start.
Plan: once Apollo stands, distill it into the one policy, with bigpool_v1 as the teacher for the other 4 robots.
Result (8M, no early stop): failed. The Apollo ladder never left 0 (0.1 -> 0 three times), about 7-10% of episodes
stood 40 s, and mean survival fell from 15.6 s to ~5.5 s.
Cause found: policy steps far too big. Mean KL per update 0.21 vs target 0.01 (apollo_stand_v1 0.018, real_v2 0.033).
The noise scale shrinks Apollo's sigma 10x but the actor learning rate stayed 5e-5, so each step is ~10x too big
relative to sigma and the KL early stop fires after the first minibatch with KL already 13x over. The same effect
(scale 0.15, 25% of samples) explains Apollo breaking in real_v2.
Fix to try: --lr-actor scaled with the noise (1.5e-5 at x0.1, KL ~ step^2 -> ~0.01).

## 5.49 ppo_apollo_only_v2 + Apollo balance geometry (2026-12-08)
4M round on Apollo only, from ppo_apollo_only_v1_backup (user's choice), same setup but --lr-actor 1.5e-5 (fixes the
20x-too-big steps of §5.48).
Body check (start pose, real robots; support = sole contact spheres; CoM height h):
robot   CoM vs foot centre  foot length/h  foot width/h  back margin/h
asimov  -3.3 cm             0.28           0.38          0.09
g1fast  +0.8 cm             0.29           0.40          0.15
h1      -5.8 cm             0.33           0.40          0.10
n1      -1.0 cm             0.35           0.45          0.16
apollo  -1.8 cm             0.23           0.31          0.09
Apollo has the smallest support base for its height (tall CoM 0.94 m on 22 x 30 cm feet). The CoM is not far back
when still, but Apollo mostly falls BACKWARD (§5.47 check), matching the user's "heavy back + narrow stance" idea.
Possible fix if v2 fails: a wider Apollo stance in its start / nominal pose.
Result (4M): failed. Steps now the right size (mean KL 0.017), but Apollo stayed at ladder 0, ~7% of episodes stood
40 s, survival 5.5 -> ~6.5 s. Check (8 x 20 s, no shoves): real body 0/8 at every noise level (bigpool_v1: 6/8 with no
noise), pool bodies 1-2/8. Falls mostly BACKWARD (real body, no noise: 7 of 8).
apollo_only_v1 damaged Apollo and 4M at the right step size did not repair it. Next: start again from bigpool_v1 and
fix the backward tip (wider stance / CoM over the feet in Apollo's start pose).

## 5.50 Apollo stance (wider, weight forward) + ppo_apollo_stance_v1 (2026-12-08)
New `stand_env.set_stance` / `ppo_direct --stance` (saved in config; bench.py, realgap.py, play.py apply it): per-robot
radians added to the stand keyframe, both legs (right mirrored), moving start pose, action centre and pose reference.
Probe (Apollo stand keyframe): hip_roll+ankle_roll 0.05 -> feet centres 23 -> 30 cm apart, soles stay flat;
hip_pitch +0.05 / ankle_pitch -0.05 -> CoM vs foot centre -3.3 -> +0.2 cm. Full forward shift was too much for
bigpool_v1 (0/8, falls forward in 1.6 s).
bigpool_v1 on Apollo, 8 x 20 s no shoves, stood (no noise | noise 0.022), real body / pool bodies:
  old stance                                 6|5 / 7|2
  stance 1 roll 0.05                         6|6 / 4|4  (falls back)
  stance 2 roll 0.05 + pitch 0.02 forward    5|7 / 3|4  (falls split fwd/back)
  stance 3 roll 0.03                         6|6 / 6|4
Picked stance 2. Training smoke (Apollo only, noise x0.15): 14/39 stood 40 s (was 5/55), ladder 0 -> 0.1 at once.
Run: from bigpool_v1, Apollo only, recover9, --lr-actor 1.5e-5, noise x0.15, ladder, --until-stands, 6M steps.
Result (6M, steps the right size, mean KL 0.013): no gain. Ladder reached 0.3 once, ended at 0. Training stood-40-s
share fell 36% -> 17%, survival 18 -> 14 s. Check with the stance (8 x 20 s, no shoves, stood no noise | noise 0.022):
real 6|1, pool 4|3 (bigpool_v1 with the same stance: 5|7, 3|4). The stance helps bigpool_v1 a little; 6M of PPO on
Apollo does not improve it.
Motors are not the cause: Apollo in body units (M g L) hip 0.47, knee 0.46, ankle 0.21 torque, ankle kp 0.127, all
inside the training robots' range (H1 stands with ankle torque 0.09 and kp 0.09).

## 5.51–5.59 Apollo, Google's Apollo setup, and flat feet (2026-12-09 – 2026-12-12)
All runs: shared policy, 5 robots (asimov, g1fast, h1, n1, apollo), recover9, lr-actor 1.5e-5, gamma 0.995, Apollo
noise x0.15, `preflight.py` before every run. Checks are on held-out bodies / the plain models; bench.py alone is not
trusted (it disagreed with the player for Apollo).

**Fixes kept:** stance cache keyed by body name (id reuse gave bodies the wrong keyframe); critic warm-up whenever a
reward/setting in `ppo_direct.VALUE_KEYS` changes (skipping it gave first-update KL 0.26–0.44); `preflight.py`
(start pose on the floor, standing pays, standers > fallers, no stepping pay; prints each robot's sole tilt).

**What did not work (code left in, off by default):**
- Google DeepMind MuJoCo Playground Apollo setup (`"_motors": "playground"`: their PD gains, no passive joint damping,
  bent knees): Apollo fell in 1.2 s all 1M steps; knees sag 0.3 rad under kp 200. Their own policy (apollo_policy.onnx,
  run in numpy) stands 30 s still and takes 1–2 shoves of 0.6 m/s. Their trick is bent, springy knees, not CoM placement
  (both keep the CoM ~5 cm behind the sole centre). All our robots lock their knees straight.
- `--knee-bend` bonus (0.5/step): knees stayed straight. A pay cut made G1's standing pay < 0.
- `--push-calm apollo:8:5` (no shove in Apollo's first 8 s, >= 5 s apart): no Apollo gain; stage 2 after
  standing-only made Apollo worse (stood 2/16 vs 8/16 in training conditions).
- Standing-only for Apollo (`ppo_shared_standfirst_v1`, 2.83M of 3M; laptop slept): foot taps 190 -> 62/min,
  Apollo 8/16 stood — the best Apollo base so far.
- Grippier floor (friction 1.5, viewer only) made Apollo stand 2/2 — its falls involve slipping on rolled feet.

**Flat feet (the current focus).** Robots stood on the outer edges of their feet (sole tilt from flat: N1 27°,
Apollo 16/8°, G1 12–14°; only ~2 of 4 sole points down). Flat-feet bonus alone (`--flat-feet 5 --flat-w`, up to
3.0/step, with `--up-w 0.2 --quiet-w 1.5`) changed nothing. Per-robot ankle limits / soft ankles were removed (not one
general rule). Kept: built-in **foot levelling**, the same on every robot (`--foot-level 0.1 --foot-cap a:b
--foot-cap-ramp N`): while a foot touches the floor, its ankle joints are turned (through the foot's rotational
Jacobian) so the sole lies flat; offset capped, anti-wind-up when an ankle lags its target > 3°.
Results (plain models, levelling 0.1, 3 x 10 s, sole tilt L/R):

    run              asimov    h1        n1         g1fast            apollo
    standfirst (off) 0.4/3.7   3.3/5.4   29/29      13/17             20/13
    level_v1 cap .5  0.1/0.0   2.7/3.1   0.5/0.4    falls             9/9, 0/3
    level_v2 cap .15 0.3/0.4   2.7/3.5   13.5/8.3   23/26, 2/3 stood  5.1/2.6, 2/3
    level_v3 +antiwu 0.2/0.5   2.1/4.1   0.7/2.3    falls             9/10, 1/3
    level_v4 ramp    0.1/0.1   1.0/0.8   0.7/3.4    falls             29/36, 0/3

G1's policy balances by pushing ankle roll to its ±0.26 rad limit; once the levelling cancels it, G1 falls in ~2 s
and gets no standing practice (collapsed early in v1, v3, v4). Apollo the same.

**Resume here (2026-12-12):** flat feet done for asimov, h1, n1 (`ppo_shared_level_v4`). Open: G1 and Apollo on
flat feet. Next step proposed: 1-min physics test — hold G1/Apollo in the stand pose with motors only, levelling off
vs on — to see whether their models can stand on flat feet at all (G1's sole points are only 6 cm apart sideways);
else harness while the levelling grows. After feet: every robot stands with one foot forward (from the start of
training). Also open: delete the code of the failed ideas above.

## 5.60–5.61 New method (branch `new-method-angle-language`) (2026-12-14)
Kept separate from the old method: all on branch `new-method-angle-language`, every new piece an opt-in flag (off by
default), `main` unchanged.
**Method:** a NEW policy from random weights (`ppo_direct --fresh`). Common angle language (`--angle-language`): the
policy sees every joint as an absolute angle, 180 deg = straight, same on every robot. Every robot's stand pose = its
ideal pose (`stand_env.ideal_stance()`: knee 17 deg, pelvis level, soles flat, ankle so the CoM is over the middle of the
soles; computed from the model only, so it works for unseen robots). Roll-only foot levelling (`--foot-level-roll`),
flat-feet pay 3.0, up 0.2, quiet 1.5, no shove in each robot's first 8 s.
Results (3 starts x 10 s, no shoves; `check_robots.py runs/X`):

    run                                   asimov g1  h1  n1  apollo | r1  t1  op3 h1_2 h2  adam | total
    level_v4 (old method)                  3     0   3   3   0      | 0   2   0   0    0   0    | 2/9 unseen
    ppo_newmethod_v1 (4M, from scratch)    3     1   3   3   3      | 3   3   3   0    0   0    |
    ppo_newmethod_v2 (+6M)                 3     3   3   3   3      | 3   3   3   0    0   0    | 8/11  BEST
    ppo_proc_v1 (+5M, random bodies only)  3     0   0   3   0      | 3   3   3   0    0   0    | 5/11

newmethod_v2: flat feet on every robot (< 2 deg), knees bent 21–28 deg, left/right legs matching (no one-foot-forward).
**Why H1-2, H2, Adam Lite fall:** H1-2/H2 hip/knee/ankle stiffness (body units) is below every training body (they
drift forward-right ~2 cm/s, motors only 20–50 % loaded); Adam Lite's ankle torque 0.078 is below the pool minimum 0.091.
`pool_f4` was built from exactly the training robots' range (widen 0).
**Procedural bodies (§5.61):** `proc_bodies.py` builds humanoids from the body formula, not copies of any robot
(17 numbers, training range widened 35 %, floor 0.5 x min, evenly spread / Latin hypercube: 60 bodies per tenth of
every range; ideal pose baked in). `bodies/pool_proc`: 600 bodies, 8–104 kg, leg 0.32–1.08 m. Training ONLY on them
(ppo_proc_v1, from newmethod_v2, stopped at 5.0M of 6M when the Mac switched off) was worse on real robots (5/11):
bodies too simple (boxes, fixed arms, one joint layout), forgets the real robots, left/right knees drift apart.
**Resume here (2026-12-14):** best = `runs/ppo_newmethod_v2`. Next proposed: train on the 5 real robots AND pool_proc
together. Scratch scripts are lost on every restart - keep tools in the repo (check_robots.py).

## 5.62–5.63 Mixed bodies, and why H1-2/H2 fall (2026-12-14 – 2026-12-15)
**ppo_mix_v1** (`scripts/train_mix_v1.sh`): continues ppo_newmethod_v2 on `bodies/pool_mix` = 605 real-robot copies
(pool_f4) + 840 generated bodies (`bodies/pool_all`: ranges from ALL 11 measured robots, `measure_all_robots.json`,
widened 25 %, 40 bodies near each robot at +-15 % + 400 spread evenly). By the user's choice H1-2, H2 and Adam Lite's
measurements are used, so no robot is strictly unseen any more. 6M steps.
Result (`check_robots.py`, 3 x 10 s, no shoves): asimov, g1fast, h1, n1, apollo, r1, t1, op3 all 3/3; adam_lite 2/3
(first time); h1_2 0/3, h2 0/3. Knees ~16-20 deg (= the ideal pose), feet flat, left/right legs matching. BEST so far.
**Why H1-2 and H2 fall** (`scripts/diag/fall_trace.py`): the body tips slowly forward; the policy pushes the ankle
harder until its action saturates (+2.0 = +0.5 rad from the stand pose, cmd +20 deg) by ~1.8 s, while the ankle
motor is only at 40-50 % of its torque limit. Their ankle stiffness is very low (H2 0.057, H1-2 0.070 x MgL per rad;
Apollo 0.127), so the +-0.5 rad command range caps their ankle torque far below the motor limit (max ~kp x 0.5 rad).
After ~3 cm of forward tip the knees give way (45-55 deg) and they fall forward.
Test (`scripts/diag/ankle_reach.py`, same policy, ankle command range x k): h1_2 0/3 -> 3/3 at x2 and x3; h2 0/3 ->
1/3 at x2; but adam_lite 2/3 -> 1/3 (x2) -> 0/3 (x3) and apollo 3/3 -> 0/3 at x3. A fixed multiplier is wrong.
**Next (proposed, not done):** one general rule for every robot - scale each joint's command range by
(reference stiffness / its own stiffness) in body units, so every robot can reach its full motor torque (H2 ankle ~x3,
H1-2 ~x2.4, Apollo/Adam ~x1.3); retrain from ppo_mix_v1 on pool_mix.

## 5.64–5.68 Command range, body recognition, fine bodies, proof run (2026-12-15 – 2026-12-16)
- **mix_v2** (`--cmd-scale`: each joint's command range x clip(ref stiffness / own stiffness, 1, 4), body units):
  H1-2 0/3 -> 3/3, but Adam Lite 2/3 -> 0/3, Apollo 3/3 -> 2/3; H2 still falls (weak ankle ROLL: 0.027 MgL).
- **Body recognition** (`scripts/diag/body_probe.py`: linear read-out of the history encoder): mix_v1 reads the 8
  standing robots within ~10 %, but H2/H1-2/Adam as ~half their mass and 2-3x stiffer. **mix_v3** (`--body-est 0.1`,
  a head predicting log mass, height, stiffness, strength): recognition on new generated bodies R2 0.6-0.7 ->
  0.86-0.89, real H2 still read as 41 kg; standing 7/11. Likely: generated bodies don't move like real robots.
- **Body factors** (`measure_factors.py` -> measure_factors.json: 11 robots in kg / cm / Nm). With the user: all
  combinations of ~51 factors = ~10^126 bodies; narrowed to body mass + payload + height, motors derived from
  (mass + payload) x g x leg length, joint limits fixed, one human body shape (legs 53 % of height; robots 48-59 %).
  Write-up (simple words): Claude Doc "Universal standing policy: what we tried and how we got here".
- **Proof run** (`scripts/train_grid_v1.sh`, `proc_bodies_grid.py`): EVERY combination over the 11 robots' range -
  312 masses (3.15-80.9 kg, 0.25) x 111 heights (51-183 cm, 1.2) x 5 payloads (0-2 kg box held in front) = 173,160
  human-proportioned bodies (bodies/pool_grid, 55 min, 0 skipped) + 605 real-robot copies; ppo_grid_v1 = 30M steps
  from mix_v1. Generated bodies survive ~15-18 s of 20 in training at full range. 11 robots: asimov, g1fast, h1, n1,
  r1, t1, op3 3/3; apollo 2/3; adam_lite, h1_2, h2 0/3 (mix_v1: 8 + adam 2/3). Proof map over the range:
  `scripts/diag/grid_map.py` (27 masses x 12 heights x payload 0/2 kg) -> logs/grid_map_<run>.json.
- 8 GB RAM: big pools now load with shared fields and pick by difficulty without a scan (stand_env.set_body_pool).
- **ppo_grid_v2** (§5.69, `scripts/train_grid_v2.sh`): 2M steps from grid_v1 + 5,772 top-heavy bodies (upper body
  x1.3 / x1.6, bodies/pool_grid_top) + `--body-est 0.1`. 11 robots: 9 stand 3/3 (Adam Lite and Apollo included, both
  first time with grid), h1_2 1/3 (5.2 s), h2 0/3 (4.0 s, was 2.2 s). BEST so far. Recognition (probe) on new generated
  bodies: height R2 0.97, knee stiffness 0.91, mass 0.74; ankle-roll force not read (-0.02). Real H1-2 / H2 still read
  as ~40 kg (67 / 71 real), ~0.8 m (1.02 / 1.04) and ~2x too stiff - standing improved without the reading improving.
- **Right-side lean** (`scripts/diag/lean_check.py`, grid_v2): pelvis tilts right on 8/11 robots (~0.6-1.2 deg); light
  robots keep 41-55 % per foot, but H1-2 puts 70 % on the right foot (CoM 6.9 cm right), Adam 64 % (3.5 cm), H2 CoM
  4.4 cm right. **ppo_grid_v3** (§5.70, `--even-w 1.5`, 2M from grid_v2): the 8 standing robots now 49-53 % per foot,
  CoM within 1 cm; but Adam Lite 3/3 -> 0/3, Apollo 3/3 -> 2/3, H2 2.5 s (was 4.0), H1-2 1/3 unchanged. The three
  heavy robots tip sideways (85-88 % on one foot before falling). grid_v2 stays the best (9/11).
- **ppo_grid_v4** (§5.71, `--mirror-w 1.0`, 2M from grid_v2; mirror.py now mirrors absolute angles as 2 - v): symmetry
  error 0.60 -> 0.007. The 8 standing robots now stand left/right even (hips within 1 deg, knees within 2 deg, 51-54 %
  per foot, pelvis roll <= 0.5 deg) and Apollo is 3/3 - the right-side habit is gone. But H1-2 and H2 0/3 at 2.2 s
  (knees sink to 31-34 deg) and Adam Lite 0/3 (2.8 s): the lean was not what drops them. grid_v2 still stands the
  most robots (9/11); grid_v4 is the cleanest (symmetric) base for walking.

## 5.72–5.73 Real H1-2/H2/Adam in training, and a fairer training process (2026-12-16)
- **ppo_grid_v5** (§5.72, `scripts/train_grid_v5.sh`, `OMNI_TRAIN_ON=h1_2,h2,adam_lite` - by the user's decision these
  three are trained on; R1, T1, OP3 stay unseen): their real models (bodies/pool_real3) + ideal_stance_8.json, 2M from
  grid_v4. 11 starts each: asimov, g1fast, n1, apollo, r1, t1, op3, adam_lite 11/11; h1_2 9/11; h2 8/11; **h1 0/11**
  (105/121; grid_v2 on the same test: 98/121 with h1 11/11). The exact H1 copy used in training failed too - the
  policy really lost H1.
- **Why one robot keeps breaking** (the pattern the user saw): training reports an AVERAGE over ~121 variants per robot
  (the exact real robot is 1 of them, so its failure is invisible), and need-based sampling starves robots that stand
  (asimov/n1 2 %, h1 19 % -> 11 %), so they slowly forget; only the LAST checkpoint was kept and only tested at the end.
- **Fix (§5.73, `scripts/train_grid_v6.sh`)**: `--exact-share 0.3` (30 % of a real robot's episodes on its exact model),
  `--share-floor 0.08` (every real robot >= 8 % of steps), `--ckpt-every 500000` + `scripts/diag/eval_ckpts.py` (each
  checkpoint tested on the 11 robots, 5 starts; best kept, no robot lost). **ppo_grid_v6**, 5M from grid_v5:
  checkpoint totals (of 55) 51, 47, 50, 52, 50, 50, 52, 50, 50, 51 - H1 swung 5/0/4/5/4/5/5/5/5/3.
  **Best = ckpt_03500000 -> runs/ppo_grid_v6_best: 52/55** (start 47): all 5/5 except apollo 4, h1_2 4, h2 4. BEST so far.

## 5.74 Phase 1 - shoves (2026-12-16)
- `scripts/diag/shove_check.py`: stand 3 s, one shove (0.3 / 0.5 / 0.7 / 1.0 m/s from front, back, left, right), stay up
  4 s = 16 shoves per robot. ppo_grid_v6_best: 42/176 survived (most at 0.3 m/s, none at 1.0).
- **ppo_shove_v1** (`scripts/train_shove_v1.sh`, 5M from grid_v6_best via runs/ppo_grid_v6_best_resume): shove ladder
  0.6 -> 1.2 m/s top speed (x sqrt(h/0.75)) over 4M, push prob 0.008, shoves from 3 s, >= 3 s apart; checkpoints
  scored on standing (5 starts) + shoves. Shoves per checkpoint (of 176): 42, 43, 39, 39, 42, 38, 39, 33, 37, 31;
  standing 50-54 of 55 (3M: 54, best standing so far). **Shove recovery did NOT improve** (it fell as shoves got
  stronger). Best by standing + shoves = ckpt_02500000 -> runs/ppo_shove_v1_best (52 + 42).
- Lessons: a resume folder needs trainer_state.pt (checkpoints now keep it); never test while training loads the
  179k-body pool (8 GB RAM runs out).
- **ppo_shove_v2** (§5.75, `scripts/train_shove_v2.sh`, 5M from shove_v1_best): `--step-recovery` (2 s free window
  after a shove, capture-point reward, cost for a grounded foot tilted > 5 deg) + `--shove-explore 1.5`, shove ladder
  0.5 -> 1.0. Shoves per checkpoint (of 176): 40, 41, 36, 36, 36, 34, 32, 40, 37, 39; standing 45-51 of 55 (apollo lost
  at 0.5M, h1 at 4.5M). **No improvement** (start 42/176, 52/55). Best = ckpt_01000000 -> runs/ppo_shove_v2_best
  (50 + 41). Foot tilt on the ground after a shove (median per robot, falls included) grew: 7-31 deg at 1M ->
  14-38 deg at 5M. Two shove runs now show the same: training shoves do not turn into recovery.
- **Shove trace** (§5.76, `scripts/diag/shove_trace.py`, shove_v2_best, 0.5 m/s): pushed from behind, asimov / h1 / h2
  never step (both feet planted, capture point 14-36 cm ahead and growing, motors often only half loaded); apollo hops
  late. Pushed sideways, robots lift the UNLOADED (far) foot; apollo / h2 then hang on one leg ~1 s while that foot rolls
  onto its edge (15 -> 45 deg) and fall. The v1 capture-point reward paid planted feet near the capture point.
- **ppo_shove_v3** (§5.76, 2M from shove_v2_best): `--step-recovery-v2` (one-off bonus when a foot LANDS, by distance to
  the capture point; cost after 0.4 s on one leg), shoves 0.4 -> 0.8 over 1.5M. Shoves 40, 37, 33, 36 of 176;
  standing 49-52. Trace at 2M: the same behaviour (no forward step, far foot lifted sideways). **No improvement.**
  Three shove runs (shove_v1-v3) agree: reward changes on top of a standing policy do not make it discover steps.

## 5.77 Phase 2 - walking, first try (2026-12-17)
- Built: walking command (forward, sideways, turn; body units) as 3 new inputs per frame (policy grown 75 -> 78 with zero
  weights, outputs identical), walking reward (track speed/turn, feet air time, flat grounded feet, no slip, smooth;
  zero command = standing reward), command curriculum 20 % -> 100 %, `scripts/diag/walk_check.py`, `play.py --walk`.
- **ppo_walk_v1** (`scripts/train_walk_v1.sh`, 5M from shove_v1_best): standing 42-53 of 55 (best ckpt_02000000: 53),
  **walking 0/44 at every checkpoint** - every robot stands still for every command (speed 0.00, ~0 steps/s). The
  command weights did grow (0.009 vs 0.06 for other inputs) but the policy never started stepping: standing still earns
  ~0.5/step under a moving command with no fall risk, walking attempts risk the 200 fall penalty, and the tracking
  reward is near zero until it already moves (sigma^2 0.003 in body units is tight). Same root as the shove runs: a
  standing policy with small exploration (std 0.14) does not discover stepping.

## 5.78–5.80 Walking v2, stepping in place, and why nothing steps yet (2026-12-17 – 2026-12-18)

* **ppo_walk_v2** (1M, stride clock + rhythm reward, std reset 0.3, fall cost 100): walking 0/44, standing 50/55 (H2
  falls at 5–7 s). `scripts/diag/walk_reward_breakdown.py` (new) showed the cause: under a walk command, standing still
  earned **+2.7/step** (rhythm +1.13 paid feet that simply stayed down, turn +0.94 paid "not turning", upright +0.47
  free, speed only +0.19), more than any attempt to move.
* **Training speed drops mid-run** (all runs): the fanless M1 Air heats up after ~2 min (2,400 → 1,350 steps/s), and
  checkpoint tests running alongside training halve it again (~500 steps/s for ~2 min after each 0.5M checkpoint).
* **§5.79 stepping in place, ppo_step_v1** (1M, `--step-only`: commands are only "stand" or "step in place"): reward
  paid only weight shift + lifting the rhythm's foot (standing still = 0). Result: **0 of 8 robots step**; H1 and H2
  standing fell to 0/3 (knees drifted from 17° to 10°: step episodes had no pose terms). Random action noise only lifts
  a foot ~1 mm, so the lift reward was never found.
* **§5.80 step reward v2** (written, not trained): alive +1, a dense swing-leg guide (hip+knee of both legs follow the
  rhythm's pose: swing knee +0.4 rad sin-shaped, hip −half, in the common angle language), −1.5 × weight still on the
  swing foot, lift up to +1.5. Breakdown on walk_v1_best: standing still ≈ +1.3/step; a scripted leg bend on top of the
  standing policy falls (the policy doesn't move its weight first) → plan: train with the support harness that fades out.
* README (branch new-method-angle-language): new-method section on top with pictures (`make_images.py`).

## 5.81 Stepping v2 with a support harness: still no steps (2026-12-22)

* **Harness bug fixed** (`_apply_harness`): the explicit anti-tilt damping was unstable on robots with a light pelvis
  (damping x dt / inertia: g1 24, h2 15, adam_lite 13, r1 4, apollo 2.2; limit 2), so the harness itself threw h2 over.
  Now semi-implicit, one formula for all: 8/8 training robots stay up in it (6 s, 1 start).
* **Harness fading** in `--step-only` now needs survival AND > 60 % of the asked steps made (was survival only).
  Weak point: training noise alone scores 40-50 % on g1 / h2 / adam_lite, so g1 and h2 faded (to 0.6-0.7) without stepping.
* **ppo_step_v2** (`scripts/train_step_v2.sh`, 1M from walk_v1_best, harness 1.0 on all): **0 of 8 robots step**, with or
  without the harness. Standing without it fell to **17/33** (h1, apollo, h1_2, h2, adam_lite 0/3). Do not build on this run.
* Why: the trained knees do not follow the rhythm at all (0-1 deg of motion, h2 3 deg; 23 deg asked). Standing was
  probably lost because the harness also held the robots during "stand still" commands (not tested separately).
* Reference: walk_v1_best + a scripted leg bend: 0/8 falls in 6 s with the harness at 1.0, 8/8 fall in 1.7-5.3 s without.

## 5.82 Harness reworked and tested, no training (2026-12-22)

`scripts/diag/harness_check.py`: stand 3 s, step 4 s, stand 3, step 4, stand 3; walk_v1_best + scripted leg bend, 11 robots x 3 starts.

| Harness | Stayed up | Steps made (robots x feet) |
|---|---|---|
| off | 6/33 | - |
| on only while stepping, 0.5 s timed release | 13/33 (0 falls while stepping; all falls after release, bodies 20-47 cm off their feet) | - |
| + let go only when settled (2 s at most) | 18/33 | - |
| + pull the body back over its feet | 28/33 | 225 (weight stuck on both feet: h1 1/51, n1 2/63) |
| + that place sways over the standing foot with the rhythm | 26/33 | 344 |

* Support is exactly 0 N while standing (after release). Falls left: r1 3/3 and apollo 2/3 after release, g1 2/3 (1 while stepping).
* Weight share on the swing foot is 1-26 % on both sides (6 robots checked), so the shift works; on h1, n1, h1_2 the right toe still drags.
* The toe drag comes from the untrained policy fighting the motion: leg bend + harness with NO policy steps cleanly and
  evenly on asimov, h1, n1, h1_2 (swing foot 0-2 % of the weight, 0-8 % floor contact, 0.9-1.7 cm lift, left = right).
* **Correction (`scripts/diag/com_shift.py`): the harness does NOT yet shift the CoM properly.** The feet unload because the
  harness pulls sideways (up to 7-19 % of the weight), not because the CoM is over the standing foot. With the policy the CoM
  sways only 0.1-2.7 cm (a simple stepping pendulum needs about 1.7-4.6) and about a quarter stride late (0.17-0.29 s; h2 half
  a stride), so at mid-swing it is about 0 (-0.9 to +0.1 cm). Cause: the spring-damper lags behind its moving target.

## 5.83 Built-in step table, pitch only (2026-12-22)

* `set_step_motion(True)`: on "step", the controller itself bends the lifting leg, same table for every robot (user's idea: angles
  per moment, 180 = straight): hip / knee / ankle 171 / 163 / 81 -> 154.5 / 130 / 64.5 at the top, added to each robot's own stand
  pose; standing leg unchanged. Roll and yaw are never moved by the table; the policy still can. Off by default.
* `scripts/diag/step_table_check.py` (walk_v1_best, 8 training robots, 1 start, up to 6 s stepping, no training):

| Policy | Harness | Stayed up | Steps made |
|---|---|---|---|
| off | on | 8/8 | 163/165 |
| on | on | 8/8 | 99/113 |
| on | off | 0/8 (fall after 0.9-2.1 s) | - |

* Policy off + harness: feet lift 1.3-4.6 cm, left = right within 0.1 cm, sole tilt 2-6 deg. Apollo's knee reaches only 145 (130 asked).
* The CoM still stays near the middle (-0.3 to +1.3 cm toward the standing foot): pitch alone cannot move the body sideways.
* Not wired into ppo_direct.py yet. Picture: `scripts/diag/step_table_picture.py`.

## 5.84-5.85 Step table in training, and a big bug in the generated bodies (2026-12-22)

* **Bug: the legs of every generated body were almost locked.** `proc_bodies.py` / `proc_bodies_fine.py` wrote joint limits in
  radians, the MuJoCo compiler read degrees: knee limit 0-2.4 deg instead of 0-136 (25/25 sampled of the 178,932 `g_m*` bodies in
  pool_proof_real; the copies of real robots 0/126). All earlier runs that used generated bodies trained on such legs. Found because the new "steps"
  counter showed 0 % for `proc`.
* Fix: `fix_joint_limits()` repairs them when a body is loaded (no rebuild); the generators now set `compiler.degree = False`.
  Checks: `scripts/diag/check_joint_limits.py`, `step_table_bodies.py` (4 bodies: 0 % -> 100 % of steps, policy off + harness).
* Standing still holds with free knees (`generated_bodies_check.py`, 40 random grid bodies, 10 s): grid_v6_best 40 -> 39/40,
  walk_v1_best 40 -> 40/40; knee bend while standing 4 -> 13-15 deg. The tests on real robots never used these bodies, so those numbers stand.
* TODO: the paper / README should mention it (bodies trained with nearly locked legs before this date).
* Harness sway now follows the target's speed too: CoM on time (<= 0.08 s, 1.1-2.6 cm toward the standing foot, policy off).
* **ppo_step_v3** (`scripts/train_step_v3.sh`, 2M from walk_v1_best): step table + CoM-sway reward + harness fading by 0.15, no
  shoves. First start stopped at ~0.3M because of the bug (kept as runs/ppo_step_v3_stopped_lockedbodies); restarted with the fix.

## 5.86 ppo_step_v3 result: first robot that steps with no support (2026-12-22)

`scripts/exam_steps.sh` (no support, 5 starts x 11 robots: stand 10 s; stand 2 s + step in place 10 s):

| Policy | Stood | Stepped 10 s |
|---|---|---|
| walk_v1_best (start) | 50/55 | 5/55 (op3 only, tiny steps) |
| step_v3 0.5M / 1.0M / 1.5M | 39 / 42 / 41 | 5 / 5 / 5 (op3 only) |
| **step_v3 2M** | 40/55 | **10/55: asimov 5/5 (was 0/5, 0.9 s), op3 5/5** |

* asimov learned it only AFTER its harness hit 0 (at 1.26M; still 1.7 s at 1.5M; 10 s at 2M). n1's harness hit 0 later and
  it is at 2.9 s (was 1.5). g1, h1, adam_lite: step well with the harness, fall after 1.1-2.0 s without.
* **Standing was lost on the heavy robots**: apollo 1/5, h1_2 0/5, h2 0/5, already at 0.5M. Cause not known (h2's harness
  never faded, so it is not the fading).
* The harness only fades when a whole episode survives, and falls during unsupported "stand still" count too, so robots that
  fall while standing keep full support for stepping (h2 1.0 to the end, apollo / adam_lite 0.85).

## 5.87 Why robots fall while stepping: the foot lifts before the weight has moved (2026-12-22)

ppo_step_v3, 5 starts, 2 s standing + 8 s stepping. `WHY=why_fall_start scripts/why_fall.sh` and `scripts/why_fall.sh` (diag/why_fall*.py).

* **In the middle of the first lift the CoM is on the wrong side**: n1 +0.7 cm (should be -2.5), g1 +0.9 (-3.1), adam_lite
  +1.1 (-2.8), h1 +0.7 (-4.8). They fall toward the lifted foot: left foot first -> left (n1 5/5, g1 4/5, adam 4/5); right foot
  first -> right (n1 5/5, g1 5/5, adam 4/5). asimov does not shift either (+0.4, should be -2.4) but catches itself (5/5;
  right foot first 3/5).
* Holding ONLY the CoM over the feet (no upright, no height help): n1 5/5, g1 5/5, h1 3/5. Left-right or front-back alone does not
  save g1.
* Not the motors: none at the limit, 3x torque limits changes nothing (n1 2.9 s, g1 1.7 s, h1 1.1 s, same as before).
* Half lift / no table look stable on n1 and g1 only because no steps are made (0-1 steps).
* h1 is different: mostly falls BACK (front-back help 4/5, left-right 0/5) and its ankle commands are at the limit 39 % of the time.
* why_fall.py's "out SIDEWAYS" times and "half stance" are wrong after a fall (stance measured on the fallen robot): ignore them.
* Idea: weight first, then lift - the table may lift a foot only once the CoM is over toward the other foot.

## 5.88 Weight first, then lift + keep the standing (2026-12-22)

* **Weight first** (`set_step_motion(on, weight_first)`, `--weight-first`): the rhythm waits just before each lift until the sideways
  balance point (CoM + speed / w0) is over toward the other foot, >= 70 % of the natural sway's place at that moment (~37 % of the
  way to the standing foot). Same rule for all. The CoM reward now uses the balance point. Waiting longer than half a stride counts as a missed step.
* Test without training (`diag/weight_first_check.py`, 8 training robots x 3 starts, harness, legs alone): 24/24 stay up,
  523 of 527 steps; worst lift now +18..+35 % toward the standing foot (before: -17..+4 %). Old step_v3 without support now
  waits instead of falling on asimov, n1, g1, h1, adam_lite (15/15 up, 0 steps): the policy still has to learn the shift.
* **Why the heavy robots lost standing**: step training changed the "stand still" commands too (hip pitch by 4-6 deg on h1_2 / h2 / g1 / n1
  against walk_v1_best in the same states). New `--stand-keep 2`: loss that holds the standing commands at the starting policy's.
* Exam is stricter: "stepped 10 s" now needs > 80 % of the steps made, not only no fall.
* Run: `scripts/train_step_v4.sh`, 2M steps from walk_v1_best -> runs/ppo_step_v4.

## 5.89 ppo_step_v4 result: standing kept, but the policy learned to wait (2026-12-22)

* Exam, no support: **stood 51/55** (walk_v1_best 50, step_v3 40): apollo 4/5, h1_2 4/5, h2 4/5 -> `--stand-keep 2` works.
  **Stepped 0/55, 0 steps on every robot**: they stand and wait for the balance shift that would release the lift.
* Cause = a loophole in the reward (`diag/wait_or_step.py`): with the harness, asimov and h1 stop at 68-69 % of the shift
  (the lift is released at 70 %) and collect the full CoM reward without ever stepping: 3.36 per tick against 3.31 for real
  stepping (asimov). Without support the policy does not shift at all (-8..-2 %) and still earns 2.0-2.55 for standing still.
* Steps per robot fell during training while the harness stayed on (asimov 86 % at 0.5M -> 15 % at 2M; h1 32 -> 10 %).
* Next: while waiting, no pose reward and only a small reward for shifting, so waiting pays clearly less than stepping.

## 5.90 ppo_step_v5: waiting no longer pays (2026-12-22)

* While the rhythm waits for the weight shift: no pose reward, at most 0.5 for the balance point's progress (so <= 1.5 per tick).
* Pay check before training (`WHY=wait_or_step scripts/why_fall.sh`, 8 robots): real stepping with the harness 1.65 (adam_lite) to
  3.31 (asimov) per tick; waiting without a shift 1.0; v4's trick of stopping at 68 % now earns 1.2-1.3 (was 3.4).
* Run: `scripts/train_step_v5.sh`, 2M from walk_v1_best, weight first + stand-keep 2. `diag/watch_steps.py` warns when steps fall.

**Result (2026-12-23).** Exam, no support: **stood 51/55, stepped 0/55** (same as v4). With the harness (1 start): 7 of 8 training robots
make 9-14 steps with at most one missed (asimov 14/15, h1 11/12: both 0 in v4); h2 5/10.
* Without support they still wait, but the policy now shifts part of the way itself: g1 31 %, n1 21 %, asimov 20 %, h1 7 % of the
  goal (v4: -8..-2 %); the lift needs 70 %. adam_lite and h2 sometimes reach it and then fall (up 1.9 / 1.6 s).
* Likely why it stays short: the harness does most of the shift during training, so the policy gets little practice doing it alone.
* Steps fell as the harness faded (n1 94 -> 23 %, asimov 96 -> 54 %), so the shift is what is missing, not the step.

## 5.91 ppo_step_v6: the policy does the weight shift itself (2026-12-25)

* `--own-shift`: while a robot waits for its weight shift, the harness does not push sideways (it still holds height, upright and
  fore / aft). During a lift it helps as before. Waiting pay now also falls when the balance point moves the wrong way.
* Can they do the shift? (`diag/can_shift.py`, policy standing + roll on hips and ankles): yes with 0.2-4.4 deg on 7 of 8 robots with no support.
  **h1 not**: 11.7 deg held upright, not reached within 12 deg without support.
* Pre-check (`diag/own_shift_check.py`, asimov, n1, g1, h1_2, 3 starts, harness on): the v5 policy alone gets 22-38 % (0 steps, no falls);
  with the shift added by hand 218 of 221 steps, no falls. So the shift is the missing piece.
* Run: `scripts/train_step_v6.sh`, 2M from ppo_step_v5, harness from v5's levels (at least 0.4).

**Result (2026-12-25).** Exam, no support: **stood 46/55** (v5 51: adam_lite 3 -> 1/5, h2 4 -> 2/5, apollo 5 -> 4/5), **stepped 0/55**.
With the harness (1 start): h1_2 11/12, adam_lite 11/12, apollo 5/9, h2 2/11, the other four 0.
* **Stepping only happened through the training noise** (`diag/noise_steps.py`, no support, 4 starts): with noise asimov, g1, n1 lift a
  foot in 4 / 4 / 3 of 4 starts, without noise 0 / 0 / 0. The policy itself stops at 34-46 % of the shift (needs 70). So the "steps %" in
  the training printout (noise on) looks better than the policy is.
* **Why it stops short: a try that ends in a fall is worth less than waiting.** After a lift without support they fall in 1.0-2.6 s.
  Discounted (gamma 0.995, fall -100): waiting for ever = about 200; asimov's try (2.21 per tick for 2.6 s) = about 160. My pay check in 5.90
  compared pay per tick only and left out the falls.
* Next: waiting pays 0 after one stride, a fall while stepping costs 50 (order: step > try and fall > wait > just fall), the standing guard
  held to walk_v1_best instead of the run's own start. Check that order with falls included before training.

## 5.93 ppo_step_v7: the step table shifts the weight too, waiting is worth nothing (2026-12-25)

* User's table has two rows "body sideways over the standing foot" (t1, t4). Now built (`--shift-roll`): while the rhythm waits, both hips and
  ankles roll toward the standing foot (user agreed to add roll) until the balance point is at 90 % of the goal, at most 12 deg; back to 0 during the lift.
  One rule for all. Speed 0.4 rad per body time unit, from `diag/shift_speed.py` (0.05-0.4, lift at 50 / 70 / 90 %).
* Pay: waiting earns only the shift's progress for half a stride (`--wait-free`), a fall while stepping costs 10 instead of 100
  (`--fall-pen-step`). Standing guard copies walk_v1_best (`--stand-from`).
* **Before any training** (`diag/shift_table_check.py`, v5 policy, 3 starts, 8 s): **no support: asimov 7.8 s (2/3 whole, 54/57 steps), n1 7.4 s
  (2/3, 44/47)**; g1 1.2, h1 2.0, adam_lite 1.0, apollo 1.5, h1_2 1.5, h2 1.4 s. With the harness 24/24 stay up, 336 of 371 steps (h2 20/39).
* Worth, falls counted: real stepping 279-644, waiting at most 16. A failed try: g1 +4, h1_2 -2, apollo -26, adam_lite -27, h1 -34, h2 -105,
  so for those six a try that ends in a fall is still about as good as waiting or worse; they have to learn it under the harness.
* Run: `scripts/train_step_v7.sh`, 2M from ppo_step_v5, harness 0.7 for all.

**Result (2026-12-25), ppo_step_v7.** Exam, no support, > 80 % of steps needed: **stood 50/55** (v5 51, v6 46), **stepped 10/55** (v4-v6: 0):
**asimov 5/5 (116/118 steps), t1 4/5 (never trained on, 86/91), apollo 1/5 (up 5.7 s)**. op3 stays up but makes 85/156 steps.
Others fall after 1.0-2.2 s: n1 2.2, h1 1.8, g1 1.6, r1 1.5, h1_2 1.3, h2 1.3, adam_lite 1.0. h2 stands 2/5.
* n1 is worse than before the run (v5 policy + table: 7.4 s, 3 starts), its harness had reached 0. g1, h1, adam_lite, apollo, h2 still had 0.55-0.70.

## 5.94 Why n1 and h1_2 fall in v7: the lifted foot lands too close to the other one (2026-12-25)

`WHY=why_v7 scripts/why_fall.sh`, `WHY=foot_width scripts/why_fall.sh` (no support unless said, 5 starts, 2 s standing + 6 s stepping, no noise).
* **Foot distance when the next lift starts: h1_2 4-5 cm (stands at 31-34), n1 5-6 (22-24)**; they then tip over sideways, body to the left (9 of 9 falls).
  asimov also narrows (20 -> 7-12) but copes. Left-right push alone: n1 5/5, h1_2 0/4 but 4.5 s; front-back push: h1_2 4/4, n1 2/5.
* Not the motors: none at the limit, 3x torque limits changes nothing. No commands at their limit.
* n1 got worse during v7: v5 + table 5.8 s (4/5), 0.5M 4.3, 1.0M 5.3 (4/5), 1.5M 3.8, 2.0M 2.2 (0/5). Its harness reached 0 at about 1M.
  With only 0.1 harness the final policy is 5/5. h1_2 never could: 1.5-1.7 s at every checkpoint; needs 0.25 harness to stay up.
* Fix test, no training: the lifting leg's hip also rolls outward by gain x missing foot distance / leg length. gain 0 -> 1:
  n1 2.2 -> 5.6 s (0/5 -> 4/5), h1_2 1.7 -> 3.8, g1 1.6 -> 2.8, asimov stays 6.0 (5/5). Fewer steps made (n1 26/53), so it needs training.
  gain 1.5 is worse for asimov and n1 (3/5, 0/5).

## 5.95 ppo_step_v8: land the foot wider, gentler harness that can come back (2026-12-25)

* `--land-wide 0.75` (stand_env `_update_out`): the lifting leg's hip rolls outward by 0.75 x missing foot distance / leg length, max 20 deg. One rule for all.
* `--harness-gentle`: **found: a harness that reached 0 could never come back** (that is n1 and asimov in v7). Now it fades by 0.05 below 0.3 and comes
  back, up to 0.7, when a robot survives < 60 % of its episodes on average.
* Check before training (`diag/land_wide_check.py`, v7 policy, 4 starts, 6 s stepping, no support), seconds up as in v7 -> wide 0.75:
  n1 2.4 -> 6.0 (4/4, but 22/44 steps), g1 1.6 -> 2.9, h1 1.8 -> 2.0, h1_2 1.7 -> 2.8, asimov 6.0 -> 6.0, adam_lite 1.3 -> 1.4, h2 1.7 -> 1.8,
  **apollo worse: 5.4 -> 3.6**. h2's feet still land in line (-4 % of the stand width), so its cause is not fixed. Harness 0.7: 32/32 starts stay up, h2 24/48 steps.
* Run: `scripts/train_step_v8.sh`, 2M from ppo_step_v7, harness starts asimov 0.1, n1 0.2, h1_2 0.4, apollo / h2 0.7, others 0.55.

**Result (2026-12-25), ppo_step_v8.** Exam, no support: **stood 52/55** (v7 50), **stepped 13/55** (v7 10): t1 5/5 (never trained on; v7 4/5),
asimov 4/5 (v7 5/5; up 10 s in all 5, steps 102/117), **n1 3/5, up 8.5 s (v7 0/5, 2.2 s)**, r1 1/5 (never trained on), op3 up 10 s but 95/177 steps.
* Still fall, seconds up (v7 -> v8): g1 1.6 -> 1.7, h1 1.8 -> 2.3, h1_2 1.3 -> 1.7, h2 1.3 -> 1.3, adam_lite 1.0 -> 1.0, **apollo worse 5.7 -> 2.2**.
* The returning harness was used: n1 and asimov moved between 0 and 0.05 in the second half.
* Harness hardly faded for the robots that fall: end g1 0.40, h1 0.55, apollo 0.70, h2 0.70, adam_lite 0.47 (h1_2 0.20). To fade it needs > 80 % survival
  AND > 60 % steps: h1 survives 19 s but makes 36 % of its steps in training (9/9 in the noise-free harness test); the others survive 13-14 of 20 s.
  Not yet checked why training is so much worse than the noise-free harness test.

## 5.96 Why the harness does not fade: falls after STOPPING are counted, not falls while stepping (2026-12-25)

`diag/train_vs_test.py` rebuilds real training episodes (v8 policy, harness where v8 ended, 10-20 episodes) and removes one difference at a time;
`diag/after_stop.py` (exact body, no noise, 4-6 starts) looks at the moment the harness lets go.
* As in training, g1, h1, apollo, h2, adam_lite, h1_2: **0 falls while stepping**. They fall when told to stand, where the harness is off, mostly
  0.1-4 s after it let go (g1 11 of 13 falls in 20 episodes, apollo 9 of 10, adam_lite 5 of 6, h1_2 6 of 8, h2 4 of 7). "Always stepping": 5 of the 6
  survive 100 % (g1 94 %). The fade rule needs > 80 % survival of the whole episode, so the harness stays for a reason that is not stepping.
* When it lets go the feet are too close: h2 4 % of the stand width, h1_2 38, adam_lite 50 -> all fall (4/4 each); apollo 70 -> 3/5; g1 59 -> 1/6;
  h1 84, asimov 62, n1 60 -> 0/6. They never widen the stance again. (A link, not proven to be the only cause: apollo falls at 70 %.)
* h1 is different: it survives, but steps 55 % (needs 60). Exact body 75 %, nothing changed 93 %: body changes, bad starts and noise together.
* h2 makes only ~50 % of its steps even in the clean case, so it will stay stuck on the steps rule too.
* asimov (harness 0) falls while stepping: 10 of 20 episodes with training noise. n1 2 of 20.
* scripts/why_fall.sh: extra arguments per robot with "+", e.g. g1fast+20+short.

## 5.97 Walking directly: ppo_walk_v3 (2026-12-25)

User: stop adding a fix per fall on stepping; learn walking properly, in one policy that can be reused. Agreed: 2M test first, then a bigger run (~20M).
* **One task: forward speed** (0 = step in place) + standing. `--walk-table`: at speed v (body units) each leg swings +-v rad at the hip, back while the
  foot is on the floor, forward while lifted, ankle the opposite; same formula for all robots. v = 0 is the v8 stepping.
* Pay: + up to 2.0 for the speed (mean over half a stride), drift counted against the asked speed, turning costs. Rest of the guide unchanged.
* **Harness**: it damped all forward speed (fought walking); now it moves along at the asked speed. It fades / returns on falls while stepping or
  walking only (§5.96), and fades only with > 60 % steps and > 50 % of the asked speed.
* Before training (v8 policy; `diag/walk_exam.py`, `diag/walk_table_only.py`): it hardly moves forward (asimov 13 %, n1 0 % of the distance, harness 1), but
  with the policy's corrections halved 73 % and 81 %: the table is right, the old policy resists. Pay per step at 0.1, harness 0.7: staying put 1.6 / 0.4,
  moving 3.9 / 3.6 (asimov / n1). g1 does not go forward even at half.
* No support, v8: walked 0 of 3 at 0.05 and 0.1 on asimov, n1, g1, apollo.
* Run: `scripts/train_walk_v3.sh`, 2M from ppo_step_v8, robots asimov, n1, generated bodies; speeds up to 0.08 -> 0.15. Not done yet: fading out the table itself.

**Result (2026-12-25), ppo_walk_v3 (2M).** No support, 5 starts, 8 s. **First forward walking**: metres gone at speed 0 / 0.05 / 0.1 (asked at 0.1):
asimov +0.15 / 0.52 / 1.01 (1.98), op3 0.12 / 0.31 / 0.52 (1.32, never trained on), **n1 0.54 / 0.58 / 0.62 (2.09): drifts forward whatever the command, so
its "walked 5/5" at 0.05 is not real walking**, t1 0.18 / 0.18 / 0.19: steps in place. g1, h1, h1_2, apollo, r1 fall after 2-4 s.
Stood 50/55 (v8 52; h2 3/5), stepped in place 21/55 (v8 13): asimov, n1, t1, op3 5/5 each, r1 1/5.
* `diag/why_slow.py`: **still improving at the end**: asimov at 0.1 went -0.27, -0.29, +0.52, +1.00 m at 0.5, 1, 1.5, 2M (up 1.8, 3.8, 8, 8 s).
* The policy still works against the table's leg swing at 0.1 (-19 % t1, -21 % asimov); 61-73 % of the hip swing is reached. A longer stride in the table makes asimov fall.
* **Speed pay has no pull from far away**: at 0.1 asked it pays 0.04 of 2 for 0 % of the speed, 0.21 for 25 %, 0.74 for 50 %. Robots that do not
  move yet (t1, n1) hardly notice a small gain. A straight line (pay = share of the speed reached) would pull everywhere.

## 5.98 The long walking run: ppo_walk_v4 (2026-12-25)

* `--speed-line`: speed pay = share of the asked speed reached (max 2, too fast loses the same way), the same for every robot. Check (v3 policy, harness 0.4,
  speed 0.1): t1 at 27 % of the speed earns 0.47 (was 0.19), asimov at 94 % 1.76 (was 1.65). With that harness n1 reaches 92 % of the speed, t1 27 %.
* Run: `scripts/train_walk_v4.sh`, 20M from ppo_walk_v3 (~6 h), asimov, n1, generated bodies, harness starts 0.1 / 0.2 / 0.4, speeds up to 0.10 -> 0.16.
  Look at the 5M checkpoint; stop if n1 still ignores the command.
* **5M checkpoint, no support, 5 starts, 8 s** (metres at speed 0 / 0.05 / 0.1, asked at 0.1): asimov 0.26 / 0.85 / 1.24 (1.98), n1 0.83 / 1.13 / 1.40 (2.09),
  t1 0.38 / 0.53 / 0.77 (2.05, never trained on). 45/45 stay up, 40/45 count as walked, all 40 then stood 3 s. All three now respond to the command
  (v3: n1 and t1 did not), but all creep forward when told to step in place, n1 most and more than in v3 (0.54). Run continues.

**Result (2026-12-26), ppo_walk_v4 final (20M).** No support, 5 starts, 8 s, metres at speed 0 / 0.05 / 0.1 (asked at 0.1). **Five robots walk at 0.05
(25/25 starts), four of them at 0.1 (20/20), three of the five never trained on:**
asimov 0.35 / 0.91 / 1.43 (1.98), n1 0.66 / 1.18 / 1.63 (2.09), t1 0.28 / 0.67 / 1.08 (2.05), r1 0.54 / 0.94 / 1.49 (2.16), op3 0.17 / 0.36 / 0.53 (1.32, 40 %: not passed).
All that passed then stood 3 s. **g1, h1, h1_2 (0/15 each) and apollo (0/10 walking) still fall** after 1.5-5 s.
* **Standing got worse: 42/55** (v3 50, v8 52): h1 0/5, h2 0/5, adam_lite 3/5. None of them is in this run. Checkpoints 5 / 10 / 15 / 20M: h1 3, 5, 0, 0 of 5;
  h2 0 at all four. The standing guard only covers the robots being trained.
* Gain slowed after 10M: metres at 0.1 at 5 / 10 / 20M: asimov 1.24, 1.56, 1.43; n1 1.40, 1.58, 1.63; t1 0.77, 1.04, 1.08. r1 keeps its balance better at 20M
  (14/15 starts pass; 15M 5/9, 10M 7/9).
* Still open: creeping forward at speed 0 (0.2-0.7 m in 8 s), about 40-80 % of the asked distance at 0.1, op3 misses steps when stepping in place (102/141).

## 5.99 Three more unseen robots on ppo_walk_v4 (2026-12-26)

Connected in robots.py for tests only (UNSEEN): PAL TALOS (94 kg, pelvis 1.07 m; heavier than any training body) and ToddlerBot 2xc (3.5 kg, 0.31 m;
about OP3's size). Berkeley Humanoid (16 kg, 0.56 m, no waist yaw) was already connected and is in none of the new-method runs. No support, 5 starts.
* **Standing 10 s: 5/5 each, 15/15.**
* **toddlerbot walks**: steps in place 5/5 (160/160 steps), speed 0.1: 0.70 of 1.40 m, 3/5 passed (all just around the 50 % line), 0.05: 0.07 of 0.70 m;
  creeps backward at speed 0 (-0.40 m). Its model has no torque limits; peak torque used 0.20 M g L, and with that as the limit the result is the same.
* **berkeley ignores the command**: stays up but makes 0 of 110 steps at every speed (cause not checked).
* **talos falls** 1.9-2.1 s after it starts stepping, moving backward, like the other heavy robots.

## 5.100 Why robots fall or do not walk (ppo_walk_v4, no training, 3 starts, stand 2 s + walk 6 s at 0.1, no support) (2026-12-26)

`diag/why_not_walk.py` (one change at a time), `diag/same_stiffness.py` (one stiffness rule for all).
* **Motors set too soft for the body.** The stiffness (PD gains) in robots.py is hand-picked (unitree-like for the h1 family, G1's x mass for the others) and
  ignores height. In body units, kp / (M g L) at the hip: **every robot that walks has 0.42 or more** (n1 0.42, t1 0.44, r1 0.48, asimov 0.69, toddlerbot 0.93,
  op3 1.06), **every robot that falls has 0.38 or less** (g1 0.38, adam_lite 0.32, h1 0.29, talos / apollo 0.27, h1_2 0.23, h2 0.21).
* Not motor strength: 3x torque limits alone change nothing on the robots tested; almost no motor is at its limit, except adam_lite's sideways ankle (45 %).
* **One rule, 0.7 x Asimov's stiffness in body units, no training:** h1_2 1.9 -> 6.0 s, 34/34 steps, 0.97 of 1.90 m; talos 2.0 -> 6.0 s, 33/33 steps but on the
  spot (0.03 m); h1 2.0 -> 4.9 s (6.0 at x 1) but 6/26 steps; g1 1.5 -> 2.8. h2 1.8 -> 2.1, adam_lite 1.6 -> 1.8. **apollo worse, 2.5 -> 1.7.**
  Robots already stiffer (op3, toddlerbot) step worse when softened to it, so it should be a minimum, not a fixed value.
* **berkeley does not fall, it waits for ever**: its feet are 57 % of its pelvis height apart (others 14-39 %), so the weight only gets 54 % of the way over one foot (90 % needed).
* **toddlerbot**: same creeping as the others, but backward (-0.40 m in 8 s at speed 0), which eats a slow command. Cause of the creeping not checked.
* **berkeley, confirmed:** feet 38 % apart (hips in by 10 deg) AND a weight shift of up to 25 deg (was 12): 36/37 steps, 0.65 of 1.41 m, no fall, no training. Either
  one alone: 3/46 and 0/48 steps. The bigger shift changed nothing on talos, h1, h1_2, h2, g1, adam_lite; not yet checked on the robots that walk.
* Proposed before the all-8 run: a minimum stiffness in body units, a maximum stand width relative to height, shift up to 25 deg; the same rules for every robot.

## 5.101 Three setup rules, the same for every robot; walk v5 = all 8 training robots (2026-12-26)

`--body-setup` (stand_env.set_body_setup; saved in the run's config, so tests and viewers use it too): 1) policy joints at least 0.7 x Asimov's stiffness and
the matching damping in body units, torque limits untouched; 2) feet at most 0.40 x pelvis height apart (hips roll in; only berkeley among the 14); 3) weight-shift
limit 2.1 x the roll that puts the pelvis over one foot, 12-25 deg (25 for all made op3 fall 3/3). Berkeley set the 2.1 and the 0.40, so it is no longer a clean unseen test.
* **ppo_walk_v4, no training, no support, 3 starts: 14 of 14 stand 10 s** (before: h1 5.8 s, h2 7.5, adam_lite 8.8). Walk 6 s at 0.1: h1 2.0 -> 6.0 s, h1_2 1.9 -> 6.0
  (0.99 of 1.90 m, 34/34 steps), talos 2.0 -> 6.0 (on the spot), berkeley 0/48 -> 35/35 steps (0.57 of 1.42 m); g1 1.5 -> 2.7; still fall: g1, h2, apollo, adam_lite.
* A little worse: op3 42/42 -> 33/56 steps, 2/3 up at the end; n1 1.20 -> 1.06 m, r1 1.12 -> 0.90 m. asimov, t1, toddlerbot unchanged (within 0.04 m).
* `scripts/train_walk_v5.sh`: 2M test from v4, all 8 robots + generated bodies, harness 0.1 (asimov, n1, h1_2) / 0.4 (others), speeds up to 0.10.

## 5.102 Walk v5 result (2M, all 8 robots, setup rules) (2026-12-26)

No support. All 14 stand 10 s (3 starts). Walk exam (5 starts, 8 s; passed at speed 0 / 0.05 / 0.1; metres at 0.1, v4 in brackets):
asimov 5/5/5, 1.63 (1.43) | n1 5/5/5, 1.75 (1.63) | h1_2 5/5/5, 1.69 (fell) | h2 2/5/5, 1.42 (not tested) | r1 5/5/5, 1.59 (1.49) | t1 5/5/5, 1.25 (1.08) |
g1 1/3/2, 1.29 (0/15) | h1 5/0/0, 0.10 | op3 0/0/0, 0.32 (10/15 in v4) | apollo 0/0/0 | adam_lite 0/0/0.
Three starts, 6 s at 0.1: talos 0.53 of 1.95 m, berkeley 0.62 of 1.42, toddlerbot 0.67 of 1.05; none fell.
* **h1 lost its walking during the run:** 1M checkpoint 27/27 steps, 0.85 m; 1.5M 9/33; 2M 3/33. Its support reached 0 at ~1.3M, then its steps fell from 83 % to
  ~40 %. The support comes back only on FALLS (ppo_direct.py, `m < 0.6`), and h1 stood waiting instead of falling. Fix to make: it also comes back when a robot stops stepping.
* h1 waits because its balance point reaches 85 % of the way and 90 % is needed. `diag/gate_check.py`: 70 % for all gives h1 36/36 steps, 0.83 m, but g1 5.5 -> 3.3 s and
  adam_lite 2.7 -> 1.8 s; 90 % relaxing to 70 % while waiting does not help h1 (3/33). Neither adopted.
* op3 (unseen) also waits (64 % of the time). It got worse in two stages: the setup rules (42/42 -> 33/56 steps), then this training (25/58).
* apollo's support never left 0.4 (too slow: 10-31 % of the asked speed); adam_lite and g1 still had 0.30 / 0.05 at the end: not finished learning.

## 5.103 Walk v6: support also returns when a robot stops walking; 10M from v5 (2026-12-26)

ppo_direct.py: the harness goes up not only when < 60 % of the last episodes are fall-free but also when a robot makes < 50 % of its steps or < 25 % of the asked
speed (last 10-20 episodes; it fades at > 60 % and > 50 %). Same rule for every robot. `scripts/train_walk_v6.sh`: 10M (~3 h), all 8 robots + generated bodies.

## 5.104 Walk v6 result: the 8M checkpoint is the best walker = runs/ppo_walk_v6_best (2026-12-26)

No support. All 14 stand 10 s (3 starts). Walk exam, 5 starts, 8 s, passed at speed 0 / 0.05 / 0.1, metres at 0.1:
asimov 5/5/5 1.51 | n1 5/5/5 1.72 | h1_2 5/5/5 1.51 | h2 5/5/5 1.72 | r1 5/5/5 1.68 | t1 5/5/5 1.24 | g1 3/5/5 1.67 | h1 5/0/0 1.09 (80/80 steps, 43 % of the asked
distance, 50 % needed) | berkeley 5/4/2 0.95 | toddlerbot 5/0/5 0.75 | op3 5/0/0 0.32 (waits) | apollo 2/0/0 | adam_lite 0/0/0 | talos 0/0/0 (falls backward, went back 0.80 m;
it stayed up 6 s in v5 and in the final v6).
* **The final 10M policy is worse** (apollo stands only 7.1 s; asimov 1.02 m, t1 0.72, h2 1.05; most robots drift 0.2-0.4 m further back). The forward / backward drift
  wanders from checkpoint to checkpoint (`diag/ckpt_walk.py`), so the best checkpoint has to be picked by test. 8M was picked with 3 of the same starts used here.
* The support fix (5.103) worked: h1 makes 80/80 steps again (v5: 5/75 at 0.1).
* `diag/speed_loop.py` (on the 6M checkpoint): stride + 0.2 x the summed speed error. At 0.05 it reaches the asked speed (asimov 0.033 -> 0.051, r1 0.043 -> 0.051, toddlerbot
  0.008 -> 0.049), but at 0.1 asimov, g1, h1, h2, r1 fall: the strides get longer than any in training. It would have to be trained in.
* apollo and adam_lite still fall after ~2-3 s; apollo's support got down to 0.15-0.25, adam_lite's to 0.10. Causes not checked yet.

## 5.105 Walk v6 best: new starts, and real-robot flaws (2026-12-26)

* **New starts** (`diag/verify_walk.py`, seeds 1000+, 10 per speed, 8 s, no support), passed at 0.05 / 0.1: h2, h1_2, asimov, n1, r1 10/10 and 10/10 | t1 7 / 10 (never fell, too slow) |
  g1 9 / 7 (4 falls). Total 133/140. A bit weaker than 5.104 says for g1 and t1. Policy off: 0/21 stay up (1.3-2.1 s). berkeley, op3 not run.
* **Flaws it was not trained on** (`diag/walk_realgap.py`, speed 0.1, 5 new starts, same 7 robots), passed of 35: clean 35 | noisy sensors + estimated body speed / height 26 |
  20 ms command delay 20 | both 18 | **40 ms delay 0 (all fall after 4-5 s)**. g1 0/5 in every flawed case; asimov 1/5 and t1 0/5 at 20 ms; n1, r1, h1_2 5/5 at 20 ms.
* Not covered: the weight-first gate and the landing width use the simulator's exact CoM and foot positions; a real robot has to estimate them.

## 5.106 Shoves while walking (2026-12-27)

`diag/walk_shove.py` on ppo_walk_v6_best: walk at 0.1, one shove (whole-body speed kick) after 2.5-3.4 s, 4 directions x 4 starts per robot, no support.
Survived = up for 4 s and still stepping. 7 robots: no shove 28/28 | **0.3 m/s 89/112 | 0.5 m/s 22/112 | 1.0 m/s 0/112 (falls after 0.6-0.8 s)**.
At 0.3: t1 16/16, n1 15, asimov 14, h1_2 14, h2 12, r1 12, g1 6. The walking runs had no shoves (push_calm 99 s in 20 s episodes).
Catching 1 m/s in one step needs a step of about v x sqrt(L/g) = 0.3 m at L = 1 m; the steps now are 4-10 cm.

## 5.107 Walk v7: step toward the fall + shoves in walking training, 2M from walk_v6_best (2026-12-27)

New rule, the same for every robot (`set_catch`, `--catch 1`): the lifted foot lands where a body moving too fast would come to rest (hip pitch by v / 0.9 rad,
hip roll further out on the side it falls to; nothing changes below 0.06 body units). On v6 without training, 4 robots, 0.5 m/s: 6 -> 12 of 48. Stepping
faster, or lifting without waiting for the weight shift, did not help and were removed. Training: `scripts/train_walk_v7.sh`, shoves 0.4 -> 0.6 m/s top.

| | v6 best | v7 0.5M | v7 1M | v7 1.5M | v7 2M |
|---|---|---|---|---|---|
| shove 0.5 m/s while walking | 22/112 | 32/84 | 29/84 | 36/84 | **52/112** |
| walks with no fall | 136/140 (g1 4 falls) | 38/42 | 40/42 | 42/42 | **70/70** |
| walks passed (also needs half the distance) | **133/140** | 36/42 | 31/42 | 26/42 | 34/70 |

* v7 2M: 0.3 m/s 94/112 (v6 89), 1.0 m/s still 0/112. At 0.5: h1_2 13/16, n1 11, t1 9, asimov 8, r1 6, g1 4, h2 1.
* **It got slower as it got steadier**: about 45 % of the asked speed at 2M (h2 35 %, t1 14-36 %). v6_best stays the best for speed, v7 for shoves.
* apollo, adam_lite, h1, op3, berkeley and standing not tested. Next idea: correct the stride by the speed error (tried without training in 5.104), trained in.

## 5.108 Walk v8: the formula only helps, 50 % (2026-12-27)

User's direction: RL has to do the walking, the formula is only a help to learn fast. Before (v7, `diag/formula_share.py`): formula off -> all 7 robots stand and
take no steps. New `--formula 0.5` (`set_formula`): the step table's joint moves are halved for every robot, the pay for its pose too, and that pay goes to the
asked speed. `scripts/train_walk_v8.sh`, 2M from v7, shoves up to 0.5 m/s.

| 7 robots, no support | v6 best | v7 | v8 |
|---|---|---|---|
| walks passed | 133/140 | 34/70 | **64/70** |
| walks with no fall | 136/140 | 70/70 | 64/70 (h2 at 0.05 falls 5/5, g1 1) |
| share of the asked distance at 0.05 / 0.1 | - | 47 / 46 % | **78 / 67 %** |
| shove 0.3 / 0.5 / 1.0 m/s, of 112 | 89 / 22 / 0 | 94 / 52 / 0 | **103 / 55 / 2** |

* Size of the policy's own joint moves next to the formula's: v7 0.077 vs 0.107 rad (42 %), v8 0.076 vs 0.054 (59 %).
* Formula turned down further without training: at 25 % (half of now) 21/21 stay up and 361 of 386 steps are made; at 0 % still 21/21 up, and h2, h1_2, r1 start to move
  by themselves (1.0 / 0.36 / 0.33 m in 8 s), the others stand.
* Checkpoints: 1M 36/42 passed, shoves 40/84; 1.5M 39/42 (h2 fine, g1 3 falls), 39/84. The final 2M is kept.
* Worse in training: h1 and apollo went back to support 0.70 (h1 made 25 % of its steps). h1, apollo, adam_lite, op3, berkeley and standing not tested.

## 5.109 Walk v9: backward too, 2M from v8 (2026-12-27)

`--walk-back 0.4`: 40 % of the walking commands go backward, at most half the forward speed; same pay both ways. `scripts/train_walk_v9.sh`. No support, 5 starts,
passed (stayed up):

| robot | back 0.025 | back 0.05 | v8 back 0.05 | forward 0.05 | forward 0.1 | v8 forward 0.1 |
|---|---|---|---|---|---|---|
| asimov | 5 (5) | 2 (2) | 3 (3) | 5 (5) | 5 (5) | 5 (5) |
| r1 (never trained on) | 5 (5) | 0 (0) | 0 (0) | 5 (5) | 5 (5) | 5 (5) |
| t1 (never trained on) | 4 (4) | 0 (0) | 0 (5) | 5 (5) | 3 (5) | 5 (5) |
| n1 | 0 (5) | 1 (4) | 0 (1) | 5 (5) | 5 (5) | 5 (5) |
| h1_2 | 0 (5) | 0 (4) | 0 (4) | 5 (5) | 0 (5) | 5 (5) |
| g1 | 0 (0) | 0 (0) | 0 (0) | 5 (5) | 5 (5) | 5 (5) |
| h2 | 0 (0) | 0 (0) | 0 (0) | 0 (3) | 0 (5) | 5 (5) |

* v8 stays the best for forward. Checkpoints 1M / 1.5M are not better overall.
* **Why h2 and g1 fall** (`diag/back_falls.py`, 3 starts, back 0.025). h2: not the backward walking but the START from standing: it also falls stepping in place, always to the
  left after 1.6-2.2 s while waiting for the left foot's lift; already walking forward and then told to go back, it stays up 3/3. g1: falls 3/3 from a start, mostly forward,
  1/3 stay up after walking forward first; with the full formula 2/3. **With support 0.1 both stay up 3/3**: training ran them at 0.05-0.10, so the support hid it.
* Next: part of the episodes with no support for every robot, starting from standing.

## 5.110 Walk v10: the first step with no support, 2M from v8 (2026-12-27)

`--alone 0.4`: 40 % of the episodes have no support, stand 1-2 s, then step or walk (their falls do not move the support of the other episodes). `--walk-back 0.25`.
`scripts/train_walk_v10.sh`. No support, 5 starts, passed (stayed up); shove of 0.5 m/s while walking, survived of 16; share of the asked distance at 0.1:

| robot | fwd 0.05 (v8) | fwd 0.1 (v8) | distance (v8) | back 0.025 (v9) | back 0.05 (v9) | shove (v8) |
|---|---|---|---|---|---|---|
| h2 | 5 (5) (v8 0) | 0 (5) (v8 5) | 46 % (62) | 0 (2) (v9 0) | 0 (0) (v9 0) | 10 (8) |
| h1_2 | 5 (5) (v8 5) | 5 (5) (v8 5) | 60 % (64) | 0 (5) (v9 0) | 0 (5) (v9 0) | 10 (11) |
| g1 | 5 (5) (v8 4) | 5 (5) (v8 5) | 73 % (66) | 0 (1) (v9 0) | 0 (0) (v9 0) | 1 (3) |
| asimov | 5 (5) (v8 5) | 5 (5) (v8 5) | 78 % (65) | 0 (5) (v9 5) | 0 (5) (v9 2) | 6 (10) |
| n1 | 5 (5) (v8 5) | 5 (5) (v8 5) | 74 % (77) | 0 (5) (v9 0) | 0 (5) (v9 1) | 8 (10) |
| r1 (never trained on) | 5 (5) (v8 5) | 5 (5) (v8 5) | 77 % (79) | 0 (5) (v9 5) | 0 (2) (v9 0) | 0 (4) |
| t1 (never trained on) | 5 (5) (v8 5) | 5 (5) (v8 5) | 54 % (58) | 0 (5) (v9 4) | 0 (5) (v9 0) | 10 (9) |

* Forward: no robot falls any more, at either speed. h2 at 0.1 is only too slow.
* Backward: nobody passes; most step but stay nearly in place (at 0.025 they even drift forward). g1 and h2 still fall.
* In training (with shoves) the no-support episodes without a fall: h2 0 -> 20 %, g1 0 -> 7 %, h1 0 -> 43 %, apollo 0 %, adam_lite 0 %, proc 0 %. h1's support went 0.70 -> 0.40.
* Not tested: the 0.5M-1.5M checkpoints, h1, apollo, adam_lite, op3, berkeley, standing.
* **Why backward fails** (2 starts each, speed reached in body units): v10 drifts forward by about the same amount whatever is asked. Stepping in place (asked 0): asimov +0.023,
  n1 +0.024, r1 +0.023, t1 +0.005 (v9: -0.003, +0.012, +0.001, -0.003). Asked -0.025: +0.005, +0.004, +0.003, -0.005. Stepping in place has no speed pay and almost no
  cost for this drift (0.023 -> 0.05), so nothing corrected it. Next: pay for keeping the asked speed also when it is 0.

## 5.111 Walk v11: backward, 2M from v10 (2026-12-27)

`--hold-speed`: the speed pay also counts when the asked speed is 0, and goes below 0 when the robot moves the wrong way (before: flat 0, so creeping forward less earned nothing).
`--walk-back 0.4`. `scripts/train_walk_v11.sh`. No support, 5 starts, passed (stayed up), share of the asked distance; shove 0.5 m/s survived of 16; v10 in brackets:

| robot | back 0.025 | back 0.05 | distance back 0.05 | fwd 0.05 | fwd 0.1 | distance fwd 0.1 | shove |
|---|---|---|---|---|---|---|---|
| h2 | 5 (5) [0 (2)] | 4 (4) [0 (0)] | 61 % [4] | 0 (5) [5] | 0 (5) [0] | 44 % [46] | 6 [10] |
| asimov | 4 (5) [0 (5)] | 5 (5) [0 (5)] | 64 % [30] | 5 (5) [5] | 5 (5) [5] | 65 % [78] | 8 [6] |
| t1 (never trained on) | 0 (5) [0 (5)] | 0 (5) [0 (5)] | 43 % [22] | 5 (5) [5] | 5 (5) [5] | 54 % [54] | 8 [10] |
| r1 (never trained on) | 0 (5) [0 (5)] | 0 (5) [0 (2)] | 39 % [42] | 5 (5) [5] | 5 (5) [5] | 74 % [77] | 2 [0] |
| g1 | 0 (5) [0 (1)] | 0 (4) [0 (0)] | 37 % [23] | 5 (5) [5] | 5 (5) [5] | 70 % [73] | 2 [1] |
| h1_2 | 0 (5) [0 (5)] | 0 (5) [0 (5)] | 31 % [18] | 5 (5) [5] | 0 (5) [5] | 49 % [60] | 11 [10] |
| n1 | 0 (5) [0 (5)] | 0 (5) [0 (5)] | 26 % [16] | 5 (5) [5] | 5 (5) [5] | 74 % [74] | 6 [8] |

* Backward falls nearly gone: 1 fall each for h2 and g1 at 0.05, none for the others. What is left is speed: g1, r1, n1 still do not move back at 0.025.
* h1 went back to support 0.70 (v10: 0.40), apollo 0.70. Not tested: h1, apollo, adam_lite, op3, berkeley, standing.
* Halfway (1M, 3 starts, distance back 0.05) -> end: h2 11 -> 61 % (fell 3/3 at 1M), t1 17 -> 43, h1_2 20 -> 31, g1 27 -> 37; asimov 73 -> 64, r1 53 -> 39, n1 38 -> 26.
* 30 s walks with v11 (3 starts, no support, no shoves; training episodes are 20 s). Forward 0.1: all 7 robots 3/3 up, distance n1 76 %, r1 75, g1 70, asimov 62, t1 53, h2 44,
  h1_2 39 (2.2 m sideways). Backward 0.05: asimov 3/3 up 56 %, r1 3/3 43, t1 3/3 41, n1 3/3 8, h1_2 3/3 0; h2 2/3 (fell at 5.2 s), g1 2/3 (fell at 7.6 s).

## 5.112 All robots in one physics world (2026-12-27)

`scripts/play_world.py`: one floor, one simulation, robots push each other (before: 7 separate simulations drawn in one picture, so they passed through each other).
7 robots, 6 s: no falls. Two face to face (`--face 1.5`, g1 against n1, v11, 40 s): they touch 3.5 s into the walk (195 N), both fall in round 1 (hardest push 1476 N), both stay up
20 s in round 2 (384 N). Sinking into each other: typical 0.4 mm, most 8.3 mm. Not tested: 7 robots for longer, where neighbours meet.

## 5.113 Walk v12: pay for walking straight did not work; the turn is a left/right bias in the policy (2026-12-28)

v11 drifts off its lane mostly by turning (`diag/straight.py`, 20 s, 2 starts, degrees per 10 s, + = left). `--straight 2.0` pays for keeping the heading; `scripts/train_walk_v12.sh`, 2M from v11.
BOTH = the policy is asked for the robot and for its mirror image and the mean is used (no training):

| robot | v11 fwd / back | v12 fwd / back | v11 BOTH fwd / back | speed at 0.1, v11 BOTH |
|---|---|---|---|---|
| h2 | -3 / -16 | -17 / -26 | +2 / fell 2 of 2 | 42 % |
| h1_2 | +28 / +57 | -16 / -4 | 0 / -4 | 45 % |
| g1 | -11 / +1 (fell 1 of 2) | -31 / -21 | +2 / fell 1 of 2 | 71 % |
| asimov | +14 / +17 | -2 / -37 | 0 / +4 | 65 % |
| n1 | +3 / +40 | -10 / -57 | +2 / 0 | 70 % |
| r1 | +4 / -1 | -2 / fell 1 of 2 | -3 / 0 | 74 % |
| t1 | +12 / +5 | -24 / -55 | 0 / +2 | 50 % |

* With v12 every robot turns to the same side (right): one shared policy, one bias. The mirror loss makes it small, not zero. Averaging with the mirror image removes it on every robot.
* v12 is also slower: forward 0.1 passed t1 0/5 (v11 5), others as v11; backward 0.05 passed asimov 5/5, r1 4, t1 3 (v11 0, 0), h2 0 (v11 4), g1, h1_2, n1 0.
  Shove 0.5 m/s of 16: h1_2 9, asimov 7, n1 7, r1 4, t1 4, g1 3, h2 2. v11 stays the base.
* Next: build the mirror average into the policy itself, so it also trains that way (h2 falls backward with it now, it never trained like that).

## 5.114 Walk v13: left = right built into the policy, 2M from v11 (2026-12-28)

`--both-sides`: the policy answers for the robot and for its mirror image, the mean is used, in training and at run time (`one_student.py`). `scripts/train_walk_v13.sh`.
No support, 5 starts, passed (all 140 walks stayed up); distance = share of the asked distance; turn in degrees per 10 s (2 starts, 20 s); v11 in brackets:

| robot | fwd 0.05 | fwd 0.1 | distance 0.1 | back 0.025 | back 0.05 | distance back 0.05 | turn fwd / back | shove 0.3 | shove 0.5 |
|---|---|---|---|---|---|---|---|---|---|
| h2 | 0 [0] | 0 [0] | 37 % [44] | 0 [5] | 0 [4] | 41 % [61] | 2 / 0 [3 / 16] | 14 [15] | 5 [6] |
| h1_2 | 0 [5] | 0 [0] | 42 % [49] | 0 [0] | 0 [0] | 27 % [31] | 7 / 7 [28 / 57] | 16 [14] | 13 [11] |
| g1 | 5 [5] | 5 [5] | 79 % [70] | 0 [0] | 0 [0] | 8 % [37] | 10 / 5 [11 / fell] | 8 [13] | 0 [2] |
| asimov | 5 [5] | 5 [5] | 65 % [65] | 0 [4] | 5 [5] | 52 % [64] | 2 / 4 [14 / 17] | 15 [15] | 7 [8] |
| n1 | 5 [5] | 5 [5] | 76 % [74] | 0 [0] | 0 [0] | 14 % [26] | 8 / 0 [3 / 40] | 15 [14] | 8 [6] |
| r1 | 5 [5] | 5 [5] | 76 % [74] | 0 [0] | 0 [0] | 23 % [39] | 2 / 4 [4 / 1] | 10 [11] | 5 [2] |
| t1 | 5 [5] | 5 [5] | 55 % [54] | 0 [0] | 0 [0] | 43 % [43] | 6 / 4 [12 / 5] | 16 [16] | 6 [8] |

* First run with no fall in any plain walk, both directions (v11: h2 and g1 fell backward).
* What is left is speed. From -0.05 to 0.1 asked, the speed changes by 37-61 % of what is asked (h1_2 37, h2 38, t1 51, g1 55, n1 55, r1 59, asimov 61); g1, n1, r1 also creep forward at -0.025.
* The policy does react to the asked speed (`diag/speed_sense.py`): hip moves 3.8-4.4 deg by the policy, 2.7 deg by the formula. So the steps are too small, the input is not the problem.
* h1, apollo still at support 0.70. Not tested without support: h1, apollo, adam_lite, op3, berkeley, standing.

## 5.115 Walk v14: all directions (sideways, turning), 2M from v13 (2026-12-30)

`--walk-dirs`: commands forward / back / sideways / turn / forward + turn, step formula also with hip roll and hip yaw, pay for every asked direction. `scripts/train_walk_v14.sh`, test `diag/directions.py`.
No support, passed of 5 (share of the asked speed). Asked, body units: forward 0.1, back 0.05, sideways 0.04, turn 0.15. v13 had 2 starts (from 1000), v14 at 2M 5 starts (from 1000), the 1.5M save 5 other starts (from 5000), so small differences between columns mean little.

| robot | run | forward | back | left | right | turn left | turn right |
|---|---|---|---|---|---|---|---|
| h2 | 2M | 0, all 5 fell (43 %) | 0 (44) | 0 (14) | 0 (34) | 0 (41) | 0 (37) |
| h2 | 1.5M | 5 (76) | 5 (53) | 0 (7) | 0 (0) | 0 (46) | 0 (45) |
| h1_2 | 2M | 5 (60) | 0 (33) | 0 (14) | 0 (17) | 0 (37) | 0 (38) |
| h1_2 | 1.5M | 5 (71) | 0 (46) | 0 (14) | 0 (9) | 0 (44) | 0 (48) |
| g1 | 2M | 5 (87) | 0 (17) | 0 (23) | 0 (16) | 0 (32) | 0 (30) |
| g1 | 1.5M | 1, 4 fell (46) | 4, 1 fell (51) | 0 (13) | 0 (8) | 0 (40) | 0 (37) |
| asimov | 2M | 5 (69) | 5 (85) | 0 (32) | 0 (25) | 5 (55) | 5 (53) |
| asimov | 1.5M | 5 (77) | 5 (107) | 0 (24) | 0 (27) | 5 (53) | 5 (55) |
| n1 | 2M | 5 (88) | 0 (32) | 0 (15) | 0 (7) | 4 (50) | 0 (46) |
| n1 | 1.5M | 5 (102) | 5 (53) | 0 (16) | 0 (10) | 4 (51) | 1 (48) |
| r1 | 2M | 5 (90) | 0 (33) | 0 (32) | 0 (33) | 0 (36) | 0 (37) |
| r1 | 1.5M | 5 (103) | 2, 3 fell (42) | 0 (8) | 0 (4) | 0 (39) | 0 (43) |
| t1 | 2M | 5 (77) | 5 (79) | 0 (16) | 0 (9) | 5 (53) | 0 (45) |
| t1 | 1.5M | 5 (80) | 5 (56) | 0 (7) | 0 (3) | 0 (39) | 0 (41) |

* h2 at 0.1 (`diag/fall_look.py`, 3 starts): no fall at 0.5M, 1.0M, 1.5M; falls after 3.5-3.9 s at 2M. At 0.03-0.075 the 2M policy does not fall. The robot that falls changes from save to save (h2 at 2M; g1 forward and r1 back at 1.5M).
* Forward speed is up on every robot that stays up. Turning reaches 30-55 % (v13 without training for it: 28-51 %). Sideways 0-34 %: not learned.
* Shoves at 2M, survived of 16 at 0.3 / 0.5 m/s: h1_2 16/12, g1 12/7, asimov 15/10, n1 15/10, r1 14/10, t1 15/9, h2 2/2 (falls without a shove too).
* Not tested without support: h1, apollo, adam_lite, op3, berkeley, standing.

**How the walk looks, v13 -> v14 (`diag/walk_look.py`, forward 0.1, 2 starts):** feet apart in % of leg length (stand pose): h1_2 33 -> 41 (32), g1 29 -> 40 (30), r1 23 -> 31 (22), h2 20 -> 44 while falling (14), n1 33 -> 36 (34), t1 31 -> 33 (32), asimov 36 -> 36 (35).
Change of the commands from tick to tick (shaky), deg: g1 0.54 -> 1.22, t1 0.48 -> 0.70, n1 0.43 -> 0.59, r1 0.31 -> 0.48, asimov 0.43 -> 0.55, h1_2 0.36 -> 0.45, h2 0.29 -> 0.52. More side sway on all but h1_2.

## 5.116 Walk v15: clean walk, all directions, from v13 (2026-12-30)

New: `--feet-w 1.5` (cost for feet more than 3 % of leg length wider than the stand pose; sideways and catching steps get their room), `--smooth-w 3` (the policy's own answer should lie between its answers one tick before and after; a cost on the noisy action measured mostly the exploration noise), `--avg-policy 0.99` (saved policy = running average over ~100 updates). `scripts/train_walk_v15.sh`.
The laptop switched off at 1.99M of 2M steps (no DONE file); last save ~1.97M, files intact, used as final.
No support, 5 starts per direction, passed (share of the asked speed); all 210 walks stayed up. Look at forward 0.1, 2 starts. Shoves survived of 16. v14 = its 2M policy, same starts:

| robot | fwd [v14] | back | left / right | turn left / right | feet apart [v14] (stand) | shaky deg [v14] | shove 0.3 [v14] | shove 0.5 [v14] |
|---|---|---|---|---|---|---|---|---|
| h2 | 0 (32) [0 fell] | 0 (45) | 0 (10) / 0 (-8) | 0 (27) / 0 (35) | 20 [44] (14) | 0.21 [0.52] | 15 [2] | 8 [2] |
| h1_2 | 0 (47) [5 (60)] | 0 (35) | 0 (12) / 0 (2) | 0 (47) / 0 (48) | 30 [41] (32) | 0.27 [0.45] | 15 [16] | 12 [12] |
| g1 | 5 (67) [5 (87)] | 0 (30) | 0 (15) / 0 (18) | 0 (32) / 0 (34) | 29 [40] (30) | 0.36 [1.22] | 9 [12] | 0 [7] |
| asimov | 5 (64) [5 (69)] | 5 (61) | 0 (43) / 0 (31) | 5 (56) / 3 (50) | 35 [36] (35) | 0.31 [0.55] | 15 [15] | 10 [10] |
| n1 | 5 (71) [5 (88)] | 0 (30) | 0 (20) / 0 (12) | 5 (51) / 0 (48) | 32 [36] (34) | 0.30 [0.59] | 15 [15] | 11 [10] |
| r1 | 5 (69) [5 (90)] | 0 (28) | 0 (20) / 0 (17) | 0 (40) / 0 (41) | 25 [31] (22) | 0.21 [0.48] | 12 [14] | 3 [10] |
| t1 | 0 (44) [5 (77)] | 5 (52) | 0 (7) / 0 (5) | 0 (43) / 0 (40) | 33 [33] (32) | 0.26 [0.70] | 16 [15] | 8 [9] |

* Clean and steady again, but slower than v14 forward on every robot that stays up; commands are smoother than v13 too, so the smoothness weight is probably too high (not tested on its own).
* Trunk leans back 2-4 deg while walking (v13 ~1, g1 0.3 forward). Straight: 11 deg per 10 s or less, h2 backward 16.
* Sideways still not learned. Not tested without support: h1, apollo, adam_lite, op3, berkeley, standing.

## 5.117 Walk v16: the other directions, 2M from v15 (2026-12-30)

Formula fix: land-wide pushed the sideways step back to stand width (`diag/side_why.py`); now it knows the asked step (`--side-steps 2`: step twice as big = full size at formula 50 %). `--dir-mix 15 20 40 15 10`, `--smooth-w 1`. `scripts/train_walk_v16.sh`.
No support, 5 starts, passed (share of the asked speed) [v15]; all 210 walks stayed up:

| robot | fwd | back | left | right | turn left | turn right | shove 0.3 | shove 0.5 |
|---|---|---|---|---|---|---|---|---|
| h2 | 0 (20) [0 (32)] | 5 (63) [0 (45)] | 0 (26) [10] | 0 (18) [-8] | 0 (37) [27] | 0 (40) [35] | 15 [15] | 9 [8] |
| h1_2 | 0 (28) [0 (47)] | 5 (59) [0 (35)] | 0 (23) [12] | 0 (16) [2] | 0 (40) [47] | 0 (42) [48] | 16 [15] | 13 [12] |
| g1 | 0 (49) [5 (67)] | 0 (45) [0 (30)] | 0 (26) [15] | 0 (36) [18] | 0 (39) [32] | 0 (40) [34] | 13 [9] | 2 [0] |
| asimov | 0 (45) [5 (64)] | 5 (89) [5 (61)] | 5 (54) [43] | 5 (57) [31] | 4 (51) [56] | 0 (48) [50] | 15 [15] | 13 [10] |
| n1 | 5 (51) [5 (71)] | 5 (53) [0 (30)] | 0 (32) [20] | 0 (38) [12] | 0 (48) [51] | 0 (45) [48] | 16 [15] | 12 [11] |
| r1 | 5 (51) [5 (69)] | 5 (56) [0 (28)] | 0 (27) [20] | 0 (24) [17] | 0 (40) [40] | 0 (42) [41] | 12 [12] | 4 [3] |
| t1 | 0 (29) [0 (44)] | 5 (98) [5 (52)] | 0 (28) [7] | 0 (36) [5] | 0 (42) [43] | 0 (35) [40] | 16 [16] | 7 [8] |

**The policy does not follow the command much; the formula does.**
* Backward got better and forward worse by about the same speed on every robot: all shifted backward (more back than forward in the practice). The change of speed from -0.05 to +0.1 asked, share of what is asked, v14 / v15 / v16: h2 43/36/34, h1_2 51/43/38, g1 64/55/48, asimov 74/63/60, n1 69/57/52, r1 71/55/53, t1 78/47/52.
* v16 with the formula at 25 / 50 / 100 %, mean of turn left and right, share of the asked turn (25 and 100 %: 1 start, 50 %: 5): h2 22/38/77, h1_2 20/41/92, g1 18/40/58, asimov 24/50/96, n1 24/46/104, r1 22/41/80, t1 24/38/94. Turning is the formula alone. Sideways also grows with the formula on every robot.
* Not tested why. Guess: the pay looks at averages over 1/2 to 2 strides and the exploration noise is new every tick, so a try at a bigger step is never seen as the cause of more pay.
* Look: feet at stand width, commands 0.19-0.34 deg, as clean as v15; lean back 1-3 deg.

## 5.118 Walk v17: RL follows the command (forward, back), 2M from v16 (2026-12-30)

New: `--step-w 20` (pay per step, tick by tick while the foot is in the air: 0 where it left, 1 at the place the asked speed needs), `--noise-hold 0.93` (half of the exploration noise lasts ~0.3 s), step-toward-the-fall no longer treats "slower than asked" as a fall, `--dir-mix 30 20 25 15 10`. `scripts/train_walk_v17.sh`.
No support, 5 starts, passed (share of the asked speed) [v16]; all 210 walks stayed up:

| robot | fwd | back | left | right | turn left | turn right | shove 0.3 | shove 0.5 |
|---|---|---|---|---|---|---|---|---|
| h2 | 5 (71) [0 (20)] | 5 (69) [63] | 0 (37) [26] | 0 (21) [18] | 0 (48) [37] | 0 (43) [40] | 15 [15] | 9 [9] |
| h1_2 | 5 (76) [0 (28)] | 5 (69) [59] | 0 (42) [23] | 0 (32) [16] | 0 (39) [40] | 0 (41) [42] | 16 [16] | 13 [13] |
| g1 | 5 (86) [0 (49)] | 5 (81) [45] | 0 (45) [26] | 0 (36) [36] | 0 (44) [39] | 0 (44) [40] | 12 [13] | 4 [2] |
| asimov | 5 (94) [0 (45)] | 5 (93) [89] | 5 (71) [54] | 5 (71) [57] | 5 (51) [51] | 5 (55) [48] | 15 [15] | 7 [13] |
| n1 | 5 (89) [5 (51)] | 5 (66) [53] | 5 (58) [32] | 0 (49) [38] | 5 (61) [48] | 5 (56) [45] | 15 [16] | 10 [12] |
| r1 | 5 (95) [5 (51)] | 5 (73) [56] | 0 (46) [27] | 0 (41) [24] | 0 (45) [40] | 5 (52) [42] | 14 [12] | 2 [4] |
| t1 | 5 (67) [0 (29)] | 5 (111) [98] | 0 (46) [28] | 0 (41) [36] | 0 (48) [42] | 0 (45) [35] | 16 [16] | 12 [7] |

* Speed change from -0.05 to +0.1 asked, share of what is asked, v16 -> v17: h2 34->70, h1_2 38->74, g1 48->84, asimov 60->94, n1 52->81, r1 53->88, t1 52->82.
* Formula weakened to 25 % (1 start), mean of the 7 robots fwd / back / left / right / turn left / turn right: v16 29/59/23/20/21/23, v17 68/82/37/31/23/23. Forward and back no longer hang on the formula, sideways partly, **turning still is the formula alone**.
* Really stepped (feet in the air) vs body: forward 51-77 % vs 67-95 %, back 46-85 % vs 66-111 %: part of the way is still slid (g1, asimov, r1 most).
* Look: feet at stand width except r1 (27, stand 22) and h2 (20, stand 14); foot lift up on all; lean back gone (-0.6 to +0.8 deg); more wobble on asimov, g1, r1; g1 commands 0.72 deg (v16 0.34). Straight: 10 deg per 10 s or less, h2 forward 22.
* Not tested without support: h1, apollo, adam_lite, op3, berkeley, standing.
* Found while making the README picture: **the robots turn while side-stepping.** Turned after 16 s, left / right (1 start, seed 1000): n1 +110 / -94, t1 +74 / -64, asimov +56 / -48, h1_2 +54 / -63, r1 +43 / -38, h2 +35 / -7, g1 +6 / -29 deg. They turn toward the side they walk to. That is why n1, asked to go left for up to 40 s, ended only 0.15 m left of its start. The 8 s test did not show it. Forward / backward turn 11 deg or less in 16 s, except h2 forward +37.
