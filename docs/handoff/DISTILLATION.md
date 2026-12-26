# Distilling a big policy into a small one (lab test, 26 Dec 2026)

Question: PPO needs a fast network. Can a small network take over what a bigger one can do, and which way of teaching works?

**Answer: yes with DAgger, hardly with vanilla distillation, and longer training of the small network comes first.**

## Set-up
- Teacher: two finished lab bots (`NPw_0`, `NPw_1`, plain layers 1,024 wide, 2.88M weights each), both asked about the row and its mirror image, mean of the log odds.
- Students: plain networks with 480 worked-out inputs, 512 / 256 / 128 wide = 0.92M / 0.33M / 0.13M weights.
- Every training: 30,000 steps of 1,024 rows, Muon 1e-2, mean of the last tenth, 4,800 public games (10.5M rows with inferred labels) and a quarter of every batch from Nexto's own games with their own labels. Two seeds each.
- *No teacher*: the inferred labels. *Vanilla*: the teacher's odds (48 likeliest moves) on the recorded rows instead. *DAgger*: half of those recorded rows give way to rows from RocketSim, where the student plays itself and the teacher, and the teacher says what it would do on every row. No rewards, nothing picked, no labels from Nexto on them.
- Teacher and student are compared at the odds they play with (temperature 0.5).
- Scores: network alone, temperature 0.5, no play rules, 960 simulated minutes a line, goals per 5 minutes (standard error).

## Results
| Weights | Behind the teacher: no teacher | vanilla | DAgger | Behind the real Nexto: no teacher | vanilla | DAgger |
|---|---|---|---|---|---|---|
| 0.92M | 1.19 (0.21) | 1.47 (0.19) | 0.46 (0.20) | 7.87 (0.23) | 7.49 (0.23) | 7.36 (0.24) |
| 0.33M | 2.78 (0.20) | 1.98 (0.18) | 1.66 (0.21) | 8.77 (0.21) | 8.04 (0.21) | 7.91 (0.21) |
| 0.13M | 5.14 (0.20) | 4.19 (0.19) | 2.82 (0.20) | 11.10 (0.23) | 11.16 (0.25) | 9.20 (0.21) |

DAgger against vanilla directly: +0.58 (0.19) at 0.92M, +0.44 (0.19) at 0.33M, +1.71 (0.21) at 0.13M.

**Why:** how far the student is from the teacher at the odds they play with (KL, first seed). Vanilla brings it closer on recorded rows only. In the moments the student gets itself into, it changes little, and DAgger a lot.

| Weights | recorded rows of unseen games: no teacher / vanilla / DAgger | the student's own games: no teacher / vanilla / DAgger |
|---|---|---|
| 0.92M | 0.165 / 0.155 / 0.175 | 0.300 / 0.293 / 0.194 |
| 0.33M | 0.239 / 0.226 / 0.260 | 0.394 / 0.404 / 0.271 |
| 0.13M | 0.372 / 0.347 / 0.386 | 0.638 / 0.586 / 0.405 |

**Longer training does more.** The 0.92M bot without a teacher, trained 70,000 steps (`N5o`), beats the DAgger one of 30,000 steps 848 to 710, +0.72 (0.20).

**DAgger on top of that long training** (15,000 more steps at 3e-3, half of each batch from own games, taught by `N5o_0` + `N5o_1` with both views):
| | against N5o | real Nexto |
|---|---|---|
| N5o as it was | | -6.60 (0.17) |
| 15,000 more steps, no teacher | -0.33 (0.20) | -7.64 (0.23) |
| 15,000 more steps, DAgger | +0.33 (0.20) | -6.12 (0.21) |
| the teacher itself (four times the computing) | +0.19 (0.20) | -5.02 (0.22) |

Directly, DAgger against the same extra steps without a teacher: 736 to 693, +0.22 (0.18). So the gain is likely but small, and the size of it isn't settled.

## Speed, one processor core
| Network | Weights | plays, rows/s | learns, rows/s |
|---|---|---|---|
| the current transformer | 7.11M | 3,300 | 950 |
| plain 1,024 wide | 2.88M | 34,000 | 12,500 |
| plain 512 wide | 0.92M | 64,000 | 27,000 |
| plain 256 wide | 0.33M | 88,000 | 51,000 |

Plain networks include working out their extra inputs. The simulator alone gives 60,000 to 72,000 rows/s a core. **Not measured on a graphics card**, where the ratio can be quite different.

## Limits
- The teacher is two plain networks with 3 times the weights, not a transformer and not 50M. Whether a 50M network would play better than the 7M one is untested.
- First version of the vanilla loss scaled the 48 kept moves to 100%, which taught that all others are impossible (`DV*`, `DD*`). The table shows the version without that fault (`DW*`, `DE*`). In matches the two are not clearly different: vanilla 0.73 (one seed), 2.22, 4.09 behind the teacher, DAgger 0.59 and 1.20 (one seed each).
- More rows from own games (65% instead of 37.5%, one seed, 0.33M): 2.04 (0.27) behind the teacher, +0.59 (0.27) against the usual share. No clear answer.
- DAgger rows cost 1.5 to 3 times the training time, because the teacher answers in every second step.
- The 15,000 extra steps without a teacher made `N5o` a little worse. They restart at a higher learning rate and draw from fewer of Nexto's rows than `N5o` had, so part of DAgger's gain may be making up for that.
- No PPO was run.
