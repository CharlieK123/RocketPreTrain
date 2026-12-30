# A critic that classifies, and a LayerNorm in front of it — 30 Dec 2026

**Question:** do two changes from papers help PPO of a 4-block entity transformer that starts from BC? The critic as classification (HL-Gauss, arXiv 2403.03950, 2608.02181), and a LayerNorm on the tokens that it reads, because the network has none after its last block (arXiv 2002.04745). Does the network wear out in PPO (arXiv 2405.00662)?

**Answer:** neither shows a clear gain, both together don't either, and no sign of wear up to 2M decisions. Keep the squared error. Longer PPO and big bots aren't tested.

**Code:** `Agent.judge_as(classes, steady)`, `Practice(check=5)` (the signs, in the log), base commit 89006bc. All off unless asked for. Tests: `remote/test_foresee.py`, 17 pass.

## Setup
Lab, processor. Four BC bots without latents, 64 wide, 4 blocks, 0.84M weights, 8,000 steps of 1,024 rows, best quarter of 1,200 public games (40 games held out). From each one the same PPO per kind: 256 matches of 96 decisions a round, 2M decisions, Adam steered to a KL of .01, 2 epochs of 4,096, clip .2, tether .03, one shared network. 51 classes from -1.1 to 1.1, a bell of 0.75 classes.
Every bot of a kind against all four of the other, 128 games of 5 minutes each, 2,048 games a line. Error: by how much the bots of a kind differ.

| | Goals a game |
|---|---|
| classification v squared error | +0.12 (0.21) |
| LayerNorm v none | +0.25 (0.15) |
| both v neither | -0.10 (0.21) |
| better-taught critic v the usual (squared error) | +0.13 (0.30) |

The first three have a critic that learned for 12 rounds at 1.6e-3 before PPO. The usual one has 5 rounds at 4e-4, so its bots spend a little less time. All four usual bots beat their own start, by 3.4 to 5.5 goals.

## How fast the critic learns, with the network still
Share of the real discounted outcome that it explains, in matches it didn't learn from. One bot, one try each:

| Critic | Rate | 5 rounds | 8 | 16 |
|---|---|---|---|---|
| squared error | 4e-4 | .11 | .15 | .18 |
| squared error | 1.6e-3 | .16 | .19 | .21 |
| 51 classes | 4e-4 | .02 | .06 | .15 |
| 51 classes | 1.6e-3 | .14 | .18 | .21 |
| 11 classes | 1.6e-3 | .12 | .17 | .20 |
| LayerNorm, squared error | 4e-4 | .09 | .13 | .17 |
| LayerNorm, 51 classes | 1.6e-3 | .04 | .11 | .18 |

A classification critic at the usual rate knows next to nothing when PPO begins. The higher rate makes both learn faster, but that didn't show in goals. The first try, with 5 rounds at 4e-4, was stopped for that reason and no matches were played with its two classification bots. The settings were chosen on start bot 0 by this table, not by goals.

## Signs of wear, from the first round to 2M decisions, 20 bots
- Directions in use after the last block, of 64: 23 to 28 at the start, 21 to 28 at the end.
- Size of the numbers there: 2 to 26 at the start, depending on the BC training, mostly within a fifth of that at the end (furthest: -30% and +21%).
- Units that no row wakes: none in the last feed-forward networks and the move head. In the critic's head up to 13%, and 0 in all eight bots with the LayerNorm.

Files, bots, every match: shared folder `investigation/shared/jepa/critic/`.
