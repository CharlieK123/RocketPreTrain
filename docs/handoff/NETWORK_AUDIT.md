# Are the networks and their code right? (30 Dec 2026)

**Question:** does any network lose goals because of a bug or a bad design choice, and above all the diffusion predictor (DiT) of La-JEPA?

**Answer:** no bug was found in any of them. The DiT's design does cost it goals (below). Everything here was tested against something known, except where the table says it was only read: a second version written from the description, a made-up world with a known answer, or the simulator itself. The tests of the mirror and of how moves are picked were also given a wrong version, and noticed it.

## What was tested
| Part | Test | Result |
|---|---|---|
| Big run bot and best bot (`main.Model`, own FFNs, 8 blocks) | the network written out again in plain PyTorch, same weights | odds differ by at most 4e-7, gradients the same |
| Its 246 worked-out inputs (`model/sight.py`: field geometry, path of the ball and of the car) | worked out again from the definitions in 4,000 made-up moments; the ball's path against RocketSim | the same. Median error of the path 1, 4, 28, 138, 256 units after .25, .5, 1, 1.5, 2 s (straight on: 21, 84, 337, 779, 1,380) |
| Left-right mirror | rows, and 1,200 moments driven in the simulator for three moves with the mirrored and with the normal move | exact. With the move left as it was, 92% end more than 5 units off, so the test notices a mistake |
| Is every part used? Four trained lab bots (normal, La-JEPA, DiT, and the DiT inside the bot) | loss on 8,000 unseen good plays with one part switched off at a time | yes. Each attention and each feed-forward network is worth .07 to .36 (loss 3.42 to 3.45), looking at the other tokens .13 to .49 |
| How a bot picks its move (temperature .5) | 40,000 picks from made-up odds | fits (chi square 10 for 10 moves; 15,020 against the odds as they are) |
| Muon | which weights it turns | every matrix of every network, nothing 3-D is left to AdamW at Muon's high rate |
| Half precision on the graphics card (bfloat16, LayerNorm in full), imitated on a processor with two trained lab bots | odds and gradient of the same 1,024 rows in both | .7 to .8% of a row's odds move. After Muon the gradients are .997 alike, those of two batches only .08. So rounding is no reason for anything |
| Rows are kept with 11 bits a number (float16), in play the bot gets 24 | the rounding undone at random, two trained lab bots | .06% of a row's odds move. One row in 4,096 moves a lot: a ball on its way to the post, where the path says goal or bounce |
| Training rows (`fast_rows.py`, `smooth_rows.py`, `on_time.py`, `every_play.py`, `pick_plays.py`, `flips.py`, `prepare_shards.py`), Nexto's rows (`nexto_bc.py`, `more_nexto.py`, `plain_nexto.py`) | read line by line, their own tests run | nothing found. This is reading, not proof |
| The training loop (`model/train.py`, `loader.py`), the speed test (`faster.py`), the lab's own training and matches (`fit.py`, `nexts.py`, `rules.py`) | read line by line | nothing found. Sides alternate in the lab's matches, goals count for the right bot. That playing four moves per look loses 4 to 7 goals has no bug behind it that I could find |
| Entity transformer, encoder-decoder in the lab (`ent.py`) | 26 kinds, also five tokens and four moves, against a version written from the description, same weights | odds within .005 in the lab's half-precision C kernels, gradients .9999 alike |
| The same at full size (`model/entity.py` in PR 31, f0e39a8), and how the next moves are learned | 18 networks against a version written from the description; 9,000 next moves against a slow search; the loss against slow sums, with the mirror and with missing rows | odds the same to 4 decimals, gradients too; none wrong; the gradient of all 163 weights the same |
| La-JEPA and DiT (`model/foresee.py`) | a made-up future with a known best answer; 58,151 pairs of now and later on real games; gradient on the bot for each amount of noise | learns the known answer, no pair crosses a goal, a reset or a gap; the loss reaches the bot at every amount of noise |
| Who scores next (V, W), kinds of situation (F, Z) | 850 unseen goals looked up in the games; a teacher whose thought is the row number | the ball flies into that goal in all 850, 2% of the goals are missed and count as unknown; right moment, game and player everywhere |
| The other player's move, the DiT beside the simple predictor, the critic with a network of its own | the ball's place from both players' rows; times and gradients | the right rows (0.8 units apart, 84 with the next row), nothing of critic and predictor reaches the moves |
| PPO (`foresee_ppo.py`) | advantages against slow sums from the definition; a made-up world with a known best move | the same; from 35% to 85% right moves. Both simulators were read, not tested against each other again |

## The DiT
Its code does what its description says. What costs the goals is how it's built. Goals a game after the same PPO; in brackets the standard error between trainings, where there are three. PC: job 044, results/044-dit-future-predictor.txt on claude/pc-results.

| DiT, .3 to 10 s ahead, against | PC, 64x2, 3 trainings each | PC, 128x4, 3 each | lab, 64x2, 2 each |
|---|---|---|---|
| today's La-JEPA (simple predictor, .3 to 1 s) | -1.18 (0.31) | -2.20 (0.46) | -1.98 |
| the same network without noise | -0.32 (0.33) | -0.71 (0.41) | -0.67 |
| normal BC | +0.80 (0.41) | +0.49 (0.59) | +0.14 |

One change at a time (lab, 0.48M weights, 64 wide, 2 blocks, 3M decisions of PPO, each bot against the same five La-JEPA bots, whose mean is 0):

<!-- lab -->
| Predictor | Distance | Noise | Told the presses | Strength after PPO, each training |
|---|---|---|---|---|
| simple, 1 block (La-JEPA) | .3 to 1 s | no | yes | -0.89, +0.12, +0.10, +0.20, +0.46 |
| simple | .3 to 1 s | no | no | -0.18, +0.84 |
| simple | .3 to 10 s | no | no | +0.44, -0.87 |
| simple, with the noised later tokens | .3 to 10 s | yes | no | -0.75 |
| DiT's network | .3 to 1 s | no | no | -0.53, -1.09 |
| DiT's network | .3 to 10 s | no | no | -1.09, -1.53 |
| DiT | .3 to 1 s | yes | no | -0.83, -1.32 |
| DiT | .3 to 10 s | yes | no | -1.71, -2.24 |
| DiT inside the bot's own blocks, close to the paper | .3 to 10 s | yes | no | -2.56 |
| none (normal BC) |  |  |  | -2.46, -2.34, -1.57 |

Together, least squares over the 18 trainings with a predictor beside the bot: the DiT's network -1.1 (0.3), the noise -0.5 (0.3), looking 10 s ahead instead of 1 -0.7 (0.3), not being told the presses +0.4 (0.4). In brackets the standard error. Two trainings of one kind differ by about 0.5.
<!-- /lab -->

So no single choice is to blame, each seems to cost something:
- **The network.** The DiT is a second network beside the bot, of its size (476,800 weights, the bot has 478,112), that reads the bot's last tokens through cross-attention and is thrown away after BC. The simple predictor adds one block to the bot's tokens themselves. That this is why it teaches the bot more is an explanation, not tested on its own.
- **The noise.** It loses in all three separate comparisons: -0.5 (0.3) in the lab, -0.3 (0.3) and -0.7 (0.4) on the PC, together -0.5 (0.2). A noised later moment gives part of itself away, so the loss teaches less about now: of what the bot's tokens can still add, per row, the simple predictor's loss carries .35, the DiT's without noise .23, with noise .20.
- **The distance.** Few questions are about the far moments, and those teach little. Only half of the rows it learns from have a moment 10 s later that no goal, kick-off or gap cuts off, so of all questions a third are about .3 s and a tenth about 10 s. And of the loss at .3 s what is known now can explain 33%, of the loss at 10 s 11%.
- **A small DiT**, today's predictor (one block on the bot's own tokens) that also gets the noised later tokens, ends at -0.75. The sum of the parts above had said -0.74 before it was trained. So it's better than the big DiT, by 1.2 goals, and still behind today's La-JEPA. One training.
- **Built closer to the La-JEPA paper** (arXiv 2611.08156, section 3.1) it's worse. There the World DiT itself reads the present, the action network looks at its keys and values in every layer, in play too, and only the later tokens are dropped. Our stand-in for that sends the noised later tokens through the bot's own blocks, next to the tokens of now, which never see them. That bot copied people worst of all (loss on unseen games 2.754, DiT 2.72, La-JEPA 2.69) and stayed last after PPO. Half of the gap is there before PPO: straight after BC it loses to two La-JEPA bots by 1.2. It's one training, and a bot of 0.48M weights has little room for two jobs. The paper's targets also come from a frozen, pretrained image encoder, ours from a slow copy of the bot.

What to use instead for the far future: odds over kinds of situation 3, 6 and 10 s ahead (`foresee_kinds.py`, "picture" in `small_tests.py`). They can say "either of these" without noise. Beside today's predictor they are at +0.36 (0.33), five trainings each, so not proven better yet, but not worse.

## A measure before PPO, in ten seconds
How much of who scores next can a straight-line reader (ridge) get out of the BC network's tokens, in games that small bots played? Between the means of 14 kinds of bot it goes with the strength after PPO (correlation .84), and inside a kind, from training to training, too (.44, chance .03): .01 more is about a quarter of a goal. Normal BC has .10 to .12, all kinds with a DiT .157 to .174, simple predictors .156 to .200, with kinds of situation on top .20 to .22. So normal BC throws away what a critic needs, and the predictors mostly keep it.

It fails for bots that were taught exactly that (who scores next), and for the DiT inside the bot's own blocks: .17, but 2.6 goals behind. It tells what the critic can read, not how well the bot plays. So use it to drop a design early, never to choose one.

## PPO
- **Its own turning stays hidden.** All bots are blind to how fast their own car turns (`HIDDEN` in `model/foresee.py`), because in BC a bot that sees it copies itself. PPO has no such reason, so three La-JEPA bots got it back for PPO, through a new layer that starts at zero. No gain: against their twins from the same BC, with the same PPO, -0.09, -0.34 and -0.35 goals a game, mean -0.26 (0.09), five matches each.
- **A new input in PPO needs help.** 3M decisions move a weight by only about .006, and a usual weight is .2. A layer that starts at zero therefore stays all but unused: in the first try the turning moved .2% of a bot's odds, only 30 times louder 2 to 3%. That loudness may also be what costs the quarter goal above.
- **The luck is in BC, not in PPO.** Three BC bots that had ended unusually weak or strong went through PPO again with another seed (three matches each). So did, nearly, the three of the first try above, which hardly used their new input. They end about where they ended before: -0.89 and -0.56, +0.84 and +0.52, -0.87 and -0.77, +0.12 and -0.05, +0.10 and -0.03, +0.20 and +0.14. That is about .15 goals of luck for a run of 3M decisions of PPO, no more than the matches leave open, while two BC trainings of one kind end about .5 apart. So a comparison needs several BC trainings, more PPO runs from the same one hardly help. And of several BC bots of one kind it's worth keeping the one that is best after PPO.
- The share that "the critic explains" in the logs (82 to 87%) is measured against returns that hold the critic's own later guesses. Against what really came, four bots after 3M decisions reach 40 to 46%, whatever they started from. It isn't a number to compare kinds by.

## Not tested
- Whether any of this holds for the big bot (24M weights, 8 blocks). All trainings here are small bots.
- A bigger weight on the DiT's loss. It always had 1, as the simple predictor has, though it teaches the bot's tokens less per row (.20 against .35, above).
- The two simulators against each other (done before, RLGYM.md).
- Another LayerNorm after the last block, before the moves. Pre-norm networks usually have one, ours don't. For the critic alone it gave no clear gain (`CRITIC.md` on another branch).
- The scores of the entity networks come from one training each so far, at equal steps. The only network trained twice came out level with itself (+0.03, error 0.17), so there luck between trainings seems smaller than after PPO. The encoder-decoder with one full block learns about 1.4 times as fast, so at equal time it stands better than its score says.
- The tests above ran on a processor, not on a graphics card. The PC's training (job 044) did run on one, and ranks the predictors the same way.

The scripts of these tests are in the project's files, `network-audit/`, with an overview in its README.md.
