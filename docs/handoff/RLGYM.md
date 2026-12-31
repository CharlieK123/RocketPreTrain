# From our matches into RLGym (26 Dec 2026)

Asked by Charlie before the big run: are the inputs the same once PPO runs inside RocketSim and RLGym, and what does the move cost? No PPO or self-play was run.

## Same inputs, moves and timing

- `rlgym_env.make_env()` builds an `rlgym.api.RLGym` environment. Beside `nexto_bc.Match`, where every bot was scored, all 234 inputs were the same to the last bit in 176,000 rows, with goals, overtime, finished games and demolished cars (rocketsim 2.2.1, rlgym-api 2.0.0, rlgym-rocket-league 2.0.1, Linux). `test_rlgym_env.py` repeats it with 12,000 rows and with a whole bot, on Windows too.
- `remote/rlgym_check.py`: the same with the newest bot on the PC. Run there on 26 Dec with the trained bot `checkpoint_v4_all-improvements-with-Nexto_10-mean_4.pt`, boost plan and drawn moves included (`results/029-prepare-shards.txt` on `claude/pc-results`, code `d3f1b89`): 18,000 of 18,000 rows and 18,000 of 18,000 moves the same to the last bit, with 17 goals, 2 finished games, 3,028 rows in overtime and 90 with a demolished car. The two simulators drifted apart once.
- RocketSim isn't repeatable on Windows: two `Match`es with the same start and moves drift apart in 9 of 150 kick-offs, two environments in 9, one of each in 9 (first difference up to 0.01). On Linux none did.

## What an environment for this bot has to do

`rlgym_env.py` gets pads, the hit input, timing and the 279 moves right, `clean_shards.picking` hides, plans and draws. Goals lost per 5 minutes if it is forgotten, two lab bots (0.85M weights) against themselves, 480 to 1,440 minutes a line:

| Forgotten | Goals lost (standard error) | Score |
| --- | --- | --- |
| own turning (inputs 6 to 8) not hidden | 6.7 (0.3) | 137-784 |
| moves drawn from the plain odds instead of the squared ones | 4.2 (0.3) | 206-610 |
| "the ball has been hit" (59) always 0 | 3.4 (0.3) | 210-540 |
| clock, overtime, scores, kick-off (57, 58, 60 to 63) not hidden | 2.8 (0.3) | 254-525 |
| no boost plan | 1.2 (0.2) | 639-863 |
| always the likeliest move | 0.5 (0.3) | 355-400 |
| pad timers in the simulator's order | 0.4 (0.2) | 715-796 |
| pads always shown as ready | 0.1 (0.2) | 781-809 |
| the plan's luck drawn anew every move | -0.1 (0.2) | 761-741 |
| every move one tick late (RLGym's `rlbot_delay=True`) | -0.4 (0.2) | 1,174-1,068 |
| nothing, to show the noise | -0.2 (0.2) | 769-734 |

PPO also has to
- use the odds that the move was drawn from (the network's logits times 2) for its log-probabilities,
- keep each row as the bot saw it, with the drawn tank in inputs 6 and 7. The luck of the draw lasts up to 3 seconds, so it can't be drawn again from the row,
- leave the inputs alone: `standardize_obs=False`, as in RLGym's own guide.

## Rows from replays against rows from RLGym

1,615,611 rows of games between two lab bots in the simulator, stored twice: as RLGym sees them, and as a replay holds them (car bodies 6.3 ticks old on average, ball 3.5, uneven), the latter through `fix_orientation`, `fast_rows`, `smooth_rows` and `unfold`, with the move that was in force at the car body's time as label. Two trainings of each kind (0.85M weights, 4,650 steps of 1,024 rows), 480 minutes per pair, network alone at temperature 0.5.

| Match | Score | Goals per 5 minutes (standard error) |
| --- | --- | --- |
| RLGym rows against replay rows, four pairs | 1,591-1,269 | +0.84 (0.15) |
| replay rows, the last 750 steps on RLGym rows, against replay rows only | 801-716 | +0.44 (0.21) |
| the same against RLGym rows only | 691-828 | -0.71 (0.21) |
| replay rows with RLGym's exact flags (16 to 19, 42 to 45) and pad timers, against plain replay rows | 622-850 | -1.19 (0.20) |

So this cost comes from learning on replays, is part of every score so far, and isn't added by RLGym. Exact flags on late bodies are worse than flags worked out from those bodies, as the PC does it.

Physics against 130 public 1v1 games (medians, in brackets the same test on simulated games recorded like replays): ball after 2 s of flight 1.3 units off (0), its speed after a touch on the ground 7 to 9 off a change of 640 to 790 (6 to 7), in the air 9 to 15 (2 to 25), a car after 1 s of recorded controls 17.5 units off 1,400 (8 to 9).

## In the real game

Charlie played the big run bot (`checkpoint_v4_all-improvements-with-Nexto-plain_all-mean_20.pt`) 1v1 in Rocket League itself over RLBot v5 on 27 Dec 2026 (`results/032-play-big-run.txt` on `claude/pc-results`, commit `fed0af7`, code `e48a5c9`, `remote/rocket_league.py`). The bot won 12-3 in 5 minutes. One match, one opponent.

- It chose 5,102 moves, 99.8% of them 8 ticks after the last one (longest 9).
- The car's own moves driven again in RocketSim: 8 ticks later the car was within 0.03 units of the simulator's place half of the time on the floor (95% within 1.76, 1,621 moves) and within 0.04 in the air (95% within 2.04, 330 moves). RocketSim compared with itself in the same way gives 0.00 to 0.58 and 0.9 to 4.8, so no difference was found beyond the check's own error. Left out are moves with a jump, flip or handbrake, and those near the ball or the other car.
- A delay of 0 ticks fitted best (0 to 3 were tried), though a move took the PC 11.0 ms and a tick lasts 8.3. That can be right if the game is drawn about 60 times a second, as it then does two ticks at once and waits 16.7 ms, but this wasn't measured. The estimate finds delays of 0, 1, 2 and 3 ticks that were put into simulated games. Later matches print how often the game shows something new and how well each delay from 0 to 6 ticks fits.

**Second match, 30 Dec 2026,** against the best bot (own feed-forward networks, `...plain-own-FFNs_all-mean_20.pt`): the bot won 8-0 in 5 minutes (`results/040-play-best-bot.txt`, commit `a72b554`, code `64fe80e`).

- It chose 4,790 moves, 99.4% of them 8 ticks after the last one (longest 32). A move took 10.7 ms, the slowest 1% over 19.7 ms. The first match's bot, with 7.1M weights and without `faster`, took 11.0.
- On the floor half of the time within 0.04 units of the simulator (95% within 2.54, 1,314 moves), in the air within 0.04 (95% within 1.27, 257 moves), as in the first match.
- Delays of 0 to 6 ticks leave the simulator off by 0.414, 0.584, 0.822, 1.036, 1.193, 1.310 and 1.393 units, judged by 880 moves that differ clearly from the one before. So 0 fits best, and 1 is worse by 0.170 (standard error 0.018).
- The game showed something new 116 times a second. So it isn't drawn at 60, and that explanation for a delay of 0 is wrong. Why a move that takes longer than a tick still fits best without a delay isn't known.
- After the match the window ended with a `ConnectionAbortedError`, because RLBot had closed before the player typed q. Fixed, the job counts as failed for that reason only.

So nothing here asks for a delay or other physics in PPO's simulator. Jumps, flips and touches in the real game haven't been compared.

Limits: small bots, a simulated kind of replay, one shape of car (Octane). Not tested: bumps and demolitions against real games, PPO itself.

## Many matches at once, and the first PPO job (29 Dec 2026)

- `remote/many_matches.py`: hundreds of arenas of the RocketSim 2.2.1 package, moved with one call (`Arena.multi_step`, all processor cores), all rows worked out together by the same `ObservationBuilder`. Nothing has to be compiled. Beside `nexto_bc.Match` from RLGym's own kick-offs with the same moves: 27,772 rows, largest difference of any input 9e-6, with touches, pads, demolitions, goals and the kick-offs after them (`remote/test_many_matches.py`, on Linux). About 70,000 rows a second with all inputs on 4 lab cores.
- **Its kick-offs were wrong until 31 Dec 2026.** RocketSim's `reset_kickoff` leaves `wheels_with_contact` at False, RLGym's `KickoffMutator` puts the cars on their wheels. So in the first decision of every kick-off, about ten a match, both bots were told that their wheels are in the air and that they have a flip (inputs 16, 17, 42 and 43). No bot has ever learned from such a row. The older test let both simulators begin with `reset_kickoff`, so it couldn't notice. In that decision three small bots that never jump there jumped in 8 to 44% of the kick-offs, and boosted in about half of them instead of nearly always. And after a goal the old cars took a little of their last moments along: one in ten was more than 0.1 units off after the first decision, at most 0.85, and up to 21 after a second. Now each kick-off gets new cars that stand on their wheels, as in RLGym, and the test begins with RLGym's own kick-offs, at all five spots and after goals.
- **What was made with the wrong ones:** the matches of job 055, which don't count, and the PPO of `remote/small_tests.py`, both its trainings and its matches (job 044, which is through, and the 15 finished parts of the long list), and everything that the lab found out about PPO with `remote/fast_sim`, whose C++ calls the same function (read in its source, not run). Both sides of each comparison had them, and PPO learns from these rows, so those results aren't void, but the bots start each kick-off in a way that no scored match has. `small_tests.py` keeps them (`lifted=True`), because its parts can only be compared if all have them. **PPO that starts anew has to begin without**, as `remote/ppo_test.py` now does. The scores of all other jobs come from `nexto_bc.Match` and aren't touched by this.
- `remote/fast_sim` (C++, for the lab) is built from RocketSim 2.1.1, the newest source release on PyPI. Its inputs are the same to 1e-7, its driving isn't: boost accelerates by 1,060 uu/s² on the ground instead of 991.7, and after 15 decisions of random moves a car is 2.4 units off (median, at most 10.8). Compare bots only within one of the two.
- RLGym's engine uses 33.3 boost a second and RocketSim itself 33.33. Whoever drives an arena without RLGym has to set that, or the inputs drift.
- `get_gym_state` turns a demolished car a little, `Car.get_state` doesn't. A pad that is taken again within the 8 ticks in which it came back only shows in its timer.
- `remote/ppo_test.py`: three copies of the best bot learn by PPO against themselves for equally long: normal, prepared with the critic's task, prepared with latents as well (`model/foresee.py`). Goals only, a KL tether to the best bot, the boost plan drawn on the device, a step size that follows the change per round. Its docstring says the rest.
