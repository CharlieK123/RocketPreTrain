# Recommended roadmap — small controlled tests before scaling

Goal: establish why human replay BC is substantially worse than the strong exact Nexto baseline and whether pretraining accelerates PPO. This is a proposed experiment plan, not a claim tests have already run. Prioritise causal comparisons over bigger models.

**Update 2026-12-25:** the plan since Charlie's direction of 24 Dec: copies of people from the shards, no Nexto labels, no self-play yet. The Nexto bot is the yardstick, and bots are scored by their network alone, without our picking rules (Charlie, 25 Dec). Next, in this order:
1. Done: `remote/all_improvements.py` (jobs 020 and 021), every change that won with small bots in one bot, on the ten shards and 39M rows. It beats the Nexto bot after 15M rows by 0.79 goals a game, the bot before it lost by 3.49.
2. The dribbling (Charlie, 25 Dec): it always dribbles, slows down towards the goal, and its flicks don't work. Learned, not as rules. The lab's fix was a practice after the big run, `remote/practice.py --judged` ("Judged practice" in EXPERIMENTS.md). **Charlie took it out on 26 Dec 2026** ("no remove it"), so it isn't on the queue, not in the big run and not after it. It has never run on the PC's bots. In the lab the small bots then score as often from attacks on a waiting defender as a bot taught by Nexto. Also anything else that loses performance. Done on the ten shards and stays: steadier places of cars and ball (`remote/smooth_rows.py`, `remote/all_improvements.py --fix smooth` and beside it the same with `--scores --workers 6`), +0.27 (0.11) goals per 5 minutes in the lab, +0.87 (0.21) a game on the PC against the same bot without it, one training each (jobs 023 and 024). It doesn't change the dribbling. Next: places and speeds of both cars and the ball 4, 16 and 64 times magnified (`Model(sight=True, fine=True)`), +0.30 (0.09) in the lab over four trainings a side with a transformer 35 times smaller. All new trainings have it, bots without it load as before. On the PC it's level with the bot before it, +0.18 (0.19) a game, one training each (job 026). It costs no time, so it stays. Nexto's play in a quarter of every batch does change the dribbling and wins 1.86 (0.20) a game on the PC (job 026).
3. The big run, `remote/all_improvements.py --all --nexto --plain`: the recipe on 109 shards, five passes, a quarter of every batch from Nexto's own play (the mix that won 1.86 a game in job 026). The labels of those rows are what Nexto does when it sees only what our bot sees (`remote/plain_nexto.py`, 771-648 in the lab, two trainings a side). About 371,000 steps, 8 hours at the PC's measured 26,500 rows a second. It first lets Nexto play 10M more rows against itself, because the 5M that are here would come 35 times and be learned by heart. Charlie's go came on 26 Dec 2026 (06:24 UTC). They would rather not leave the PC on for a night, so a Colab version is being built, and the PC's version can be closed at any time: it goes on after the last quarter of a pass, about 25 minutes of training. The ten-shard bot didn't learn its games by heart (job 022), so passes, rate and network stay.
4. No self-play until the supervised bots are settled (Charlie, 24 Dec).

Dropped or replaced: the Decision Transformer (tested in the lab, worse), `remote/same_training.py` and `remote/more_shards.py` (not run, 2 has their best parts), a memory or past inputs, AlphaStar's plan input and hold times.

Judge a bot by how it plays as well as by goals: `remote/style.py` prints every bot beside people after each match.

Settled by 007, don't repeat on the ten shards: labels from later rows and the timing repair (both hurt calm bots), V4 labels against V2 labels (V2 wins with both shifted; V4 labels on their own row lost to the Nexto bot, V2 labels on theirs beat it).

## P0. Preserve and quantify the successful exact baseline
Read `checkpoints/nexto_exact/history.json` and checkpoint state dict, record actual epoch results, data/table hashes. Verify all 21 completed parts, counts, distribution, demo exclusions; calculate repeated obs/action rate within/between splits if concerned about repetitive kickoffs. Confirm shape [B,90], finite logits, exact controls at sim step, both teams. Existing dataset contains no replay/game IDs, so for deeper dedup use new collection metadata, not fabricated group IDs. Keep E1 and best/E3/E7 if present. If E1 visually beats previous bots, quantify this on standardised test seeds before making a strong claim. Greedy vs sampling is another confound (Nexto play defaults greedy; old replay viewer often sampled). Compare both at matched sampling settings.

## P1. Exact 90 vs mapped 279 (no new collection)
Generate bijection mapping each of 90 teacher vectors to exact row in 279 CSV:
```python
native = np.load(data / "action_table.npy", allow_pickle=False)
expanded = load_action_table()
matches = (native[:, None, :] == expanded[None, :, :]).all(-1)
assert matches.shape == (90, 279)
assert (matches.sum(1) == 1).all()
mapping = matches.argmax(1)
assert np.unique(mapping).size == 90
assert np.array_equal(expanded[mapping], native)
```
Use same flat observations, hard labels via mapping, seed, epochs, optimiser and held-out data. Train from scratch with 279 logits. Save separate path and embedded table/mapping. Evaluate unmasked 279 policy and restricted-to-90 subset as diagnostic (report both). Extra 189 classes have no positive labels in this experiment; improvement can only establish output head size itself isn't fatal, NOT that genuine larger action usage has no cost. Match evaluation policy and seeds. Inspect probability mass assigned to unsupported classes. Consider an intermediate run with correctly executed 279 perturbations to test actual 279 coverage when needed, not synthetic mislabelled expert IDs.
Expected conclusions: if mapped 279 as good as 90, larger output count alone unlikely primary issue. If restricted good but unmasked bad, unsupported action probability affects rollout. If both poor, investigate optimisation/action mapping and class imbalance. Do not change observation/model/corpus simultaneously.

Implementation is pending: current `nexto_bc.py` expects N_ACTIONS=90 in collectors/checkpoints/train/play. Extend cleanly with explicit action table, separate output/model config, strict compatibility, retaining existing 90 behavior. Unit test with actual table, mock and real small batch smoke, save/reload viewer.

## P2. Observation parity audit (high priority; can proceed independently)
**Update 2026-12-24:** the orientation part is confirmed and fixed (see CURRENT_STATE). The ten-shard cache was rebuilt and V4 retrained for 1 epoch with everything else identical: it clearly beat the old V4 and still lost to exact Nexto BC. Items below remain useful for the other features.
1. Set up known reproducible RocketSim states: ground yaw 0/90/180, upside-down, pitched and rolled, wall drive, aerial with angular velocities, jump/dodge phase, zero/full boost, pickups, demo and orange perspective. Serialize through actual production-style raw-state exporter/converter or reproduce exact exporter in test fixture with documented conventions. Do not fabricate a convention merely to make parity test pass. Inspect source raw orientation against RocketIDM's B2 feature builder and native exporter, compare real replicated anchor frames where possible. 
2. Compare all 234 `from_sim` vs `from_bc` features per feature (not only overall mean): quantiles abs error, bias, missingness, distributions, conditional airborne/ground/walls, time shifts, pad IDs. Distinguish FP16 rounding from reconstruction approximations and wrong mathematical transforms. Ensure both perspectives match (proper z rotation, score mapping, pad reversal), no future info. Audit which samples were excluded. 
3. Check basis dot-products/determinants, fwd and up directions vs known simulator, angular velocity integration vs relative orientation. Derive sign transforms and fix once verified. ContactProbe physics needs correct orientation too. Test simulator-created known ground contacts and replay timer event alignment. 
4. Compare control output divergence on paired observations from trained exact policy, not just feature RMSE. Report action disagreement / KL conditionally; large discrepancies could account for gameplay. Split by mechanics to localise. 
5. Rebuild caches under new signatures only after a fix, not same path. Compare human V4 policy retrain under identical everything except corrected features, plus paired sim observation evaluation. No large B2 transfer for a 1-shard pilot.

## P3. Exact vs IDM on matched synthetic transitions
Current stored exact obs/IDs lack raw trajectory, so generate an instrumented small Nexto collection (e.g. 100–500 games scaled based on results) retaining chronological simultaneous simulator states, native mech flags, raw B2-format replication and timestamps, exact executed controls per tick, previous action, pad states, game IDs and all actor-viewpoint metadata. Export clean and async/quantised versions with authentic conventions, not generic random noise. Run frozen V2 and V4 labelers with their exact intended feature builders and context. Validate source row alignment, action table, shape and masks. Align target actions with actual transition, no future in student features. Label direct exact index mapping, inferred distributions separately; score exact, compatible and control axes; compare errors by event and timing. If training differences matter:
- Test A: live obs + exact 279 labels vs live obs + inferred 279 labels (same rows).
- Test B: live obs + exact vs reconstructed obs + exact (same rows and labels). Evaluate on common live obs.
- Test C: inferred + reconstructed matched pipeline, if useful as factorial interaction.
- Optionally hard V4 top1 vs V4 soft top16 vs ground canonical group targets to isolate label distribution objective. Make hard/soft comparisons with comparable metrics; report target entropy and tail coverage explicitly.

This factorial directly disentangles labelling vs observation mismatch within Nexto domain. It does not prove human generalisation. Real human distribution may have fundamentally more uncertainty, state aliasing, and advanced mechanics missing in teacher. Do not insist IDM hardware scaling resolves an information-theoretic ambiguity.

## P4. Demonstrated mechanics & human behaviour
Inspect `RocketBC/view_expert_rollout.py` / `check_action_fidelity.py` to play V4 actions in short open-loop RocketSim from true recorded poses. Legacy assumes earlier loader/action conventions; audit timing, angular and orientation before using. Compare short oracle-valid rollouts rather than expecting long open loops to reproduce human game, because async state/hidden flags diverge. Use richer HF replay partial event labels for calibration; no genuine full human aerial axes. 
If P2/P3 show IDM labels still weak, improve label timing/compatibility/objective or use teacher imitation and PPO instead. If data missing for human intent, more IDM capacity alone is not solution. Evaluate actual mechanics (speedflip, half-flip, wavedash, recovery, air dribble, flip reset) with separate test scenes if possible; current Nexto may lack those demonstrations. Ground/air conditional class canonicalisation and factored head are ideas, not presumed improvement. 
If uncertainty in policy inputs limits behaviour even with clean teacher data, test previous action and short causal temporal history. Match observation shape and sources at training and PPO. Add feature ablations rather than adding every reconstruction output.

## P5. PPO
Once useful initialisation established, run PPO with discrete native 90 or 279 based on controlled evidence. Native 90 is a viable controlled starting point; do not assume it permits all desired mechanics. Ensure action parser and obs parity, rollout logprob/categorical distribution, critic head/normalisation, reward scale, GAE terminal/truncated bootstrapping, policy clip/entropy/gradient. Compare scratch same architecture, exact Nexto BC initialise and (if improved) human BC initialise. Use fixed rollout seeds and eval scenarios; plot quality versus environment steps and wall-clock. Quantify CPU simulation vs GPU inference utilisation. Only then decide on more pretraining, JEPA auxiliary loss, architecture expansion, distillation or huge relabel runs.

## Evaluation checklist for each run
- Data split by games, same valid masks when comparing, hash/version/seed recorded, no overlapping future windows across split.
- Smoke small real (not solely mocked) batch, encoder dimensions, action equiv mapping, gradient finite, train + val + checkpoint load + viewer. Check both team views.
- State/action time alignment and intended control vs actually executed active car; ignore stale demo last_controls while exclude affected labels, not other mismatches.
- Detailed mechanics and behaviour metrics; save actual logs + manifest and checkpoint hashes. Do not substitute a single overall accuracy metric for gameplay.
- Report both positive and negative results, uncertainties, and cost. Avoid repeated long failed jobs. Test resume from interruption. No automatic B2 overwrite, no full relabel without explicit decision, no checkpoint deletion without permission.
