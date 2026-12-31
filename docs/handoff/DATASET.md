# Replay data, labels, and cache contract

## Backblaze B2 inventory
Bucket `BC-data-rl`, user-owned. Historical estimate 1.5M 1v1 replay games (~300GB raw original dataset discussed earlier; 10Hz older corpus vs current 15Hz export should not be conflated). No current bucket listing was performed for this handover: verify full counts/sizes and rank availability before estimating transfer or compute. Current BC uses 15Hz GC subset, first ten shards.

**What is known of the size (27 Dec 2026).** Job 013 listed the folder `gc`: 1,083 shards with V2 labels, 439 GB together with their raw states. Shard 0's JSON names 500 replays (2,631,096 rows, 5.8 minutes a game, February to April 2021: 111 SSL, 96 GC3, 147 GC2, 85 GC1, 61 marked only Grand Champion), so `gc` holds about 541,500 games if the other shards are as full, and SSL games are among them. The other shards may be from other years and mixed otherwise. Their sizes say so: 100 shards are 39.6 GB, and each of the 109 of the big run gave about 1.05M best plays. The big run therefore learned from about 54,500 games, a tenth of `gc`. All of `gc` would be about 1.13 billion best plays and 290 GB once prepared. The rest of the 1.5M games should be SSL and Champion 3 (Charlie, 27 Dec 2026). How many of each there are, and how many have labels, `remote/count_games.py` will say: no other folder has been listed. The labels of `gc` took 20.6 seconds a shard (its `.idm.json`), about 6 hours in all on a Colab L4 (Charlie's report in IDM_HISTORY). Don't count games by rows per weight, as "4,800 games are 90 shards" in earlier notes did: 90 shards are 45,000 games.

| Object prefix / example | Meaning |
|---|---|
| `v2-15hz/gc/shard_00000.zst` | Raw states |
| `v2-15hz/gc/shard_00000.json` | Metadata: shape, dtype, feature_names, replays with starts/lengths, event info |
| `v2-15hz/gc/shard_00000.events.bin` | Raw event stream |
| `v2-15hz-idm-v2/gc/shard_00000.idm.npz.zst` and `.idm.json` | V2 inferred controls and metadata |
| `v2-15hz-idm-v4/gc/shard_00000.idm.npz.zst` and `.idm.json` | V4 mixed pilot labels, only first 10 verified relabel scope |
| `v2-15hz-idm-v4/gc/relabel_complete.json` | Authoritative V4 completion manifest with per-shard hashes, source hashes, checkpoint, exact_v2_valid_mask policy |
| `models/rocketidm_b2_seq_ep20.pt` | 22MB V2 SeqIDM checkpoint |
| `datasets/production_b2_data.zip` | ~665.7 MB legacy synthetic dataset |
| `idm-v3-experiments/20261221T045749Z-0ed5629a/combined_v3/best.pt` | V3 checkpoint (~22 MB) |
| `idm-v3-experiments/20261221T045749Z-0ed5629a/complete.json` | V3 completion manifest |
| `idm-v3-human-benchmark/20261221T054950Z-51f7941f/sample.json` | 40 sampled games, 10 each GC1/2/3/SSL, benchmark selection |
| `idm-human-v4/part1-pilot-v1/` | HF richer native replay extraction pilot, 100 games |
| `idm-human-v4/part2-pilot-v2/` | Aligned partial human supervision/labels (100 games) |
| `idm-human-v4/part3-pilot-v1/` | Mixed vs control fine-tune, metrics, manifests, checkpoints; `mixed/best.pt` is V4 production pilot |
| `idm-human-v4/v41-5hour-v2/` | Larger V4.1 600-game collection and feature packs; prior failed attempts `v41-5hour-v1/` |
| `idm-human-v4/v42-continue-v1/` | Larger capacity continuation run, manifest & checkpoint blocks, not production-selected |

Only access with authorised B2 credentials, never paste keys into code/logs or Git. Training loader uses `B2_APPLICATION_KEY_ID` and `B2_APPLICATION_KEY` environment vars or input/getpass. Some legacy RocketBC viewers read `B2_KEY_ID`/`B2_APP_KEY` instead; Colab notebooks use Secrets/getpass (inspect names in notebook).

## Raw v2-15hz state layout (code-verified)
Zstd decompresses concatenated little-endian FP16 values, `[N,70]` (140 bytes per row). Use JSON shape and replay ranges; state loader `StateBatch` exposes float32 arrays or tensors and named properties, e.g. `batch.player.velocity`.

| Indices (Python slices) | Variables |
|---|---|
| 0:10 | Ball pos 0:3, vel 3:6, angular 6:9, last hit team 9 |
| 10:36 | Player car physics and metadata, below |
| 36:62 | Opponent same layout |
| 62:70 | seconds_remaining, is_overtime, ball_has_been_hit, blue_score, orange_score, score_diff, kickoff, dt |

Each car's 26 entries: pos 0:3, linear velocity 3:6, angular velocity 6:9, fwd 9:12, right 12:15, up 15:18, boost 18, jump_active 19, dodge_active 20, double_jump_active 21, boost_active 22, ball_cam 23, demolished 24, respawn_timer 25. Names in metadata are authoritative. Raw jump/dodge/double-jump fields are event counters; do NOT treat them as raw booleans. Scale raw vel /10, ang /1000, boost /255 to physical quantities/normalised boost. Orientation is stored with pitch and roll negated; `bc_loader.fix_orientation` corrects it on load (see ARCHITECTURE). dt is recorded rather than blindly assumed exact 1/15; async updates can repeat or arrive late even if time grid is nominally 15Hz. No true full 8-axis player controller stream in this export. Raw physics data, pad events, optional input-like flags do not identify every action uniquely. Ballchasing supplies replays not a separate complete human-controller dataset.

Metadata: `feature_names`, `shape`, `dtype`, `replays` (`start`, `length`, event ranges `ev_start`, `ev_length`, possibly car bodies). Ensure each game boundaries/rows are respected, reject invalid metadata. `bc_loader.iter_batches(path,batch_size,replay_index,device)` is sequential raw access. `read_meta`/prepare expects exact production order and FP16. Don't guess manifest formats from historical old 92/94-dim examples.

## IDM label file exact exporter contract (user-supplied writer + loader checks)
Each .idm.npz.zst is zstd-compressed np.savez payload. No pickle. N=source raw shard rows, 2 perspectives, K=16. IDs refer to the 279 CSV row order (not Nexto index order).

```
top1       uint16 [N,2]         # col 0 player, col 1 opponent
conf       float16[N,2]         # full-softmax top1 prob
valid      bool   [N]           # row t usable transition t -> t+1
topk_ids   uint16 [N,2,16]      # descending probability IDs
topk_probs float16[N,2,16]      # probabilities from full 279 logits
```

Invalid action sentinel=65535; invalid probs 0. Top-k mass <=1 (+rounding tolerance in loader), NOT normalised in file. Only retained rows are used. `conf == topk_probs[...,0]`, `top1==topk_ids[...,0]` before repair. Soft CE renormalises retained probabilities per sample. Verify sidecar `rows,top_k,invalid_action_sentinel,perspectives,source_shard,replays,checkpoint.table_sha256,valid_rows`. V4 requires exact V2 valid mask and source hashes. Original writer uses ZstdCompressor(level=3, threads=4). Example decode:

```python
with open("shard_00000.idm.npz.zst", "rb") as f:
    buf = zstd.ZstdDecompressor().stream_reader(f).read()
    with np.load(io.BytesIO(buf), allow_pickle=False) as y:
        ids = y["topk_ids"]
```

Action table `actions_279.csv`, controls columns 2:10 after id + regime, checksum SHA256 of little-endian float32 matrix:
`e3cd0f5c5045201232a3625f394508540ee53800ec2c1acf271e86eea2bfd495`.
Order throttle, steer, pitch, yaw, roll, jump, boost, handbrake. Repo's IDM table retains 198 old supplied bins and adds 81 missing Nexto controls, with 9 already present, so all 90 Nexto controls are intended to be included. Must verify using actual saved native table + exact vector equality; not a mapping by index. Ground equivalence groups can share physics effect (inert aerial controls). 27/279 no exact left/right mirror partner in earlier audit.

## Causal reconstruction & label correction
`bc_loader.Reconstructor` reads each replay, derives cumulative dt and detects goal/kickoff discontinuities. RocketSim ContactProbe sets isolated car/ball to each relevant recorded pose and probes one physics tick; approximates wheel contact. Body templates map known car body IDs (23/4284 Octane, 403 Dominus; unknown falls back Octane). Causal jump/dodge event counters, contact, timers, velocity/direction evidence. Aux cache FP16 [N,60]: 13 features per car (wheel_contact, has_flip, flip_window_remaining, untimed_flip, jump_active, jump_elapsed, dodge_active, dodge_elapsed, dodge_forward, dodge_right, double_jump_active, boost_active, powerslide_active), then 34 pad fractions. Exact names in `FIELDS`. Some fields unused by model; powerslide unknown=-1 by default. `pad_features` optionally accepts verified pickups, otherwise backward search over recent motion and observed boost gain to infer pickup, estimate 4s/10s recharge; current prepare uses fallback (does not pass pickup_times from sidecar), so don't claim exact pad event reconstruction. Handbrake event alignment available but default disabled for training. Never use future state to build causal obs. Verify replay-derived mechanics against simulator truth; contact, timers, flip resets, bump, pickup ambiguity remain.

`valid_rows` rejects last row, nonpositive/excessive dt (>0.25s), boundaries/post-goal stopped rows. `countdown_mask` retains last stationary row before first motion. Combine with label valid and self physical validity/undemoed filtering. Mirror (actually team-invert) creates two perspectives, source row/perspective retained.

Offline jump repair: `plan_corrections` narrows to observed consecutive qualifying jump and dodge counter rises with impulse support and continuous valid rows. Adjacent presses are impossible without sampled release. Moves first jump one action row earlier, forces release on original first jump row, leaves dodge action untouched. Future evidence only for target correction. `jump_mapping` maps bins via weighted nearest controls with forced jump bit (boost/handbrake heavily weighted), merges duplicate top-k probability mass, zero-weight pads valid IDs. This is heuristic, may affect other controls; do not treat as ground truth or automatically shift every label. V4 overlay reapplies same forced bits from V2 cached corrected label, ensuring same training row set.

## Local preparation and training
`BackblazeLoader("data")` downloads raw+V2 five files per shard concurrently (download threads default 3), with bounded process pool for mechanic reconstruction/obs conversion, overlaps next download and prep. Cached files reused. Writes temporary then rename; no background downloads during epochs. File existence checks alone don't imply bytes verified; inspect manifests and hashes. Folder layout:
```
data/gc/states/shard_00000.{zst,json,events.bin}
data/gc/labels/shard_00000.idm.{npz.zst,json}
data/gc/cache/...
data/gc/labels_v4/...
data/processed/<signature>/gc/shard_00000/
    manifest.json
    00000.obs.npy              # [n,234], float16
    00000.targets.npy          # structured NumPy dtype
    ...
data/processed/<signature>/gc/shard_00000.idm-v4/
    manifest.json
    00000.targets.npy          # same row ordering, new labels only
```
Target fields top1 u2, topk_ids u2[16], topk_probs f4[16], confidence f4, original_top1 u2, label_corrected bool, row i8, perspective u1. `loader._signature` hashes bc_loader.py, observation.py, actions CSV, schema/dtypes/dims. Blocks 65,536 rows default. A raw row becomes up to two train rows. `build_obs_loader(shards,batch_size=2048,epoch=e,shuffle=True,device="cuda")` shuffles blocks and indices, mmap; yields batch.objects (5 tensors), batch.top1, .topk_ids, .soft_target_probs, .confidence, .row, .perspective. Raw reconstruction not repeated. All base V2 obs must exist before V4 overlay; V4 is not a fresh full prep entry. V4 verifies completion marker, checkpoint and source/target hashes and base identity. Do not overwrite V2 blocks to change labels.

39M perspective rows at 468 bytes/row FP16 obs alone ~18.2 GB (decimal), plus targets ~4.4 GB, plus compressed raw/labels, mechanics cache and V4 overlay. Estimate full dataset from actual manifest sizes and measured throughput; do not assume all 1.5M games fit disk. Avoid redundant downloads/conversions. Large caches intentionally gitignored.

## Rows of the best plays, with labels on time (25 Dec 2026)
`remote/prepare_shards.py` turns raw states and V2 labels into `data/processed/best-quarter-v2-smooth/gc/shard_XXXXX/`, without the big observation cache. About 0.27 GB and 1.05 million rows a shard. `remote/every_play.py` `Plays` reads them.

| File | Rows of |
|---|---|
| `inputs.npy` | FP16 [98]: the 234 inputs without what can be worked out again. 0:64 as they are, then for each pad how long until it is back. `every_play.unfold` makes the 234 of them |
| `moves.npy`, `odds.npy` | int16 and FP16 [12]: the label's 12 likeliest moves of the 279, and their odds |
| `plans.npy` | int8 [2]: the pad of the full tank that the player picks up within 3 seconds, and in which of five spans within 2 seconds they touch the ball next. Both from later rows, -1 for none. Job 020 uses only the first |
| `how_good.npy` | FP16: rank of the play's gain among plays from as good a position, above .5 for the best quarter |
| `row.npy`, `perspective.npy` | the row in the shard and whose play it is |
| `manifest.json` | loader signature, number of rows, which labels, the games |

How they differ from the older caches:
- **Labels on time** (`remote/on_time.py`): a jump or flip is pressed in the row before the car's body shows it, and its counters follow. Replays store counters up to four rows before the body moves. The older folder `best-quarter-v2-lead1` has them where the counters are.
- **Smooth places** (`remote/smooth_rows.py`): a replay holds cars and ball as they were a few ticks before the row's time, another number in every row, so next to a car that dribbles the ball jumps by 30 units. The places of the five rows on either side, carried along by the stored speeds, take that out, and the ball goes back by the 2.5 ticks that it is newer than the cars. The five later rows only help to find where a body was at that moment. Checked for a leak of the future in RocketSim, 71,520 rows with true places aged like a replay's: what stays of the error tells at most 0.04% of the next change in speed, and next to nothing of a new jump (0.54, chance 0.5) or boost press (0.51). The error against the truth falls from 30 to 12 units along the car, and would be 17 with the ten rows before only. The folder `best-quarter-v2-on-time` of job 020 has the places as stored.
- **Exact flips** (`remote/flips.py`): each flip near the ball is played again in the simulator with other waits and directions. Where one follows the next three rows closely, up to six extra rows show the moments around the press. They have the number of the row that they come from, so row numbers repeat.
- **Kick-offs**: the rows before the first touch are in the files, but `all_improvements.Lessons` puts rows of `remote/learned_kick_offs.csv` in their place: 200 run-ups of people from public top-rank games, driven again in the simulator with presses that work.

The test holds the preparation against the old, slower way (`remote/test_prepare_shards.py`). On the PC a shard took 160 s, with three processes in 7 GB of free memory. Since then helpers on all cores search the flips, expected: about 20 s a shard.

## Exact Nexto data
No B2 needed. `data/nexto_exact_v3/manifest.json` schema 2, dims, tick_skip, teacher source and model sha256, collector/obs/bc_loader source hashes, beta, dataset seed, counts. `action_table.npy` floats [90,8]. `train/part_0000/{obs.npy,actions.npy,complete.json}` and analogous validation. FP16 x [N,234], uint8 y [N], completed parts reuse only same signature. 5.25M rows total ~2.46GB obs+IDs; no compressed raw states, native mechanics trajectory, previous controls, game ID per sample, or IDM future context saved. Therefore this existing dataset supports exact 90->279 remap but **cannot** directly relabel synthetic states with IDM or audit raw replay conversion: need a new instrumented collection retaining underlying chronological GameState/raw state and actual controls. Do not fake reconstructed states from these flattened vectors. Teacher hashes and original table pinned. Read `nexto_bc.py` for exact manifest and collector semantics.
