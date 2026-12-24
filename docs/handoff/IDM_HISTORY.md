# Inverse dynamics model history

The IDM predicts a discrete control action using prior/current/future physics; the BC policy only sees causal current obs. IDM is not the gameplay policy. Original purpose: Video PreTraining-style pseudo-label millions of real 1v1 state sequences without recorded human controller inputs. Use Nexto's known actions in simulator as teacher, diversified into larger 279-bin set using vetted substitutions. Nexto itself uses 90 actions. Prior model trained on Nexto trajectory distribution, not human speedflip expertise; don't infer real human performance from simulator labels alone.

## Source and version map
- [RocketIDM](https://github.com/CharlieK123/RocketIDM) includes actions.py, simulation.py, idm.py, production_b2/ and diagnostics/; technical audit by previous Gemini agent at `0c3db0a860960f9d13db11818081e87cfce86adc`. The repo's AGENTS.md and BC_READINESS_AUDIT.md are valuable historical context, but check source and distinguish prior results.
- V1/V2 trained synthetic Nexto 8-tick controls and allowed 279 substitutions, async B2 representation. Original `models/rocketidm_b2_seq_ep20.pt` is V2. User reported V1/V2 entire dataset relabel ~6h L4/~3.5h A100; not remeasured here.
- V3 = combined_v3 checkpoint from canonical conditional loss / synthetic domain improvements, ~22MB SeqIDM. V4 = V3 plus human partial-label mixed fine-tune (pilot); same basic output architecture. V4.1 expanded capacity ~27,779,051 params with larger human replay extraction; V4.2 continued V4.1-style capacity training. Neither assumed better or used for final V4 relabel.
- Older audit found ground equivalence loss collapses 279 bins into ~60 physical ground classes (up to ~90–100 aliases/class), spreading probability among inert pitch/yaw/roll choices, mean conf ~0.50. Live mass outside top16 ~11.5%, frozen ~26.4%. 27/279 bins no exact L/R partner. Nexto kickoff-only training (no custom mechanic setters), no true human continuous analog aerial labels, genuine distribution mismatch. Sim/real jump_active lag +1 observed ~23–33% real vs nearly 0% synthetic; angular-velocity ratio |ang_vel|/|w_rec|≈0.764; dt_car arrival MAE 2.60 ticks p90 6. These are previous audit claims, not independently remeasured in this handover.
- Ground equivalence is accepting multiple control bins that physically match under conditions; canonicalising sets/distribution aliases makes more coherent BC targets, but might remove semantics during ground->air transition. Always distinguish exact classification from physically compatible actions; preserve jump/boost/handbrake effects and edge timing. A factored 8-axis head was considered, not deployed; correlations between axes matter.

## V3 synthetic experiments (user-supplied report)
Exact/compatible metrics, top-1 and top-5; different validation definitions between fresh generated data and historical legacy equivalence set.

| Test | Exact top1 V2 → V3 | Compatible top1 V2 → V3 | Compatible top5 V2 → V3 |
|---|---|---|---|
| clean | 38.65 → 45.41% | 47.14 → 54.44% | 71.31 → 78.36% |
| v2ish | 34.80 → 43.06% | 42.93 → 51.96% | 66.95 → 76.48% |
| v3 | 33.31 → 42.95% | 41.20 → 51.76% | 64.39 → 76.11% |
| original_v2_validation | 38.79 → 36.52% | 80.57 → 80.57% | 92.51 → 93.11% |

Physics replay after filtering oracle errors: 415 accepted, 125 oracle-rejected. V2/V3 step match respectively 82.17/87.47% (1 step), 42.41/66.02% (5 steps), 14.7/36.63% (10 steps); median position error 0/0, 0.69/0, 5.36/1.2 uu. Original report `benchmark.json` under `/content/v3_experiment/combined_v3/`; B2 see DATASET. These test simulator physics not end policy gameplay. Original V2 real async B2 81.98% legacy metric was evaluated on unpatched actors per Gemini audit; not a clean phase-aligned benchmark.

## Real replay timing / V2 audit
GC shard00000 500 games (seed67): 2,612,037 valid source rows, mean top1 confidence 0.4983, retained mass 0.8839. No direct controller recording; proxies measured via event counter and impulses. See EVIDENCE.md for the original report filenames. Boost raw agreement near 87.8% at lag0 and 92.6% at +1; fuel-conditioned agreement ~93.5% and ~99.3%, not literal true boost button accuracy when empty. Jump/dodge timing varied by actor replication. Ground-jump fresh press exact 88.1%/72.5% in earlier/later groups; dodge fresh press ~88.4%/89.4%, directional ~88.3%/83.9%. Many mechanically impossible adjacent jump+dodge inputs: 6,658 gap-1 pairs of 50,989. Original simulator subset 1,027 gap-1 cases almost never flipped (0 exact, 0.097% +/-1); narrow retiming test improved to 86.56% exact and 86.76% +/-1, no flip 12.27% (wider simulation window). Intervention offline only, constrained, does not prove direction or overall controller accuracy.

## Human replay adaptation pilot (V4)
[chrisrca/rocket-league-replays](https://huggingface.co/datasets/chrisrca/rocket-league-replays) richer replay source can offer replicated throttle/steer/handbrake and component events/impulses. Not all historical 1.5M games available one-to-one. Pilot 100 games, 1,060,092 native frames, 540,641 preview 15Hz rows, 98.98% both-car physics mean coverage; original bytes 72.1MB, uploaded 293.5MB. Part1 B2 prefix in DATASET. Raw event field coverage: boost_byte 97.16%, boost_counter 87.91, dodge_counter 85.94, dodge_torque x/y/z ~85.92, double_jump_counter 27.99, double_jump_impulse ~21.51, flip_car_counter .34, handbrake 65.10, jump_counter 86.46, secondary_camera 94.33, steer_byte 91.67, throttle_byte 95%. These are observed field coverage not supervision quality.

Part2 alignment: 97 native headers 30Hz, 2 at 120Hz, 1 at 60Hz; 0 undersampled games after handling header variants. Verified anchors 318 rows, median/p90/p99 positions errors 0/0/0 uu, angular raw 0/0/1, orientation 0/0/0, boost-byte 0/3.578/6.739. Throttle and steer lag -33.3ms with 50ms guard (r=.667 n43,971 throttle, r=.883 n88,841 steer). Do not use raw byte values blindly as exact current per-tick input. Partial candidates only where stable/aligned/compatible.
- Split whole games train80/val10/test10; valid intervals train281,408/412,123, val32,862/51,555, test30,342/42,567. Two perspectives. Supervised rows 398,261/46,084/43,559, about 70.8/70.1/71.8% of valid player intervals.
- Average compatible actions train111.98, val115.36, test113.77 (large sets). Incompatible rows excluded 1843/170/199. Dodge directions usable 2211/282/222. Train control counts boost313,114; handbrake113,226; jump136,699; steer88,827; throttle125,354; pitch/roll/yaw=0 independent controls. Partial supervision, not full controller truth.
- Part3 train 6725 tiles, val 849, test 660. Teacher V3 pretrained; control synthetic-only fine-tune vs mixed partial physical candidate loss + synthetic, same updates 3 epochs 150 each. Fresh synthetic 450 train/90 val/180 test plus legacy Nexto validation. Selected best control epoch1, mixed epoch3. Chosen by validation human macro and guard synthetic compatibility. Test held out ten games, paired game bootstrap; not independent rows.

| Test metric | V2 | V3 | Control | Mixed V4 |
|---|---:|---:|---:|---:|
| Human macro |92.27|93.97|94.06|96.83|
| all compatible top1, n=43,559 |93.99|95.17|95.10|97.64|
| Candidate mass |93.37|93.87|93.72|95.91|
| Narrow 1–16 candidate compatible, n=9,919 |83.80|86.87|86.60|92.60|
| Multi-axis compatible, n=20,272 |88.20|90.59|90.41|95.48|
| Dodge within 45°, n=222 |53.15|79.28|79.73|87.39|
| Throttle |85.80|89.42|89.12|95.43|
| Steer |95.33|95.36|95.35|96.88|
| Jump |98.51|98.92|98.99|99.48|
| Boost |99.93|99.89|99.89|99.96|
| Handbrake |99.45|99.47|99.45|99.77|
| Fresh synthetic clean exact/compat |37.32/46.61|44.93/54.51|44.84/54.42|45.03/54.43|
| Fresh synthetic v2ish exact/compat |33.87/42.46|42.85/52.15|42.67/52.04|42.77/52.03|
| Fresh synthetic v3 exact/compat |32.13/40.36|42.37/51.68|42.33/51.64|42.41/51.61|
| Historical Nexto validation compatible |80.56|80.57|80.53|80.24|

Numbers are percentages; partial targets often wide. Uniform candidate mass 40.78%, constant-top1 64.63%. Paired mixed vs control (+pp, 95% game-bootstrap CI, 10 games): all compat +2.36 [1.95,2.74]; mass +2.08 [1.85,2.32]; narrow +5.46 [4.55,6.40]; multi-axis +4.72 [3.97,5.40]; dodge +5.84 [0.81,10.57]; throttle +5.77 [4.54,6.87]; steer +1.45 [1.15,1.74]; jump +0.49 [.38,.59]; boost +.09 [.03,.15]; handbrake +.27 [.17,.37]. Strong evidence of gains on these partial labels, not 97.64% true 8-axis controller accuracy. Full human yaw/pitch/roll not independently measured; no speedflip-specific benchmark; no formal ECE/Brier calibration evidence.
V4 pilot mixed/best.pt selected for ten-shard relabel; did not yield convincing gameplay improvement in BC. Do not confuse with V4.1/4.2.

## V4.1 / V4.2 scaling
User wanted final best IDM, more data/capacity, one run-all notebook excluding actual shard relabel, <=5h on GPU. V4.1 ~27,779,051 parameters. HF 429 unauthenticated queries, then rank 404 and immutable B2 config collisions caused failures. Token authenticated requests, reduced metadata concurrency, filtered valid rank folders (GC1+GC2 300 each); new B2 prefix `v41-5hour-v2`. User log 60 native parts of 10 games, successful extraction reported during run. Larger feature packs later reused V4.2: human train 60 packs 2,479,778 rows; validation41 packs 316,202; test38 packs 327,560; fresh synthetic train_v3 16 packs 204,800 rows, test 23,040 each clean/v2ish/v3, val11,520 each; legacy train8 packs 442,444; val2 packs97,904.
V4.2 continuation L4 30,000 max updates, 5h budget, distillation/KD plus synthetic and scheduled human loss. At block1 step1500 reported exact2.084, KD3.035, human0.000 (warmup); validation ineligible, fresh delta -.09627, legacy -.18621, score .948986; checkpoint 333.51MB. This was a reported early poor result, not final proof. No verified winning V4.1/V4.2 artifact/benchmark available in handover. User questioned many attempts and opted for V4 pilot rather than continuing full-scale IDM experimentation. Inspect B2 manifests for actual completion and checkpoint eligibility. No claims of larger IDM benefit are warranted.

## Relabelling and compute cautions
Production V4 ten-shard notebook `RocketIDM_V4_Relabel_10_Shards_Colab.ipynb` uses exact same table and V2 valid mask, production tiled feature pipeline, 22MB V4 mixed checkpoint, writes verified payload then metadata and completion report under v2-15hz-idm-v4/gc. Actual user reports labels done and BC trained. Older full-dataset runtime estimates only; don't relabel 1.5M corpus blindly. User wanted <=5h when scaling and no auto-shutdown until outputs persisted. Use authenticated HF_TOKEN with bounded retries, real rank discovery, stable configs, resumability, commit only verified objects. Do not mount Drive unless requested; report B2 destination and temporary logs. GPU runtime can disappear after completion so persist immediately. Prefer bounded pilot, realistic budgets, compare actual train update/s and validation metrics not claimed model size.
