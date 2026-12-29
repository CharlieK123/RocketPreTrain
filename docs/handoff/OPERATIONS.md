# Operations and reproduction

## Local environment (user reported)
Windows, PowerShell/PyCharm, Ryzen 5 5600X, RTX 3060 12GB, Python3.12 venv. User's latest prompt showed `C:\Users\charl\RocketPreTrain>` with main.py and nexto_bc.py directly there; some earlier layouts nested `RocketPreTrain\RocketPreTrain`. RocketBC typically `C:\Users\charl\rocket_league_BC\RocketBC`, its venv at parent. Use actual current paths rather than assuming nested layout. Third repo RocketIDM + working Nexto adapter directory may be elsewhere; find actual local copy (not available in Git).
- Python torch GPU wheel matching installed CUDA/driver, NumPy, zstandard, b2sdk, rocketsim==2.2.1, rlgym-api==2.0.0, rlgym-rocket-league==2.0.1, scipy if required by IDM/Nexto. `rlviser-py` for renderer. Existing environments worked; do NOT uninstall working GPU Torch or upgrade packages unnecessarily. CPU simulation/Nexto teacher for collection. CUDA student train.
- User used Colab L4/A100. Five-hour cap for larger IDM experiments; no Drive mounting unless explicitly requested. GPU release only after B2 verification/report upload, print log + destination, save checkpoint during training. Previous runtime reset destroyed local results. Do not pretend a single update schedule guarantees same duration on L4 and A100; measure actual throughput and bound by wall clock.
- Working Nexto package must be named nexto and include agent.py, encoder.py with encode_state_v2, nexto_obs.py and nexto-model.pt. `nexto_bc.find_nexto` searches local paths incl .local/nexto and original RocketIDM locations. `--nexto-dir "C:/actual/path/to/nexto"` if not found. Teacher actor is the user's existing adapter (see RocketIDM/simulation.py), not reconstructed bot logic or any IDM. Keep weights out of Git; hash recorded in manifest.

## Commands
Start in repo directory containing main.py and .venv. Use correct interpreter. Windows:
```powershell
cd C:\Users\charl\RocketPreTrain
git pull origin main
.\.venv\Scripts\Activate.ps1
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```
If activation fails, invoke `.\.venv\Scripts\python.exe` explicitly. If PyCharm complains working dir not found, select main.py absolute script and parent folder as working dir. Do not use outer empty repository when actual files nested. Import model components from repo root; module `model` exists in both repos, use correct path. No sys.path hacks in training code except explicit external integration. On Windows use `if __name__=="__main__"` for spawned processes. Never git add parent nested repo/venv.

### Exact Nexto: current data already exists; do not recollect unnecessarily
```powershell
python nexto_bc.py train --data data/nexto_exact_v3 --epochs 7
python nexto_bc.py play --checkpoint checkpoints/nexto_exact/epoch_003.pt
python nexto_bc.py play --checkpoint checkpoints/nexto_exact/epoch_003.pt --self-play
python nexto_bc.py play --checkpoint checkpoints/nexto_exact/best.pt --headless --steps 900
```
Train creates new `checkpoints/nexto_exact` by default, refuses existing output. If user already trained there, don't run command again without choosing a new --output or implementing verified resume. Viewer default teacher opponent greedy, model greedy unless --sample, default CPU, --student-team orange supported. Use --rlviser-dir if existing path differs. `python -m pip install rlviser-py` if dependency missing in correct venv. Checkpoint paths resolved before changing cwd to renderer dir. Existing runtime may load checkpoint from CPU while GPU training.
For NEW collection or debug:
```powershell
python -m unittest -v test_nexto_bc
python nexto_bc.py collect --data data/nexto_smoke_new --samples 2000 --val-samples 200 --part-rows 2000 --workers 1
python nexto_bc.py train --data data/nexto_smoke_new --output checkpoints/nexto_smoke_new --epochs 1 --batch-size 256
python nexto_bc.py play --checkpoint checkpoints/nexto_smoke_new/best.pt --headless --self-play --steps 100
```
Full historical command `python nexto_bc.py collect --workers 4 --data data/nexto_exact_v3`. File contents hashed; changes to nexto_bc.py, obs or teacher cause manifest mismatch for recollection, intentionally. Train only checks stored obs source hash. New collection should use separate directory. Failed old folders can be removed after user confirms not needed; no automatic deletion. `Get-ChildItem data/nexto_exact_v3 -Recurse -Filter complete.json` expected 21. Small smoke validates runtime, not gameplay. 
### Human replay BC
```powershell
python loader.py --idm v2 --rank gc --start 0 --count 10 --workers 4
python loader.py --idm v4 --rank gc --start 0 --count 10
python main.py --idm v4 --epochs 7
```
These are reproducibility commands, don't run if already trained/cached. `main.py --prepare-only` skips training; V4 needs ready V2 obs. Current main refuses overwrite existing checkpoint prefix; original V2 filenames `checkpoint_*.pt`, new V2 prefix `checkpoint_v2_new_*.pt`, V4 `checkpoint_v4_*.pt`. For visualisation from RocketBC (not PreTrain):
```powershell
cd C:\Users\charl\rocket_league_BC\RocketBC
..\.venv\Scripts\python.exe play_pretrain.py --project C:/Users/charl/RocketPreTrain --checkpoint checkpoint_v4_7.pt
..\.venv\Scripts\python.exe play_pretrain.py --project C:/Users/charl/RocketPreTrain --checkpoint checkpoint_v4_7.pt --orange-epoch 7 --greedy
```
Existing `play_pretrain.py` loads old 279 checkpoints strictly, defaults CPU and sampling, --temperature, --greedy and --headless/--steps. --orange-epoch 7 selects V2 checkpoint_7.pt; --orange-checkpoint for arbitrary checkpoint. Exact 90 viewer lives in Nexto script and should not use this old parser.
Legacy `view_expert_rollout.py` plays IDM labels in RocketSim and RLViser; inspect flags and paths, `idm_io.py` for source state mapping, verify V4 prefix and table if using. Do not assume legacy open-loop is a perfect trajectory reproduction.

### Jobs on the PC by double-click
Charlie double-clicks `run_claude.bat`. It fetches the newest `remote/runner.py` and `remote/job.json` from the queue branch, runs the job and pushes its output to `results/` on the branch `claude/pc-results`, at the latest every 10 minutes. `"beside"` in the job file opens a second window with a job of its own, for example matches while the viewer is open. A job must be able to go on after a stop, because the next double-click starts it again. Queue only what Charlie has said yes to.

- `remote/all_improvements.py`: prepares the ten shards, trains the bot with all improvements on 39M rows, opens the viewer. Beside it `--scores --workers 6` waits for the training and plays the matches.
- `remote/all_improvements.py --all`: the same recipe on every shard that is there but number 10, five passes, about 8 hours and 31 GB, with `--nexto --plain` as the big run. Beside it the same with `--scores --workers 4` plays each pass's bot against the bot of `--before`, which halves the training's speed for about 20 minutes a match. A finished run goes on for more passes with `--passes 10` alone: same shards, weights and optimiser, the rate starts again at half of its first peak and falls to nothing. Each further pass plays the bot after five passes. Tried on a small folder only. In the lab ten passes beat five by 0.6 goals a game (EXPERIMENTS).
- `remote/count_games.py`: how many games Backblaze holds, by folder, rank and year, how many have labels, and how many are there twice. Reads the small JSON file of every shard, a few minutes, writes nothing. The two keys are pasted into the window as for `get_shards.py`. Its log is public, so it prints sums only. It can run beside a training. Not run yet.
- `remote/ffn_test.py`: does each entity need a feed-forward network of its own (ARCHITECTURE)? Up to five networks learn the same 39M rows, as many as the ten-shard bot had, but spread over the 109 shards of the big run, with its recipe. Then they foresee the same unseen games and play each other by the network alone, 256 games a match. First the shared and the own, then the own with a common part for cars and ball, each against the shared one, then it ends, after about two hours (Charlie, 27 Dec: nine are too many). `--more` goes on with the low-rank and the 448 wide one, `--rounds 2` does all again from other weights. Both only if the first part is worth it and Charlie says yes. It prints the hours it expects after a short training test, can be closed at any time (a checkpoint every eighth of a training) and writes only `checkpoint_ffn-test_*`, `ffn_test-notes.json` and `ffn_test-matches.json`, about 2.5 GB. No download. Has run as job 033, with `--trial first3 split` as job 035 (EXPERIMENTS). `--trial bodies_first` trains one more kind on the same rows and lets it play the one with own networks, about 50 minutes. With two kinds they play each other too, 1 h 42 min.
- `remote/top_moves.py`: how often the played move is among a bot's 1, 3, 5 and 16 likeliest, the odds that the bot gives those (as learned, and at temperature 0.5 as in matches), and the entropy of the labels, below which no loss gets. For the best ten-shard bot and every bot of `--all`, each as far as it is trained, on the unseen rows of the training's own loss lines. About a minute on the graphics card (estimate), writes nothing. Not beside a training.
- `remote/speed.py`: how many rows a second the PC plays and learns with `main.Model`, with one that has a feed-forward network for each entity, with wider ones up to 1,024, with a small version of it and with the plain small networks, and how much of the graphics card's memory the learning takes. About four minutes, keeps nothing. The small `main.Model` learns more per step than a plain network with as many weights (EXPERIMENTS), so the choice for PPO depends on these numbers. Then `remote/all_improvements.py --all --nexto --plain --before with-Nexto --quick` trains the small network for PPO on the rows of the big run (`--quick 1024` a wider one), and with `--scores` it plays the big run bot too. Neither has run on the PC, both wait for Charlie's yes.
- `remote/all_improvements.py --all --nexto --plain --before with-Nexto --width 512`: the big run once more with a network of 27.9M weights instead of 7.1M (ARCHITECTURE), in files of its own (`...plain-512-wide_all-mean_N.pt`), called "big run bot 512 wide", 0.34 GB each instead of 0.09. With `--scores` it plays the big run bot after the same pass, after each pass, so it can be stopped if it isn't ahead after the second. `--ffn own` gives each entity feed-forward networks of its own, with or without `--width` (`...plain-own-FFNs_all-mean_N.pt`, `...plain-512-wide-own-FFNs...`), `bodies_first` (`...plain-shared-MLP-then-own-FFNs...`), `split` (`...plain-shared-plus-own-FFNs...`), `first3` (`...plain-3-shared-blocks-then-own-FFNs...`), `bodies` and `corrected` are the other kinds of ARCHITECTURE. Look at `remote/speed.py` first: on the RTX 3060 five passes take about 19 hours instead of 8. In the lab a plain network with three times the weights won 0.9 goals a game after five passes (EXPERIMENTS); whether the transformer gains as much isn't known. Only 64 numbers per token have been tried, on a small folder.
- `remote/rocket_league.py`: Charlie plays the big run bot 1v1 in the real Rocket League over RLBot v5. RLBot has to be installed from https://rlbot.org and opened once. RLBot starts the game without Easy Anti-Cheat, so this is offline only, and the game has to be started as usual before playing online. From Epic, RLBot 5.0.1 first opens the game the usual way, with Easy Anti-Cheat, to read the login from its log. On Charlie's PC Easy Anti-Cheat refuses that because of the driver `otipcibus64.sys` (27 Dec 2026), and RLBot then waits forever. So the job asks for Epic's "Launch without EAC" first, and RLBot restarts that game. The network alone at temperature 0.5 on the processor, a move every 8 ticks, RLBot's packets through the shared `ObservationBuilder`. After each match it drives the car's own moves again in RocketSim and prints how far apart they are and how many ticks late the moves arrive. `remote/test_rocket_league.py` tells RocketSim matches as RLBot packets: over 30,000 ticks the inputs were the same as in `nexto_bc.Match` to 2e-5, apart from flags in 0.05% of the rows. NOT yet tried with the real RLBotServer, the real game or the real checkpoint.

### A rented machine
Nothing has been rented, and nothing has been written to Backblaze by this yet (29 Dec 2026). Each needs Charlie's yes.

`remote/keep.py` keeps prepared rows and checkpoints in Backblaze, so that a machine that is swapped or lost is no loss. Any of its jobs can be stopped at any time and goes on with what is missing, on the same machine or another one. It never changes or deletes what is in Backblaze.
- `make`: fetches every shard of `gc` with V2 labels, prepares it, packs it, sends it, and deletes it from the disk. All cores, no graphics card, 3 GB of memory for each shard that is prepared at the same time, 0.85 GB of disk for each that is on the way, so about 50 GB in all. Shards that a computer has prepared already, as the PC has 110, are only packed and sent, and stay. `make --count 40` shows after a few minutes how long all would take.
- `nexto`: sends the rows of Nexto's own play with their tidied labels. They are on the PC only (about 3.4 GB packed for 15M rows, from 50,000 lab rows).
- `bring`: all of these rows onto a new machine, unpacked as `prepare_shards.py` and `nexto_bc.py` left them. About 290 GB of disk for all of `gc`.
- `train RUN` and the options of `all_improvements.py`: the same, then the training. Every checkpoint goes to `runs/RUN/` as soon as it's written, and the training begins after the last one there. RUN must be a new name for another set of shards or another recipe.
- `look`: what is there, and whether the key may write.

The key needs the access Read and Write for the bucket (`listBuckets, listFiles, readFiles, writeFiles`). `get_shards.py` and `count_games.py` do with one that may only read. Nobody has checked which kind Charlie's is: `keep.py look` and `count_games.py` say it.

On a machine with nothing but Ubuntu 24.04 one line does it all, asks for the keys, and goes on when the connection is lost:
```
bash <(curl -fsSL https://raw.githubusercontent.com/CharlieK123/RocketPreTrain/claude/project-thread-5ftm7g/remote/rented.sh) make
```
Packing (`remote/packed.py`): a shard's rows in the order of play, every column alone, the high bytes of its numbers apart from the low ones, zstd level 6. The real shard 0 goes from 268.5 to 114.7 MB, so 1,083 shards take about 124 GB. It packs in 4 s and unpacks in 2 s on one core, and every array is compared with a checksum. Rows shuffled as they are in training would take 137 to 151 MB, differences between neighbours save only 4 MB more.

Measured on 29 Dec 2026 with eight copies of the real shard 0, sent to and fetched from a stand-in for Backblaze, on 4 threads of a 2.1 GHz Xeon: 64 s a shard with three processes, about 225 core-seconds each. The value network on the processor is a third of it, the search for the flips half. All 1,083 shards are 68 hours of such a thread. On a Ryzen 9 9950X (16 cores, 32 threads) that is about 1.5 to 4 hours, a guess from benchmarks, not measured. `make` prints the hours for all of `gc` after the first shards.

Seven of the eight copies gave the same rows bit for bit. In the last one two flips of 1,060,317 rows came out a little differently (4 rows, both versions are within the limit that `flips.py` sets): the simulator that a helper keeps for all its flips doesn't quite forget the ones before. Checked with the shard's 8,941 flips, searched in three random orders: one of them changed. So rows that are prepared again aren't always the same to the last bit. Packing and unpacking changes nothing.

Before a rented graphics card trains from these rows, two things should come first: the compiled network and the reading ahead of `remote/colab.py` (branch `claude/project-thread-grvtf7`), without which a fast card waits for the processor, and more than four saves a pass, because a pass over all of `gc` takes hours.

### Data/cloud auth and Git
- B2 credentials via env vars or interactive prompts; see DATASET. Never store in repository or print values, no credentials in handover. Use least-privilege key (read-only for training, write-limited prefixes only if exporting). Rotate key if leaked.
- HF authentication for metadata/replays in large collection, authenticated token user supplies via local env or Colab Secrets. Prior unauthenticated 429 from pagination, retries and 404 on nonexistent rank/duels. Probe rank paths at fixed revision; avoid assuming requested ranks available. Respect rate limits, cached verified downloads, bounded retry.
- B2 immutable config/manifests: same run prefix requires exact config. Changed config -> new prefix; no blanket overwrite. Commit payload before completion marker, re-download/verify sha/size. Ensure local .part files never treated as complete. When overriding config use stable seed/revision & unique name. Separate validated final artifacts from diagnostics.
- `.gitignore` excludes data/, shards/, checkpoints/, *.pt, *.pth, *.ckpt, *.zst, *.npy, *.npz, *.bin, .venv/, .idea/, __pycache__, .env, settings.txt. Add external teacher or new caches to ignore if necessary. Review git diff/status before commit; don't add keys, replay samples, giant binaries or model weights. Repositories can stay separate; Claude Code started in this repo needs explicitly granted sibling directories; don't combine history unnecessarily.

## Known dependencies and pitfalls
- RocketSim init only once per process (previous Colab “Already inited”); bc_loader.init_sim tolerates exact duplicate init; RLGym engine initializes meshes via package; use fresh worker process if separate native arena required.
- Python3.13 Colab package pin issues; prior requirements install RLGym RL 2.0.1 --no-deps on 3.13 after required NumPy; use Python3.12 for tested Windows environment. Verbose pip output rather than silent long waits. Don't assume wheels installed. Torch.compile on Windows may require compatible Triton; current compile default false. BF16 true only if GPU supports. Fused AdamW when CUDA. Observed local training ~23.7–30k samples/s (depends on run/load); do not guarantee throughput. 
- User likes compact progress, visible actual output, immediate errors, estimates based on observed timing; no hidden lengthy installs. Avoid changing many files or requiring Google Drive. Cheap smoke and real checks before long training; keep checkpoints and results after every meaningful unit. 
