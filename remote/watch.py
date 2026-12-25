"""Watch trained bots play in RocketBC's RLViser.

Opens with the best copy of people against the Nexto bot, then offers other matches from a small
menu. Without copies from clean_shards.py and more_shards.py it opens with the new V4 playing itself.

Both bots see the same live observations and choose actions by the same rule. In matches with a copy
of people that is the strongest one: steady, with a person's run-up at kick-offs (clean_shards.picking).
The others are sampled at temperature 1, as RocketBC's play_pretrain.py did by default, or play each
bot's most likely action with "g". Everything runs on the CPU in real time.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path


def find_viewer():
    home = Path.home()
    for folder in (home / "rocket_league_BC/RocketBC", home / "RocketBC", *home.glob("*/RocketBC")):
        if (folder / "rlviser.exe").is_file():
            return folder
    sys.exit("RLViser was not found. Looked for rlviser.exe in rocket_league_BC/RocketBC in your home folder.")


@contextmanager
def output_to(file):
    """Send this process's output, and that of programs it starts, to a file.

    RLViser would otherwise fill the window with its log and keep the launcher
    waiting for as long as it stays open.
    """
    sys.stdout.flush()
    saved = [os.dup(fd) for fd in (1, 2)]
    try:
        for fd in (1, 2):
            os.dup2(file.fileno(), fd)
        yield
    finally:
        for fd, old in zip((1, 2), saved):
            os.dup2(old, fd)
            os.close(old)


def key_pressed():
    if os.name != "nt":
        return False
    import msvcrt
    pressed = False
    while msvcrt.kbhit():
        msvcrt.getwch()
        pressed = True
    return pressed


def find_copies(folder):
    """Copies of people from clean_shards.py and more_shards.py, the best kind first."""
    copies = {}
    kinds = [kind + size for size in (" usual network more games", " more games wide", " more games", " usual network", "")
             for kind in ("both plans all plays", "both plans")]
    for name in (*kinds, "no spin longer", "no spin on time"):
        passes = {int(p.stem.rsplit("_", 1)[1]): p for p in folder.glob(f"checkpoint_v4_{name.replace(' ', '-')}_*-mean_*.pt")}
        if passes:
            copies[name] = passes[max(passes)]
    return copies


def open_bots(names, paths, greedy):
    from clean_shards import KICKS, open_bot, picking
    from compare_bots import Bot

    if not any(name in find_copies(Path(path).parent) for name, path in zip(names, paths)):
        return [Bot(path, "cpu", greedy) for path in paths]
    return [picking(open_bot(name, path, "cpu"), KICKS, int(time.time()) + k, wait=name != "Nexto BC")
            for k, (name, path) in enumerate(zip(names, paths))]


def play(names, paths, greedy, steps):
    import numpy as np
    import torch
    from nexto_bc import FPS, Match
    from rlgym.rocket_league.rlviser import RLViserRenderer

    torch.set_num_threads(1)
    torch.seed()  # PyTorch starts from the same seed every time otherwise
    bots = open_bots(names, paths, greedy)
    match = Match()
    match.new_game()
    os.chdir(find_viewer())  # rlviser-py starts ./rlviser.exe
    renderer = RLViserRenderer(tick_rate=FPS)

    def score(label):
        left = "overtime" if match.overtime else f"{int(match.remaining) // 60}:{int(match.remaining) % 60:02d} left"
        print(f"{label}  Blue {match.scores[0]} - {match.scores[1]} Orange  ({left})", flush=True)

    with tempfile.TemporaryFile() as log:
        with output_to(log):
            renderer.render(match.state, {})
        log.seek(0)
        started = log.read().decode("utf-8", "replace")
    if "Failed to launch" in started:
        sys.exit(started)
    print(f"\nBLUE = {names[0]}    ORANGE = {names[1]}\n"
          "Press any key in THIS window to stop the match.", flush=True)
    key_pressed()  # forget keys typed while loading
    try:
        due, step = time.perf_counter(), 0
        while not match.done and (not steps or step < steps):
            obs = match.observation()
            controls = [bot.act(obs[k:k + 1])[0] for k, bot in enumerate(bots)]
            before = sum(match.scores)
            match.step(np.stack(controls))
            step += 1
            if sum(match.scores) > before:
                score("GOAL ")
            if key_pressed():
                break
            due = max(due + 1 / FPS, time.perf_counter() - 1 / FPS)
            time.sleep(max(0., due - time.perf_counter()))
            renderer.render(match.state, {})
        score("FINAL" if match.done else "STOPPED")
    finally:
        renderer.close()
        match.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--play", nargs=4, metavar=("BLUE", "BLUE_PATH", "ORANGE", "ORANGE_PATH"))
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--steps", type=int, default=0, help="Stop early, for testing only")
    args = p.parse_args()
    if args.play:
        blue, blue_path, orange, orange_path = args.play
        play((blue, orange), (blue_path, orange_path), args.greedy, args.steps)
        return

    from retrain_v4 import find_bots, find_data
    find_viewer()
    home = find_data().parent
    copies = find_copies(home)
    best, bots = next(iter(copies), None), {**copies, **find_bots(home)}
    for name, path in bots.items():
        if not path.is_file():
            print(f"{name}: {path.name} not found, so its matches are left out.")
    pairs = [(a, b) for a, b in (*((name, "Nexto BC") for name in copies), (best, best), (best, "new V4"),
                                  ("new V4", "new V4"), ("new V4", "old V4"), ("new V4", "Nexto BC"), ("old V4", "Nexto BC"))
             if all(n in bots and bots[n].is_file() for n in (a, b))]
    if not pairs:
        sys.exit("No two bots to play against each other.")
    if copies:
        print("In matches with a copy of people both bots play their steadiest and drive a person's run-up at kick-offs.")
    print("In the others both bots sample their moves, as in RocketBC.")
    choice = "1"
    while choice != "q":
        number = choice.removesuffix("g").strip()
        if number not in [str(i + 1) for i in range(len(pairs))]:
            print(f"Please type a number from 1 to {len(pairs)}, or q.")
        else:
            a, b = pairs[int(number) - 1]
            print("Loading...", flush=True)
            # A fresh process per match, because rlviser-py can open its window only once.
            r = subprocess.run([sys.executable, __file__, "--play", a, str(bots[a]), b, str(bots[b]),
                                "--steps", str(args.steps), *(["--greedy"] if choice.endswith("g") else [])])
            if r.returncode:
                sys.exit(r.returncode)
        print("\n=== Watch another match")
        for i, (a, b) in enumerate(pairs, 1):
            print(f"  {i}  {a} (blue) vs {b} (orange)")
        print(f"Add g, such as {len(pairs)}g, to make bots that sample always play their most likely move instead.")
        try:
            choice = input("Type a number and press Enter, or q to finish: ").strip().lower()
        except EOFError:
            choice = "q"
        print()


if __name__ == "__main__":
    main()
