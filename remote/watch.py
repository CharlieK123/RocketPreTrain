"""Watch trained bots play in RocketBC's RLViser.

Opens with the copy of people that beat the Nexto bot in job 007, then offers other matches from a
small menu. Both bots see the same live observations and pick their moves as in the scored matches
of clean_shards.py and more_shards.py, by the same code. A bot without a word for that after its name
draws each move from its odds, as RocketBC's play_pretrain.py did by default, or plays its most likely
one with "g". Everything runs on the CPU in real time.
"""
import argparse
import os
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

# Matches of job 007 with their results over 256 games of 5 minutes, seen from the first bot.
SCORED = (("no spin calm", "Nexto bot calm", "won 173, drew 36, lost 47"),
          ("best plays calm", "Nexto bot", "won 221, drew 17, lost 18"),
          ("V2 labels calm", "Nexto bot", "won 208, drew 24, lost 24"),
          ("no spin calm", "today's V4 calm", "won 154, drew 40, lost 62"),
          ("today's V4 calm", "today's V4", "won 246, drew 8, lost 2"))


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


def find_files(home):
    """The checkpoints that are there, by the names that the results use, and which of them are from more_shards.py, the best first."""
    from retrain_v4 import find_bots

    kinds = [kind + size for size in (" usual network more games", " more games wide", " more games", " usual network", "")
             for kind in ("both plans in two steps", "both plans all plays", "both plans")]
    files = {}
    for name in ("decision transformer", "decision twin", "all shards both plans", "all shards no plan", *kinds, "no spin longer", "no spin on time", "no spin", "best plays", "V2 labels", "shifted", "cleaned"):
        passes = {int(p.stem.rsplit("_", 1)[1]): p for p in home.glob(f"checkpoint_v4_{name.replace(' ', '-')}_*-mean_*.pt")}
        if passes:
            files[name] = passes[max(passes)]
    new = [name for name in files if name in kinds]
    names = {"new V4": "today's V4", "old V4": "old V4", "Nexto BC": "Nexto bot"}
    return files | {names[name]: path for name, path in find_bots(home).items() if path.is_file()}, new


def fairness(names):
    """In plain words, whether both sides pick their moves by the same rules."""
    from clean_shards import BOTH, COLDER, COOL, FLICKS, KICKS, STEADY, plain
    words = {FLICKS: "our rules (recorded kick-offs and the flick rule)", KICKS: "recorded kick-offs and the steady rule",
             STEADY: "the steady rule only", COOL: "the network alone, no rules of ours", COLDER: "the network alone, no rules of ours, with less luck in its moves",
             BOTH: "the network alone, no rules of ours, asked about the field and its mirror image", "": "the network alone, no rules of ours"}
    blue, orange = (words.get(how, how.strip()) for how in (name.removeprefix(plain(name)) for name in names))
    return f"FAIR MATCH. Both sides: {blue}." if blue == orange else f"NOT A FAIR MATCH. Blue: {blue}. Orange: {orange}."


def play(names, paths, greedy, steps):
    import numpy as np
    import torch
    from calm import BALL, FLICK, carrying
    from clean_shards import plain, player
    from compare_bots import move
    from nexto_bc import FPS, Match
    from rlgym.rocket_league.rlviser import RLViserRenderer

    torch.set_num_threads(1)
    torch.seed()  # PyTorch starts from the same seed every time otherwise
    files, drive = dict(zip(map(plain, names), paths)), names not in [pair for *pair, _ in SCORED]
    bots = [player(name, files, "cpu", int(time.time()) + k, drive) for k, name in enumerate(names)]
    for bot in bots:
        bot.greedy = greedy  # only a bot that draws its moves looks at it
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
    print(f"\nBLUE = {names[0]}    ORANGE = {names[1]}\n{fairness(names)}\n"
          "Press any key in THIS window to stop the match.", flush=True)
    key_pressed()  # forget keys typed while loading
    try:
        due, step, carried, flips = time.perf_counter(), 0, np.full(2, -1000), np.ones(2, bool)
        while not match.done and (not steps or step < steps):
            obs = match.observation()
            controls = [move(bot, obs[k:k + 1], [match], [k])[0] for k, bot in enumerate(bots)]
            before = sum(match.scores)
            match.step(np.stack(controls))
            step += 1
            # A flick: the car starts a flip soon after the ball lay on its roof, and is still under it.
            carried[carrying(obs)] = step
            flipping = np.array([car.is_flipping for car in match.state.cars.values()])
            near = np.linalg.norm(obs[:, BALL][:, :3], axis=1) * 5120 < 300
            for k in np.flatnonzero(flipping & ~flips & near & (step - carried < FLICK)):
                score(f"FLICK by {('blue', 'orange')[k]} ")
            flips = flipping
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
    p.add_argument("--first", nargs=5, action="append", default=[], metavar=("BLUE", "BLUE_PATH", "ORANGE", "ORANGE_PATH", "RESULT"),
                   help="Open with this match. More of them follow it in the menu")
    p.add_argument("--greedy", action="store_true")
    p.add_argument("--steps", type=int, default=0, help="Stop early, for testing only")
    args = p.parse_args()
    if args.play:
        blue, blue_path, orange, orange_path = args.play
        play([blue, orange], (blue_path, orange_path), args.greedy, args.steps)
        return

    from clean_shards import KICKS, STEADY, plain
    from retrain_v4 import find_data
    find_viewer()
    files, new = find_files(find_data().parent)
    pairs = [*(("decision transformer" + STEADY, name + STEADY, "") for name in ("no spin on time", "Nexto bot")),
             *((name + KICKS, "Nexto bot" + KICKS, "") for name in new), *SCORED,
             ("today's V4", "today's V4", ""), ("today's V4", "old V4", ""), ("today's V4", "Nexto bot", ""), ("old V4", "Nexto bot", "")]
    for i, (blue, blue_path, orange, orange_path, result) in enumerate(args.first):
        files |= {plain(blue): blue_path, plain(orange): orange_path}
        pairs.insert(i, (blue, orange, result))
    pairs = [(a, b, result) for a, b, result in pairs if plain(a) in files and plain(b) in files]
    if not pairs:
        sys.exit("No two bots to play against each other.")
    print("The bots pick their moves as in the scored matches. calm: a bot steers by the average of what it would do, and\n"
          "presses a button only once it is sure. No such word: it draws every move by chance.")
    choice, last = "1", 0
    while choice != "q":
        number = choice.removesuffix("g").strip() or str(last % len(pairs) + 1)  # Enter alone: the next one
        if number not in [str(i + 1) for i in range(len(pairs))]:
            print(f"Please type a number from 1 to {len(pairs)}, or q.")
        else:
            last = int(number)
            a, b, _ = pairs[last - 1]
            print("Loading...", flush=True)
            # A fresh process per match, because rlviser-py can open its window only once.
            r = subprocess.run([sys.executable, __file__, "--play", a, str(files[plain(a)]), b, str(files[plain(b)]),
                                "--steps", str(args.steps), *(["--greedy"] if choice.endswith("g") else [])])
            if r.returncode:
                sys.exit(r.returncode)
        print("\n=== Watch another match")
        for i, (a, b, result) in enumerate(pairs, 1):
            print(f"  {i:2d}  {a} (blue) vs {b} (orange){result and f'. In 256 games blue {result}'}")
        print(f"Add g, such as {len(pairs)}g, to make bots without such a word always play their most likely move.")
        try:
            choice = input(f"Press Enter for match {last % len(pairs) + 1}, or type another number and press Enter, or q to finish: ").strip().lower()
        except EOFError:
            choice = "q"
        print()


if __name__ == "__main__":
    main()
