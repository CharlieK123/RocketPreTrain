"""Play against our best bot yourself: 1v1 in the real Rocket League on this PC, you in blue and the bot in orange.

    python remote/rocket_league.py                     # Rocket League opens by itself, and the match starts
    python remote/rocket_league.py --bot some.pt       # another bot of all_improvements.py

RLBot (https://rlbot.org) joins the two. It has to be installed. It starts Rocket League without Easy Anti-Cheat, so matches
against the bot are offline only, and for online play the game has to be started again as usual.

The bot plays as in the scored matches: the network alone at temperature 0.5, a new move every 8 ticks, no rules of ours. RLBot
describes the game a little differently from the simulator in which the bot learned. Eyes turns that into the same 234 inputs, with
the same ObservationBuilder. How the car obeys is only known after a match, so this then drives the car's own moves again in the
simulator and prints how far apart the two are.

RLBot's Python package goes into .claude-runner, not into this PC's .venv.
"""
import argparse
import contextlib
import importlib
import json
import os
import re
import select
import subprocess
import sys
import tempfile
import time
import warnings
import webbrowser
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import clean_shards as C
from watch import key_pressed, output_to

PACKAGES = "rlbot==2.0.0b58", "rlbot_flatbuffers==0.19.0", "psutil==7.2.2"
AGENT = "rocketpretrain/big-run-bot"
BOT = "checkpoint_v4_all-improvements-with-Nexto-plain-own-FFNs_all-mean_*.pt"  # one for every quarter of a pass that is left, the last is the best
TICKS, RATE = 8, 120  # ticks for which a move is held, and ticks a second
LIFT = 5  # ticks after pressing jump in which the wheels still touch the floor
OCTANE = 118.0, 84.2, 36.2  # its hitbox, the only one that the bot has driven
SLOW = 240  # seconds after which a match should have begun


def get_rlbot():
    """RLBot's Python package, in a folder of its own."""
    if sys.version_info < (3, 11):
        C.stop(f"RLBot needs Python 3.11 or newer, and the .venv has {sys.version.split()[0]}.")
    folder = Path(".claude-runner").resolve() / re.sub(r"\W+", "-", PACKAGES[0])
    if not (folder / "ready").exists():
        print("Getting RLBot's Python package, once...", flush=True)
        r = subprocess.run([sys.executable, "-m", "pip", "install", "--quiet", "--no-deps", "--upgrade", "--only-binary=:all:", "--target", str(folder), *PACKAGES])
        if r.returncode:
            C.stop("RLBot's Python package could not be installed. The lines above say why.")
        (folder / "ready").touch()
    sys.path.insert(0, str(folder))
    importlib.invalidate_caches()
    os.environ.setdefault("RLBOT_LOG_LEVEL", "error")


def find_server():
    """RLBot's program that talks to the game."""
    path = next((Path(os.environ.get("LOCALAPPDATA", "")) / "RLBot5").rglob("RLBotServer.exe"), None)
    if not path:
        webbrowser.open("https://rlbot.org")
        C.stop("RLBot isn't installed yet. Its page opens in the browser now. Please download the RLBot v5 installer there, run it, "
               "open RLBot once and let it finish its downloads. Then close it and double-click again.")
    return path


def stores():
    """Where Rocket League is installed from: "Steam", "Epic", or both."""
    import winreg
    found = []
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Valve\Steam") as key:
            steam = Path(winreg.QueryValueEx(key, "SteamPath")[0])
        listed = (steam / "steamapps/libraryfolders.vdf").read_text(encoding="utf-8", errors="replace")
        libraries = [steam, *(Path(p.replace("\\\\", "\\")) for p in re.findall(r'"path"\s+"([^"]+)"', listed))]
        if any((library / "steamapps/appmanifest_252950.acf").is_file() for library in libraries):
            found.append("Steam")
    except OSError:
        pass  # no Steam here
    for item in Path(os.environ.get("PROGRAMDATA", "")).glob("Epic/EpicGamesLauncher/Data/Manifests/*.item"):
        try:
            if json.loads(item.read_text(encoding="utf-8")).get("DisplayName", "").startswith("Rocket League"):
                found.append("Epic")
                break
        except (OSError, ValueError):
            pass
    return found


def choose_store():
    found = stores()
    if len(found) == 1:
        return found[0]
    print("Rocket League is installed from both Steam and Epic." if found else "Rocket League was found neither in Steam nor in Epic.")
    while (choice := input("Type s for Steam or e for Epic, and press Enter: ").strip().lower()) not in ("s", "e"):
        pass
    return {"s": "Steam", "e": "Epic"}[choice]


def make_way(store):
    """RLBot starts the game itself, so it has to be closed. Epic's is different: RLBot needs an open one to read the login from its
    log, closes that and starts its own. If none is open it opens one with Easy Anti-Cheat, which refuses on PCs that have a driver
    it doesn't trust, and RLBot then waits forever. So the player opens Epic's, without Easy Anti-Cheat."""
    import psutil

    def running(name):
        return [p for p in psutil.process_iter(["name"]) if (p.info["name"] or "").lower().startswith(name)]

    def game():
        found = "closed"
        for p in running("rocketleague"):
            try:
                if "rlbot" in " ".join(p.cmdline()).lower():
                    return "RLBot's"
            except psutil.AccessDenied:  # Easy Anti-Cheat can hide it
                pass
            except psutil.NoSuchProcess:
                continue
            if "_eac" in p.info["name"].lower():
                found = "guarded"  # by Easy Anti-Cheat, or this is only its message
            elif found == "closed":
                found = "open"
        return found

    now, fine = game(), ("RLBot's", "open" if store == "Epic" else "closed")
    if now != "RLBot's":
        for p in running("rlbotserver"):  # an earlier try's, which may still be waiting for the game
            with contextlib.suppress(psutil.Error):
                p.kill()
    if now in fine:
        return
    if store == "Epic":
        print("\nPlease open Rocket League without Easy Anti-Cheat:\n"
              "  1. Close Rocket League if it's open, and any message from Easy Anti-Cheat.\n"
              "  2. In the Epic launcher, open your Library and click the three dots next to Rocket League.\n"
              "  3. Choose \"Launch without EAC\".\n"
              "This then goes on by itself: RLBot closes the game and opens it again for the match. (Any key in THIS window: go on anyway.)", flush=True)
    else:
        print("Rocket League is already open, but without RLBot. Please close it, then this goes on by itself. (Any key in THIS window: go on anyway.)", flush=True)
    key_pressed()
    while (now := game()) not in fine and not key_pressed():
        time.sleep(1)
    if now == "open":
        print("Rocket League is open.", flush=True)
        time.sleep(5)  # the log of the time before is gone by then


class Eyes:
    """RLBot's packets as the bot's 234 inputs. Show it every packet: some of what the bot sees follows from earlier ones."""

    def __init__(self, field):
        from model.observation import ObservationBuilder

        self.builder = ObservationBuilder()
        xy = np.array([[pad.location.x, pad.location.y] for pad in field.boost_pads], np.float32).reshape(-1, 2)
        far = np.linalg.norm(self.builder.pad_xy[:, None] - xy[None], axis=-1)
        if len(xy) != 34 or far.min(1).max() > 20 or len(set(far.argmin(1))) != 34:
            C.stop("this arena's boost pads aren't those of a standard one.")
        self.order, self.builder._sim_pad_order = far.argmin(1), np.arange(34)
        self.taken = np.full(34, -1)  # the frame in which each pad was picked up, -1 while it's there
        self.gone = np.zeros(34)  # RLBot's seconds since then
        self.floor = {}  # the last frame in which each car stood on its wheels
        self.touches, self.hit = None, False

    def see(self, packet):
        from rlbot.flat import AirState, MatchPhase

        frame = packet.match_info.frame_num
        there, gone = (np.array([getattr(pad, name) for pad in packet.boost_pads])[self.order] for name in ("is_active", "timer"))
        again = gone < self.gone - 1  # a car stood on it as it came back, so it was gone again at once
        self.taken, self.gone = np.where(there, -1, np.where((self.taken < 0) | again, frame, self.taken)), gone
        for car in packet.players:
            if car.air_state == AirState.OnGround:
                self.floor[car.player_id] = frame
        touches = [car.latest_touch and car.latest_touch.game_seconds for car in packet.players]
        if self.touches is None or packet.match_info.match_phase == MatchPhase.Countdown:
            self.touches, self.hit = touches, False
        ball = packet.balls[0].physics.location
        self.hit |= touches != self.touches or np.hypot(ball.x, ball.y) > 20

    def body(self, physics):
        from rlgym.rocket_league.api import PhysicsObject

        out, turn = PhysicsObject(), physics.rotation
        for name, v in (("position", physics.location), ("linear_velocity", physics.velocity), ("angular_velocity", physics.angular_velocity)):
            setattr(out, name, np.array([v.x, v.y, v.z], np.float32))
        out.euler_angles = np.array([turn.pitch, turn.yaw, turn.roll], np.float32)
        return out

    def car(self, car, frame):
        """Its state by the simulator's rules, where wheels, jump and flip are separate facts. RLBot gives one word for all of them."""
        from rlbot.flat import AirState

        jumping = car.air_state == AirState.Jumping
        wait = max(car.demolished_timeout, 0)
        return SimpleNamespace(
            team_num=car.team, physics=self.body(car.physics), boost_amount=car.boost, is_demoed=wait > 0, demo_respawn_timer=wait,
            on_ground=car.air_state == AirState.OnGround or jumping and frame - self.floor.get(car.player_id, -99) <= LIFT,
            has_flip=not car.has_double_jumped and not car.has_dodged and (jumping or not car.has_jumped or car.dodge_timeout > 0),
            is_jumping=jumping, is_flipping=car.air_state == AirState.Dodging)

    def state(self, packet):
        frame = packet.match_info.frame_num
        left = np.where(self.taken < 0, 0, self.builder.cooldown - (frame - self.taken) / RATE)
        return SimpleNamespace(cars={k: self.car(car, frame) for k, car in enumerate(packet.players)}, ball=self.body(packet.balls[0].physics),
                               boost_pad_timers=np.maximum(left, 0))

    def row(self, state, packet, me):
        from model.observation import MatchContext

        info, ball = packet.match_info, state.ball.position
        now = MatchContext(info.game_time_remaining, info.is_overtime, self.hit, *(team.score for team in packet.teams[:2]),
                           not self.hit and np.hypot(ball[0], ball[1]) < 20)
        return self.builder.flatten(self.builder.from_sim(me, state, now))[None]


class Driver:
    """Gives the bot's controls for every packet of one match."""

    def __init__(self, player, field, me):
        self.player, self.eyes, self.me = player, Eyes(field), me
        self.decided, self.controls = None, np.zeros(8, np.float32)
        self.drives, self.gaps, self.thought, self.looks = [], [], [], []  # for the report after the match
        self.scores, self.over = None, False

    def __call__(self, packet):
        from rlbot.flat import MatchPhase

        info = packet.match_info
        self.over = info.match_phase == MatchPhase.Ended and bool(self.thought)  # otherwise it's still the match before
        scores = [team.score for team in packet.teams[:2]]
        if self.scores and sum(scores) > sum(self.scores):
            print("GOAL  You {} - {} Bot".format(*scores), flush=True)
        self.scores = scores
        if len(packet.players) != 2 or not packet.balls:
            self.decided = None  # you aren't on the field yet, or have left it
            return np.zeros(8, np.float32)
        self.eyes.see(packet)
        if info.match_phase not in (MatchPhase.Kickoff, MatchPhase.Active):
            self.decided = None
            return np.zeros(8, np.float32)
        frame = info.frame_num
        self.looks.append(time.perf_counter())
        if self.decided is None or frame - self.decided >= TICKS:
            start = time.perf_counter()
            state = self.eyes.state(packet)
            self.controls = self.player.act(self.eyes.row(state, packet, self.me))[0]
            if self.decided is not None:
                self.gaps.append(frame - self.decided)
            self.thought.append(time.perf_counter() - start)
            self.drives.append((frame, state.cars[self.me], state.cars[1 - self.me].physics.position, state.ball.position, self.controls))
            # Packets can skip a frame. The moves keep their rhythm then, unless the bot is a whole move behind.
            self.decided = frame if self.decided is None or frame - self.decided >= 2 * TICKS else self.decided + TICKS
        return self.controls


def simulated(drives, late):
    """For each move: was the car on the floor, does the move differ clearly from the one before, and the units between where the car
    really was after it and where the simulator puts it. late: ticks for which the car still does the move before."""
    import RocketSim as rs
    from rlgym.rocket_league.sim import RocketSimEngine

    RocketSimEngine()  # it loads the arena's walls
    arena = rs.Arena(rs.GameMode.SOCCAR)
    sim = arena.add_car(0, rs.CarConfig(rs.CarConfig.OCTANE))
    steps = []
    for (_, _, _, _, last), (frame, car, other, ball, move), (then, after, _, _, _) in zip(drives, drives[1:], drives[2:]):
        here = car.physics.position
        alone = min(np.linalg.norm(here - other), np.linalg.norm(here - ball)) > 700
        # The simulator needs to know more than the game tells about jumps, flips and the slide.
        plain = not (last[5] or move[5] or last[7] or move[7] or car.is_jumping or car.is_flipping or car.is_demoed or after.is_demoed)
        if then - frame != TICKS or not alone or not plain or car.on_ground != after.on_ground:
            continue
        s = rs.CarState()
        s.pos, s.vel, s.ang_vel = (rs.Vec(*map(float, v)) for v in (here, car.physics.linear_velocity, car.physics.angular_velocity))
        s.rot_mat = rs.RotMat(*car.physics.rotation_mtx.T.flatten().tolist())
        s.boost, s.is_on_ground, s.wheels_with_contact = float(car.boost_amount), car.on_ground, (car.on_ground,) * 4
        s.has_jumped = s.has_flipped = not car.on_ground
        s.flip_time = 9.
        sim.set_state(s)
        b = arena.ball.get_state()
        b.pos, b.vel = rs.Vec(*map(float, ball)), rs.Vec(0, 0, 0)  # out of the car's way
        arena.ball.set_state(b)
        for controls, ticks in ((last, late), (move, TICKS - late)):
            u = rs.CarControls()
            u.throttle, u.steer, u.pitch, u.yaw, u.roll = map(float, controls[:5])
            u.boost = bool(controls[6])
            sim.set_controls(u)
            if ticks:
                arena.step(ticks)
        steps.append((car.on_ground, np.abs(move - last).max() > .5, np.linalg.norm(sim.get_state().pos.as_numpy() - after.physics.position)))
    return np.array(steps, float).reshape(-1, 3)


def report(driver):
    """Did the bot get and do what it does in the simulator?"""
    if len(driver.drives) < 100:
        return
    gaps, thought = np.array(driver.gaps), 1000 * np.array(driver.thought)
    print(f"\nThe bot chose {len(thought):,} moves, {np.mean(gaps == TICKS):.1%} of them {TICKS} ticks after the last one (longest {gaps.max()}). "
          f"Each took it {np.median(thought):.1f} ms, the slowest 1% over {np.percentile(thought, 99):.1f} ms (a tick lasts 8.3).")
    waits = np.diff(driver.looks)
    waits = waits[waits < .1]  # without goals and replays
    print(f"The game showed something new {np.sum(waits > .003) / waits.sum():.0f} times a second (it counts 120 ticks).")
    tries = np.stack([simulated(driver.drives, late) for late in range(7)])
    floor, new = tries[0, :, 0] > 0, tries[0, :, 1] > 0
    if new.sum() < 30:
        return
    # A move like the one before doesn't show when it came. Touches and landings, which the simulator can't know of, count for 5 units.
    off = np.minimum(tries[:, new, 2], 5)
    late, second = np.argsort(off.mean(1))[:2].tolist()
    worse = off[second] - off[late]
    for where, rows in ("on the floor", floor), ("in the air", ~floor):
        if rows.any():
            d = tries[late, rows, 2]
            print(f"Its car {where}, a move later, against the simulator: half of the time within {np.median(d):.2f} units, 95% within {np.percentile(d, 95):.2f} ({len(d):,} moves).")
    print(f"Its moves reach the car {late} tick{'s' * (late != 1)} late. Judged by {new.sum():,} moves that differ clearly from the one before: with a delay of 0 to 6 ticks the simulator is off by "
          + ", ".join(f"{m:.3f}" for m in off.mean(1)) + f". A delay of {second} fits worse by {worse.mean():.3f} (standard error {worse.std() / len(worse) ** .5:.3f}).", flush=True)


def play(player, port, each_second=lambda: None):
    """Drive the bot's car in the match that is on or about to begin. Returns its Driver once the match is over, or None if RLBot
    closes the connection, as it does with all of them whenever a match begins. each_second: may end it by returning True."""
    from rlbot import flat
    from rlbot.interface import MsgHandlingResult, SocketRelay

    relay, known, packets, driver = SocketRelay(AGENT), {}, [], None
    relay.match_config_handlers.append(lambda m: known.update(match=m))
    relay.field_info_handlers.append(lambda m: known.update(field=m))
    relay.controllable_team_info_handlers.append(lambda m: known.update(car=m))
    relay.packet_handlers.append(packets.append)
    relay.connect(wants_match_communications=False, wants_ball_predictions=False, rlbot_server_port=port)
    due = 0
    try:
        while True:
            if time.monotonic() > due:
                due = time.monotonic() + 1
                if each_second():
                    return driver
            if not packets and not select.select([relay.socket], [], [], 1)[0]:
                continue
            said = relay.handle_incoming_messages(blocking=not packets)
            if said == MsgHandlingResult.TERMINATED:
                return driver if driver and driver.over else None
            if driver is None and len(known) == 3:
                driver = Driver(player, known["field"], known["car"].controllables[0].index)
                relay.send_msg(flat.InitComplete())
            if said == MsgHandlingResult.NO_INCOMING_MSGS and packets:  # only the newest one counts
                if driver:
                    driver.me = known["car"].controllables[0].index
                    throttle, steer, pitch, yaw, roll, *buttons = driver(packets[-1]).tolist()
                    relay.send_msg(flat.PlayerInput(driver.me, flat.ControllerState(throttle, steer, pitch, yaw, roll, *(b > .5 for b in buttons))))
                    if driver.over:
                        return driver
                packets.clear()
    finally:
        with contextlib.suppress(OSError):  # RLBot has gone already
            relay.disconnect()
        relay.socket.close()


def public(log):
    """The lines of RLBot's log that anyone may read, as this window's text ends up on GitHub. RLBot starts Epic's version with the
    player's name and a code that signs in to the account."""
    lines = [line for line in log.splitlines() if not re.search(r"-\w+=|auth|token|password|user_?(id|name)", line, re.I)]
    return [re.sub(r"\b([0-9a-f]{32}|\d{15,})\b", "[id]", line, flags=re.I) for line in lines]


def name_of(path):
    """The bot's name as in the scored matches, such as "big run bot own FFNs". Of a smaller run, the file's name."""
    big = re.fullmatch(r"checkpoint_v4_all-improvements-with-Nexto-plain(.*)_all-mean_\d+", path.stem)
    return "big run bot" + big[1].replace("-", " ") if big else path.stem


def match(store, minutes=5, name="big run bot"):
    from rlbot import flat

    length = {5: "FiveMinutes", 10: "TenMinutes", 20: "TwentyMinutes"}[minutes]
    octane = flat.PlayerLoadout(car_id=23, wheels_id=1580, boost_id=35, engine_audio_id=6919, trails_id=3220, goal_explosion_id=4118)
    bot = flat.CustomBot(name=name[0].upper() + name[1:], root_dir=str(Path.cwd()), run_command="", loadout=octane, agent_id=AGENT)
    return flat.MatchConfiguration(
        launcher=getattr(flat.Launcher, store), auto_start_agents=False, wait_for_agents=True, game_map_upk="Stadium_P",
        player_configurations=[flat.PlayerConfiguration(flat.Human(), 0), flat.PlayerConfiguration(bot, 1)],
        game_mode=flat.GameMode.Soccar, mutators=flat.MutatorSettings(match_length=getattr(flat.MatchLengthMutator, length)),
        existing_match_behavior=flat.ExistingMatchBehavior.Restart, enable_rendering=flat.DebugRendering.AlwaysOff, enable_state_setting=False)


def find_bot():
    from retrain_v4 import find_data

    found = sorted(find_data().parent.glob(BOT), key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    if not found:
        C.stop(f"the best bot is missing ({BOT}).")
    return found[-1]


def faster(model):
    """The same network, for moves one at a time. The weights of layers that each entity has for itself are put together once, here, and no
    longer for every move, which takes half of its time. Then every step is worked out beforehand, where PyTorch still can (2.16 can't)."""
    import torch
    from compare_bots import DIMS
    from model.entity import Own
    from model.modules import EntityFFN

    def together(part):
        weight, bias = (torch.stack([getattr(one, name) for one in part.each]) for name in ("weight", "bias"))
        return lambda x: torch.baddbmm(bias[:, None], x, weight.mT)

    def once(part):
        up, bias, down, last = (torch.stack([getattr(layers[i], name) for i in part.whose]) for layers in (part.up, part.down) for name in ("weight", "bias"))

        def forward(x):
            x = torch.baddbmm(bias[:, None], x.transpose(0, 1), up.mT)
            return torch.baddbmm(last[:, None], torch.nn.functional.gelu(x), down.mT).transpose(0, 1)
        return forward

    with torch.inference_mode(), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for part in model.eval().modules():
            if isinstance(part, EntityFFN) and not part.bodies:
                part.forward = once(part)
            if isinstance(part, Own):
                part.forward = together(part)
        if hasattr(torch.jit, "freeze"):
            model = torch.jit.freeze(torch.jit.trace(model, torch.zeros(1, sum(DIMS)).split(DIMS, -1), check_trace=False))
    return model


def load(path):
    """A function that gives the bot for one match. Its first moves take longer, so it makes some here, before the match begins."""
    import torch
    from nexto_bc import Match

    torch.set_num_threads(2)  # the game needs the others
    bot = C.open_bot("the big run bot", path, "cpu")
    if not bot.told:
        C.stop(f"{path.name} isn't a bot of all_improvements.py.")
    bot.model = faster(bot.model)

    def new():
        return C.picking(bot, C.COOL, int(time.time()), wait=False)

    match = Match()
    match.new_game()
    player, row, took = new(), match.observation()[1:], []
    for _ in range(100):
        start = time.perf_counter()
        player.act(row)
        took.append(time.perf_counter() - start)
    print(f"{path.name} is loaded. A move takes it {1000 * np.median(took[20:]):.1f} ms, a tick of the game lasts 8.3.", flush=True)
    return new


def shut_down(manager):
    """Ends RLBot. If it has closed already, its own shut_down expects a BrokenPipeError, but Windows raises a ConnectionAbortedError."""
    link = manager.rlbot_interface
    if not link.is_connected:
        return
    link.logger.disabled = True  # it calls it an error that RLBot closes
    stop = link.stop_match

    def stop_match(**how):
        try:
            stop(**how)
        except ConnectionError as e:
            raise BrokenPipeError from e
    link.stop_match = stop_match
    manager.shut_down()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--bot", type=Path, help="Another bot than the best one, such as the big run bot")
    p.add_argument("--minutes", type=int, choices=(5, 10, 20), default=5)
    p.add_argument("--store", choices=("Steam", "Epic", "NoLaunch"), help="Where Rocket League was installed from. NoLaunch: it's running already")
    p.add_argument("--server", type=Path, help="RLBotServer, if it isn't where RLBot's installer puts it")
    args = p.parse_args()

    C.stage("Getting ready")
    path = args.bot or find_bot()
    new_player = load(path)
    get_rlbot()
    server = args.server or find_server()
    store = args.store or choose_store()
    if store != "NoLaunch":
        make_way(store)

    from rlbot.managers import MatchManager

    manager = MatchManager(server)
    with tempfile.TemporaryFile() as log:
        def last_lines():
            log.seek(0)
            print("What RLBot said last:\n" + "\n".join(public(log.read().decode("utf-8", "replace"))[-30:]), flush=True)

        with output_to(log):  # RLBot and the game would otherwise keep this window's output open
            manager.ensure_server_started()
        try:
            while True:
                C.stage(f"You (blue) against the {name_of(path)} (orange)")
                print(f"RLBot opens Rocket League now, which can take 2 minutes, and then the match begins. It's {args.minutes} minutes long.\n"
                      "Press any key in THIS window to end it early.", flush=True)
                key_pressed()  # forget keys typed until now
                start, state = time.monotonic(), {"stopped": False, "late": False}

                def each_second():
                    if not state["late"] and time.monotonic() - start > SLOW and manager.packet is None:
                        state["late"] = True
                        print(f"\nNo match has begun in {SLOW // 60} minutes. If Rocket League isn't open, or shows only its menu, press a key here and tell Claude.", flush=True)
                        last_lines()
                    state["stopped"] |= key_pressed()
                    return state["stopped"]

                link = manager.rlbot_interface
                try:
                    if link.is_connected and not link._running:  # it was connected for the match before
                        raise ConnectionError
                    manager.start_match(match(store, args.minutes, name_of(path)), wait_for_start=False, ensure_server_started=False)
                except ConnectionError:
                    C.stop("RLBot has closed. Double-click again for another match.")
                player, driver = new_player(), None
                while not state["stopped"] and driver is None:
                    driver = play(player, manager.rlbot_server_port, each_second)
                    if driver is None and not state["stopped"]:
                        if not manager.rlbot_interface.is_connected or not manager.rlbot_interface._running:
                            last_lines()
                            C.stop("RLBot has closed.")
                        time.sleep(.2)
                if driver:
                    you, bot = driver.scores or (0, 0)
                    print(f"{'FINAL' if driver.over else 'STOPPED'}  You {you} - {bot} Bot", flush=True)
                    C.only_prints(report, driver)
                try:
                    again = input("\nPress Enter to play again, or type q and press Enter to finish: ")
                except EOFError:
                    again = "q"
                if again.strip().lower() == "q":
                    break
        finally:
            shut_down(manager)
    print("Before you play online again, close Rocket League and start it as usual.")


if __name__ == "__main__":
    main()
