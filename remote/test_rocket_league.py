"""rocket_league.py against a stand-in for RLBot and the game: the simulator, which speaks RLBot's language over the real connection.

RLBot's own Python package is used on both sides. Not tested here: the real RLBotServer, and Rocket League itself.
"""
import copy
import os
import random
import select
import socket
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(REPO), str(REPO / "remote")]

import nexto_bc  # noqa: E402
import rocket_league as R  # noqa: E402
from bc_loader import load_action_table  # noqa: E402

TABLE = load_action_table()
SECONDS = 12  # on the clock of a match in the stand-in


def chaser(row, rng=None):
    """Drives at the ball. rng: and presses something else now and then, so there are jumps, flips, touches and demolitions."""
    if rng is not None and rng.random() < .3:
        return TABLE[rng.integers(len(TABLE))]
    steer = np.clip(3 * np.arctan2(row[49], row[48]), -1, 1)
    return TABLE[np.abs(TABLE - np.float32([1, steer, 0, steer, 0, 0, 1, 0])).sum(1).argmin()]


class Game:
    """nexto_bc.Match tick by tick, told as RLBot tells the real game (its schema's comments say what each field means)."""

    def __init__(self):
        for name, value in (("TICKS", 1), ("FPS", 120)):
            patch = mock.patch.object(nexto_bc, name, value)
            patch.start()
        self.match, self.frame, self.touch, self.double, self.taken = nexto_bc.Match(), 1000, [None, None], [0, 0], {}
        self.match.new_game()
        pads = [(*pad.get_pos().as_tuple(), pad.is_big) for pad in self.match.engine._arena.get_boost_pads()]
        self.order = sorted(range(34), key=lambda i: pads[i][1::-1])  # by y, then by x
        self.pads = [pads[i] for i in self.order]

    def step(self, controls):
        self.match.step(np.asarray(controls, np.float32))
        self.frame += 1
        for k, car in enumerate(self.match.state.cars.values()):
            if car.ball_touches:
                self.touch[k] = self.frame / 120
            self.double[k] = self.double[k] + 1 if car.has_double_jumped else 0

    def field(self):
        from rlbot import flat
        return flat.FieldInfo([flat.BoostPad(flat.Vector3(x, y, z), big) for x, y, z, big in self.pads])

    def packet(self, phase=None):
        import RocketSim as rs
        from rlbot import flat

        def physics(body):
            turn = rs.RotMat(*body.rotation_mtx.T.flatten().tolist()).as_angle()
            place, speed, spin = (flat.Vector3(*map(float, v)) for v in (body.position, body.linear_velocity, body.angular_velocity))
            return flat.Physics(place, flat.Rotator(turn.pitch, turn.yaw, turn.roll), speed, spin)

        m, players = self.match, []
        for k, car in enumerate(m.state.cars.values()):
            air = flat.AirState
            state = (air.Jumping if car.is_jumping else air.OnGround if car.on_ground else air.Dodging if car.is_flipping
                     else air.DoubleJumping if 0 < self.double[k] <= 13 else air.InAir)
            left = 1.25 - car.air_time_since_jump
            players.append(flat.PlayerInfo(
                physics=physics(car.physics), air_state=state, boost=car.boost_amount, team=car.team_num, player_id=77 + k,
                dodge_timeout=left if car.has_jumped and left > 0 and not car.on_ground and not car.has_flipped and not car.has_double_jumped else -1,
                demolished_timeout=car.demo_respawn_timer if car.is_demoed else -1, has_jumped=car.has_jumped,
                has_double_jumped=car.has_double_jumped, has_dodged=car.has_flipped,
                latest_touch=None if self.touch[k] is None else flat.Touch(self.touch[k])))
        timers = [float(m.state.boost_pad_timers[i]) for i in self.order]
        phase = phase or (flat.MatchPhase.Active if m.hit else flat.MatchPhase.Kickoff)
        packet = flat.GamePacket(
            players=players, balls=[flat.BallInfo(physics(m.state.ball))], teams=[flat.TeamInfo(k, score) for k, score in enumerate(m.scores)],
            boost_pads=[flat.BoostPadState(t <= 0, (10 if big else 4) - t if t > 0 else 0) for t, (*_, big) in zip(timers, self.pads)],
            match_info=flat.MatchInfo(seconds_elapsed=self.frame / 120, game_time_remaining=m.remaining, is_overtime=m.overtime,
                                      match_phase=phase, frame_num=self.frame))
        return flat.GamePacket.unpack(packet.pack())


class StandIn:
    """RLBotServer and Rocket League in one. It sends a packet for every tick and waits for the bot's answer."""

    def __init__(self, port, skip=0., leaves=False):
        """leaves: it closes after the first match by itself."""
        self.listener = socket.create_server(("127.0.0.1", port))
        self.port, self.skip, self.leaves = self.listener.getsockname()[1], skip, leaves
        self.links, self.config, self.inputs, self.running = [], None, [], True

    def run(self):
        while self.running:
            ready = select.select([self.listener, *(link["socket"] for link in self.links)], [], [], 60)[0]
            if not ready:
                return
            for s in ready:
                if s is self.listener:
                    self.links.append({"socket": s.accept()[0], "agent": None, "closes": False})
                else:
                    self.hear(next(link for link in self.links if link["socket"] is s))
        for link in self.links:
            link["socket"].close()
        self.listener.close()

    def send(self, link, message):
        from rlbot import flat
        data = flat.CorePacket(message).pack()
        link["socket"].sendall(len(data).to_bytes(2, "big") + data)

    def read(self, link):
        from rlbot import flat

        def exactly(n):
            data = b""
            while len(data) < n:
                more = link["socket"].recv(n - len(data))
                if not more:
                    raise ConnectionError
                data += more
            return data
        return flat.InterfacePacket.unpack(exactly(int.from_bytes(exactly(2), "big"))).message

    def hear(self, link):
        from rlbot import flat
        try:
            said = self.read(link)
        except OSError:
            self.links.remove(link)
            return None
        match said:
            case flat.ConnectionSettings():
                link.update(agent=said.agent_id, closes=said.close_between_matches)
                self.introduce(link)
            case flat.MatchConfiguration():
                self.config = said
                for other in [other for other in self.links if other["closes"]]:
                    self.send(other, flat.DisconnectSignal())
                    self.links.remove(other)
            case flat.InitComplete() if link["agent"]:
                self.play(link)
                self.running = not self.leaves
            case flat.DisconnectSignal():
                self.links.remove(link)
            case flat.StopCommand():
                self.running = not said.shutdown_server
        return said

    def introduce(self, link):
        from rlbot import flat
        if self.config and link["agent"]:
            assert [p.variety.agent_id for p in self.config.player_configurations if isinstance(p.variety, flat.CustomBot)] == [link["agent"]]
            self.game = Game()
            self.game.match.remaining = SECONDS
            for message in (self.config, self.game.field(), flat.ControllableTeamInfo(1, [flat.ControllableInfo(1, 78)])):
                self.send(link, message)

    def play(self, link):
        """One match: countdown, kick-off, goals with a pause, the end."""
        from rlbot import flat
        phases, game, rng, before = flat.MatchPhase, self.game, random.Random(1), (0, 0)
        self.inputs.append([])

        def show(phase=None):
            """The bot's controls after this packet, or None if it has gone."""
            packet = game.packet(phase)
            for other in list(self.links):
                self.send(other, packet)
            while link in self.links:
                if isinstance(said := self.hear(link), flat.PlayerInput):
                    c = said.controller_state
                    self.inputs[-1].append((packet.match_info.frame_num, int(packet.match_info.match_phase), (
                        c.throttle, c.steer, c.pitch, c.yaw, c.roll, c.jump, c.boost, c.handbrake)))
                    return self.inputs[-1][-1][2]

        def pause(phase, frames):
            for _ in range(frames):
                show(phase)
                game.frame += 1

        pause(phases.Countdown, 20)
        human, bot = np.zeros(8, np.float32), np.zeros(8, np.float32)
        ticks = 0
        while not game.match.done:
            if ticks % 8 == 0:
                human = chaser(game.match.observation()[0])
            if rng.random() >= self.skip:
                bot = show()
                if bot is None:
                    return
            game.step([human, bot])
            ticks += 1
            if tuple(game.match.scores) != before and not game.match.done:
                before = tuple(game.match.scores)
                pause(phases.GoalScored, 10)
                pause(phases.Replay, 10)
                pause(phases.Countdown, 20)
                ticks = 0
        show(phases.Ended)


class TestRocketLeague(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            import rlbot  # noqa: F401
        except ImportError:
            R.get_rlbot()

    def setUp(self):
        self.addCleanup(mock.patch.stopall)

    def test_same_rows(self):
        """All 234 inputs of both cars as in the simulator, on every tick, with jumps, flips, goals and demolished cars."""
        rng, game = np.random.default_rng(3), Game()
        random.seed(3)
        eyes, off, flags, seen = R.Eyes(game.field()), [], [], []
        eyes.see(game.packet())
        controls, waits = np.zeros((2, 8), np.float32), 0
        for tick in range(30_000):
            right, packet = game.match.observation(), game.packet()
            if tick % 8 == 0:
                controls = np.stack([chaser(row, rng) for row in right])
            eyes.see(packet)
            state = eyes.state(packet)
            rows = np.concatenate([eyes.row(state, packet, k) for k in (0, 1)])
            mechanics = [*range(16, 20), *range(42, 46)]
            flags.append(rows[:, mechanics] != right[:, mechanics])
            seen.append(right[:, mechanics])
            rows[:, mechanics] = right[:, mechanics]
            off.append(np.abs(rows - right).max(0))
            waits += right[0, 46] > 0
            if tick == 15_000:  # the bot drives into the other car too seldom
                game.match.state.cars[nexto_bc.AGENTS[1]].demo_respawn_timer = 1.5
                game.match.state = game.match.engine.set_state(game.match.state, {})
            goals = sum(game.match.scores)
            game.step(controls)
            if sum(game.match.scores) > goals:
                from rlbot.flat import MatchPhase
                eyes.see(game.packet(MatchPhase.Countdown))
            if game.match.done:
                game.match.new_game()
                eyes = R.Eyes(game.field())
        off, flags, seen = np.max(off, 0), np.mean(flags, (0, 1)), np.mean(seen, (0, 1))
        pads = np.arange(65, 234, 5)
        print("Largest difference:", off[np.setdiff1d(np.arange(234), pads)].max(), "| pad timers:", off[pads].max(),
              "\nRows in which a flag differs:", flags.round(5), "\nRows with that flag:", seen.round(3), "\nTicks with a demolished car:", waits)
        self.assertLess(off[np.setdiff1d(np.arange(234), pads)].max(), 1e-3)
        self.assertLess(off[pads].max(), 5e-3)  # a tick
        self.assertLess(flags.max(), .005)
        self.assertGreater(seen.min(), .01)
        self.assertGreater(waits, 100)

    def test_pad_taken_again(self):
        """A car stands on a pad as it comes back, and takes it in the same tick: it's never there, and gone for 10 more seconds."""
        game = Game()
        eyes, timers = R.Eyes(game.field()), game.match.state.boost_pad_timers
        big = game.order[[size for *_, size in game.pads].index(True)]
        for tick in range(3000):
            timers[big] = 10 - tick % 1200 / 120
            packet = game.packet()
            eyes.see(packet)
            self.assertAlmostEqual(float(eyes.state(packet).boost_pad_timers.max()), 10 - tick % 1200 / 120, places=3)
            game.frame += 1
        timers[big] = 0
        packet = game.packet()
        eyes.see(packet)
        self.assertEqual(eyes.state(packet).boost_pad_timers.max(), 0)

    def test_same_match(self):
        """Over the connection the bot does what it does in the simulator: the same moves from the kick-off on, each for 8 ticks."""
        random.seed(5)
        stand_in, moves = StandIn(0), []

        class Player:
            def act(self, row):
                moves.append(chaser(row[0]))
                return moves[-1][None]

        from rlbot import flat
        stand_in.config = R.match("NoLaunch")
        threading.Thread(target=stand_in.run, daemon=True).start()
        driver = R.play(Player(), stand_in.port)
        self.assertTrue(driver.over)
        inputs = stand_in.inputs[0]
        playing = [(frame, controls) for frame, phase, controls in inputs if phase in (int(flat.MatchPhase.Kickoff), int(flat.MatchPhase.Active))]
        self.assertTrue(all(not any(controls) for _, phase, controls in inputs if phase in (int(flat.MatchPhase.Countdown), int(flat.MatchPhase.Replay))))
        first = [controls for _, controls in playing[:8 * 50]]
        np.testing.assert_allclose(first, np.repeat(moves[:50], 8, 0), atol=1e-6)

        mock.patch.stopall()  # 8 ticks a step again
        random.seed(5)
        match = nexto_bc.Match()
        match.new_game()
        for move in moves[:40]:
            both = [chaser(row) for row in match.observation()]
            np.testing.assert_array_equal(both[1], move)
            match.step(np.stack(both))
        self.assertEqual(set(driver.gaps), {8})
        R.report(driver)

    def test_faster(self):
        """The network that plays is the one of the scored matches: the same odds in every row, for the big run bot's kind, the one with separate networks and the one fitted to the game."""
        import torch
        from compare_bots import DIMS
        from model.entity import network

        rng, match, rows = np.random.default_rng(1), nexto_bc.Match(), []
        match.new_game()
        for _ in range(400):
            rows.append(match.observation())
            match.step(np.stack([chaser(row, rng) for row in rows[-1]]))
        for kind in {}, {"ffn": "own"}, {"fitted": 3}:
            model = network(**kind).eval()
            fast = R.faster(copy.deepcopy(model))
            with torch.inference_mode():
                for row in np.concatenate(rows):
                    x = torch.from_numpy(row[None]).split(DIMS, -1)
                    np.testing.assert_allclose(fast(*x).softmax(-1), model(*x).softmax(-1), atol=1e-6)

    def test_names(self):
        for file, name in (("", "big run bot"), ("-own-FFNs", "big run bot own FFNs"), ("-512-wide", "big run bot 512 wide")):
            self.assertEqual(R.name_of(Path(f"checkpoint_v4_all-improvements-with-Nexto-plain{file}_all-mean_20.pt")), name)
        ten_shards = "checkpoint_v4_all-improvements-with-Nexto_mean_20"
        self.assertEqual(R.name_of(Path(ten_shards + ".pt")), ten_shards)

    def test_whole_program(self):
        """As with a double-click: two matches, the second with lost packets like the first, and then it ends and leaves nothing running.
        On 30 Dec 2026 RLBot was gone when Charlie typed q. That is no error, and a rematch then says what to do."""
        import torch
        from errand import ErrandNet
        from main import Model

        with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
            root = Path(tmp) / "Rocket Pre Train"
            inner = root / "RocketPreTrain"
            (inner / "data/gc/states").mkdir(parents=True)
            (inner / "data/gc/states/shard_00000.zst").touch()
            for n in (4, 20):
                torch.save({"model": Model(sight=True, fine=True, ffn="own").state_dict(), "tanks": ErrandNet().state_dict()}, inner / R.BOT.replace("*", str(n)))
            import rlbot
            env = {**os.environ, "PYTHONPATH": os.pathsep.join([str(REPO), str(Path(rlbot.__file__).parents[1])]), "PYTHONUTF8": "1"}  # for the stand-in

            def play(typed, *how):
                call = " ".join([f'"{sys.executable}" "{Path(__file__).resolve()}" --stand-in', *how])
                if os.name == "nt":
                    server = Path(tmp) / "RLBotServer.bat"
                    server.write_text(f"@{call} %1\n")
                else:
                    server = Path(tmp) / "RLBotServer"
                    server.write_text(f"#!/bin/sh\nexec {call} $1\n")
                    server.chmod(0o755)
                start = time.monotonic()
                job = subprocess.run([sys.executable, str(REPO / "remote/rocket_league.py"), "--store", "NoLaunch", "--server", str(server)], cwd=root, env=env,
                                     input=typed, text=True, encoding="utf-8", stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=600)
                print(job.stdout, f"\n{time.monotonic() - start:.0f}s")
                self.assertNotIn("Traceback", job.stdout)
                return job

            job = play("q\n", "--leaves")
            self.assertEqual(job.returncode, 0)
            self.assertEqual(job.stdout.count("FINAL  You"), 1)
            self.assertIn("Before you play online again", job.stdout)
            job = play("\n", "--leaves")
            self.assertEqual(job.returncode, 1)
            self.assertIn("RLBot has closed", job.stdout)

            job = play("\nq\n")
            self.assertEqual(job.returncode, 0)
            self.assertIn("own-FFNs_all-mean_20.pt is loaded", job.stdout)
            self.assertIn("You (blue) against the big run bot own FFNs (orange)", job.stdout)
            self.assertEqual(job.stdout.count("FINAL  You"), 2)
            self.assertEqual(job.stdout.count("The bot chose"), 2)
            for bad in "Traceback", "ERROR", "WARNING":
                self.assertNotIn(bad, job.stdout)
            self.assertTrue(list((root / ".claude-runner").glob("rlbot-*/rlbot/interface.py")))

    def test_where_the_game_is(self):
        """Steam's and Epic's own lists of games, with a library on another disk. An open game without RLBot has to be closed first,
        and Epic's has to be opened without Easy Anti-Cheat.
        And what RLBot says about starting it is shown without the player's account."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            registry = mock.MagicMock()
            registry.QueryValueEx.return_value = str(tmp / "steam"), 1
            (tmp / "steam/steamapps").mkdir(parents=True)
            (tmp / "games/steamapps").mkdir(parents=True)
            other = str(tmp / "games").replace("\\", "\\\\")
            (tmp / "steam/steamapps/libraryfolders.vdf").write_text(f'"libraryfolders"\n{{\n\t"1"\n\t{{\n\t\t"path"\t\t"{other}"\n\t}}\n}}\n')
            epic = tmp / "Epic/EpicGamesLauncher/Data/Manifests"
            epic.mkdir(parents=True)
            (epic / "a.item").write_text('{"DisplayName": "Another game"}')
            with mock.patch.dict(sys.modules, winreg=registry), mock.patch.dict(os.environ, PROGRAMDATA=str(tmp)):
                self.assertEqual(R.stores(), [])
                (tmp / "games/steamapps/appmanifest_252950.acf").touch()
                self.assertEqual(R.stores(), ["Steam"])
                (epic / "b.item").write_text('{"DisplayName": "Rocket League\u00ae"}', encoding="utf-8")
                self.assertEqual(R.stores(), ["Steam", "Epic"])
                registry.OpenKey.side_effect = OSError
                self.assertEqual(R.choose_store(), "Epic")

        log = ("Starting\n-epicusername=Some One -EpicPortal\nargs: \"-AUTH_PASSWORD=0123abcd\"\nsteam 76561198000000000 and epic 0123456789abcdef0123456789ABCDEF\n"
               "Could not find Epic Games")
        self.assertEqual(R.public(log), ["Starting", "steam [id] and epic [id]", "Could not find Epic Games"])

        import psutil

        def process(name, *line):
            return mock.Mock(info={"name": name}, cmdline=mock.Mock(return_value=line))
        hidden = process("RocketLeague.exe")
        hidden.cmdline.side_effect = psutil.AccessDenied
        guarded, plain, ours, server = process("RocketLeague_EAC.exe", "RocketLeague_EAC.exe"), process("RocketLeague.exe", "RocketLeague.exe"), \
            process("RocketLeague.exe", "RocketLeague.exe", "-rlbot"), process("RLBotServer.exe")
        for store, *seen in (("Steam", [hidden], [plain], []), ("Steam", []), ("Steam", [ours]), ("Epic", [ours]), ("Epic", [plain]),
                             ("Epic", [], [guarded], [hidden, guarded], [], [plain]), ("Epic", [guarded], [hidden])):
            server.kill.reset_mock()
            # RLBot's own program is looked for after the first look at the game, unless RLBot runs it already.
            looks = [seen[0], *([[server]] if ours not in seen[0] else []), *seen[1:]]
            with self.subTest(store=store, seen=len(seen)), mock.patch("psutil.process_iter", side_effect=[[process("steam.exe"), *look] for look in looks]) as looked, \
                    mock.patch("time.sleep"):
                R.make_way(store)
                self.assertEqual(looked.call_count, len(looks))
                self.assertEqual(server.kill.called, ours not in seen[0])


if __name__ == "__main__":
    if "--stand-in" in sys.argv:
        StandIn(int(sys.argv[-1]), skip=.02, leaves="--leaves" in sys.argv).run()
    else:
        unittest.main()
