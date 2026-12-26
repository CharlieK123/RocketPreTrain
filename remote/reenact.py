"""Lessons from people's own plays: a finished bot drives moments of them again in the simulator.

A copy of people only knows the places that people get into. In a match it soon stands a little beside them, with the ball
a little further away, and no row shows what a person would do from there. Here it gets into its own places.

A moment begins in one of the plays that the bot has learned from anyway, up to two seconds before the player touches the
ball. The bot's car stands where the player's stood, TRIES times side by side, and each try draws its own moves. The other
car drives as it did in the game, and so does the ball until the bot touches it. After every PICK rows the try that is
nearest to what the player did goes on, again TRIES times, and the others are forgotten. So the bot is led along the
player's way, but by moves of its own. What was kept becomes rows to learn from: what it saw, and what it pressed.

No goal counts here, nothing judges a play but the recording, and no games are added. In the lab, small bots that learned
from such rows in a short training of their own won 0.7 goals in five minutes against the ones they came from, 100,000
rows were as good as 400,000, and a second round won nothing more.

    seen, moves = lessons(checkpoint, folders, rows, device, workers)      # practice.py mixes them into its batches

The processes only simulate. The bot itself runs once, in the program that calls this, and draws the moves for all of them.
"""
import json
import multiprocessing
import sys
import time
import traceback
from multiprocessing.connection import wait
from multiprocessing.shared_memory import SharedMemory
from pathlib import Path

import numpy as np
import RocketSim as rs

HERE = Path(__file__).resolve().parent
sys.path[:0] = [p for p in (str(HERE), str(HERE.parent)) if p not in sys.path]
import bc_loader as L  # noqa: E402
from model.observation import ANG_SCALE, POS_DIV, POS_SCALE, VEL_SCALE, Ball, Car, ObservationBuilder  # noqa: E402

TRIES, PICK, LONGEST = 16, 3, 30  # tries of a moment, rows until the best one is picked, and rows that a moment lasts at most
HEAT = .8  # the bot draws its moves at this temperature, and has to learn them at it too
SOON = 4, 30  # a moment begins so many rows before the player touches the ball
MOMENTS = 48  # that a process has side by side
PART = 10_000  # rows from one shard, before a process goes on to another one
TOO_FAR = 6.  # a moment ends when even its best try is this far from the player, in the units of Practice.apart
BALL, SPEED = 350, 600  # after a touch the ball may be so many units, and units a second, from the recorded one
AWAY = 900  # units. From there a car can't touch anything within a row
NEVER = 99
TICKS = 8
JUMPING, FLIPPING = 18, 19  # inputs

# What a car's 26 numbers are: place, speed, spin, three axes, boost, wheels down, a flip left, jumping, flipping, demolished, seconds until it is back
PLACE, MOVES, SPIN, AHEAD, RIGHT, UP = (slice(k, k + 3) for k in range(0, 18, 3))
BOOST, DOWN, FLIP, DEMO, BACK = 18, 19, 20, 23, 24


def bodies(x):
    """Both cars [n, 2, 26] and the ball [n, 9] in the field, in units and seconds, from rows as the bot sees them."""
    x = np.asarray(x, np.float32)
    ahead, up = x[:, 9:12], x[:, 12:15]
    axes = np.stack([ahead, np.cross(up, ahead), up], 1)

    def turned(k, scale):  # three numbers seen from the car
        return np.einsum("nji,nj->ni", axes, x[:, k:k + 3]) * np.float32(scale)

    cars, ball = np.zeros((len(x), 2, 26), np.float32), np.empty((len(x), 9), np.float32)
    me, other = cars[:, 0], cars[:, 1]
    me[:, PLACE], me[:, MOVES], me[:, SPIN] = x[:, :3] * POS_DIV, turned(3, VEL_SCALE), turned(6, ANG_SCALE)
    me[:, 9:18], me[:, BOOST], me[:, DOWN:DOWN + 4] = axes.reshape(-1, 9), x[:, 15] * 100, x[:, 16:20]
    other[:, PLACE], other[:, MOVES] = me[:, PLACE] + turned(26, POS_SCALE), me[:, MOVES] + turned(29, VEL_SCALE)
    other[:, SPIN], other[:, AHEAD], other[:, UP] = turned(32, ANG_SCALE), turned(35, 1), turned(38, 1)
    other[:, RIGHT] = np.cross(other[:, UP], other[:, AHEAD])
    other[:, BOOST], other[:, DOWN:DOWN + 4], other[:, DEMO], other[:, BACK] = x[:, 41] * 100, x[:, 42:46], x[:, 46], x[:, 47] * 3
    ball[:, :3], ball[:, 3:6], ball[:, 6:] = me[:, PLACE] + turned(48, POS_SCALE), me[:, MOVES] + turned(51, VEL_SCALE), turned(54, ANG_SCALE)
    return cars, ball


def state(car, since_jump):
    """A car's 26 numbers as the simulator wants them. since_jump: seconds since the jump, if it is in the air with a flip left."""
    c, s, v = car.tolist(), rs.CarState(), rs.Vec
    down = c[DOWN] > .5
    s.pos, s.vel, s.ang_vel = v(*c[PLACE]), v(*c[MOVES]), v(*c[SPIN])
    s.rot_mat = rs.RotMat(v(*c[AHEAD]), v(*c[RIGHT]), v(*c[UP]))
    s.boost, s.is_on_ground, s.wheels_with_contact = min(max(c[BOOST], 0.), 100.), down, (down,) * 4
    if not down:
        s.has_jumped, s.air_time = True, .5
        if c[FLIP] > .5:
            s.air_time_since_jump = since_jump
        else:
            s.has_double_jumped = True
    if c[DEMO] > .5:
        s.is_demoed, s.demo_respawn_timer, s.pos = True, max(c[BACK], .2), v(0., 0., 3000.)
    return s


class Field:
    """So many matches side by side. The bot has the blue car, which attacks towards +y as in every row it learns from."""

    def __init__(self, count, table):
        L.init_sim()
        self.view = ObservationBuilder()
        self.arenas = [rs.Arena(rs.GameMode.SOCCAR, rs.MemoryWeightMode.LIGHT, 120) for _ in range(count)]  # 0.35 MB each, not 1.2. It plays the same
        self.me = [arena.add_car(rs.Team.BLUE) for arena in self.arenas]
        self.other = [arena.add_car(rs.Team.ORANGE) for arena in self.arenas]
        places = np.array([p.get_pos().as_tuple()[:2] for p in self.arenas[0].get_boost_pads()])
        gap = np.linalg.norm(self.view.pad_xy[:, None] - places, axis=2)
        order = gap.argmin(1)
        if len(set(order)) != 34 or gap.min(1).max() > 2.01:
            raise ValueError("The simulator's boost pads aren't where the rows have them")
        self.pads = [[pads[k] for k in order] for pads in (arena.get_boost_pads() for arena in self.arenas)]
        for k, arena in enumerate(self.arenas):
            arena.set_ball_touch_callback(self._touch, k)
        self.moves = []
        for throttle, steer, pitch, yaw, roll, jump, boost, slide in table.tolist():
            u = rs.CarControls()
            u.throttle, u.steer, u.pitch, u.yaw, u.roll = throttle, steer, pitch, yaw, roll
            u.jump, u.boost, u.handbrake = jump > .5, boost > .5, slide > .5
            self.moves.append(u)
        self.parked = rs.CarState()  # an other car that is too far off to touch anything needn't be simulated
        self.parked.is_demoed, self.parked.demo_respawn_timer, self.parked.pos = True, 1e9, rs.Vec(0., 0., 3000.)
        self.states = [None] * count
        self.car, self.ball = np.zeros((count, 26), np.float32), np.zeros((count, 9), np.float32)
        self.rest = np.zeros((count, 34), np.float32)  # seconds until each pad is back
        self.touched = np.zeros(count, bool)

    def _touch(self, arena, car, data):
        if car.team == rs.Team.BLUE:
            self.touched[data] = True

    def begin(self, places, cars, balls, rest, since_jump):
        """Moments [k], each in all of its places [k, t]: the bot's car [k, 26], the ball [k, 9] and the pads' seconds [k, 34]."""
        for row, car, ball, pads, since in zip(places.tolist(), cars, balls, rest.tolist(), since_jump.tolist()):
            mine = state(car, since)
            for i in row:
                self.me[i].set_state(mine)
                self.put_ball(i, ball)
                self.put_pads(i, pads, range(34))
        flat = places.ravel()
        self.touched[flat] = False
        self.read(flat.tolist())

    def put_ball(self, i, ball):
        s, b, v = self.arenas[i].ball.get_state(), ball.tolist(), rs.Vec
        s.pos, s.vel, s.ang_vel = v(*b[:3]), v(*b[3:6]), v(*b[6:])
        self.arenas[i].ball.set_state(s)

    def put_pads(self, i, seconds, which):
        for k in which:
            s = rs.BoostPadState()
            s.is_active, s.cooldown = seconds[k] <= 0, max(seconds[k], 0.)
            self.pads[i][k].set_state(s)

    def copy(self, source, target):
        """The bot's car, the ball and the pads of each source in its target."""
        differ = (self.rest[source] != self.rest[target]).any(1)
        for a, b, pads in zip(source.tolist(), target.tolist(), differ.tolist()):
            if a != b:
                self.me[b].set_state(self.states[a])
                self.arenas[b].ball.set_state(self.arenas[a].ball.get_state())
                if pads:
                    seconds = self.rest[a].tolist()
                    self.put_pads(b, seconds, np.flatnonzero(self.rest[a] != self.rest[b]).tolist())
                self.states[b] = self.states[a]
        for values in self.car, self.ball, self.rest:
            values[target] = values[source]

    def place(self, who, others, moment, balls, follow):
        """The other car, and where follow [n] the ball too, as recorded. who [n]: matches, moment [n]: their rows in others [k, 26] and balls [k, 9]."""
        there = others[moment]
        ball = np.where(follow[:, None], balls[moment], self.ball[who])
        away = (np.linalg.norm(there[:, PLACE] - self.car[who][:, PLACE], axis=1) > AWAY) & (np.linalg.norm(there[:, PLACE] - ball[:, :3], axis=1) > AWAY)
        away |= there[:, DEMO] > .5
        near = {k: state(others[k], .3) for k in np.unique(moment[~away]).tolist()}
        for i, k, off, snap in zip(who.tolist(), moment.tolist(), away.tolist(), follow.tolist()):
            self.other[i].set_state(self.parked if off else near[k])
            if snap:
                self.put_ball(i, balls[k])
        self.ball[who] = ball

    def see(self, who, others):
        """What the bot sees [n, 98], as every_play keeps it. others [n, 26]: the other car."""
        def car(c):
            flags = c[:, DOWN:DOWN + 4].copy()
            flags[:, 1] *= 1 - flags[:, 0]
            return Car(c[:, PLACE], c[:, MOVES], c[:, SPIN], c[:, AHEAD], c[:, RIGHT], c[:, UP], c[:, BOOST:BOOST + 1] / 100, flags,
                       c[:, DEMO:DEMO + 1], np.clip(c[:, BACK:BACK + 1] / 3, 0, 1))

        b, clock = self.ball[who], np.zeros((len(who), 7), np.float32)
        clock[:, 2] = 1  # the ball has been hit. The bot doesn't see the others: clock, score and kick-off
        me, other, ball, clock, pads = self.view.build_obs(car(self.car[who]), car(others), Ball(b[:, :3], b[:, 3:6], b[:, 6:]), clock,
                                                           self.rest[who] / self.view.cooldown)
        return np.concatenate([me, other, ball, clock, pads[:, 1::5]], 1)

    def step(self, who, moves):
        """Eight ticks with these moves."""
        self.touched[who] = False
        places = who.tolist()
        for i, move in zip(places, moves.tolist()):
            self.me[i].set_controls(self.moves[move])
            self.arenas[i].step(TICKS)
        self.read(places)

    def read(self, places):
        cars, balls, rest = [], [], []
        for i in places:
            s, b = self.me[i].get_state(), self.arenas[i].ball.get_state()
            self.states[i] = s
            ahead, right, up = s.rot_mat.as_tuple()
            cars.append((*s.pos.as_tuple(), *s.vel.as_tuple(), *s.ang_vel.as_tuple(), *ahead, *right, *up, s.boost, sum(s.wheels_with_contact) >= 3,
                         not s.has_double_jumped and not s.has_flipped and s.air_time_since_jump < rs.RLConst.DOUBLEJUMP_MAX_DELAY, s.is_jumping,
                         s.has_flipped and s.flip_time < rs.RLConst.FLIP_TORQUE_TIME, s.is_demoed, s.demo_respawn_timer, 0.))
            balls.append((*b.pos.as_tuple(), *b.vel.as_tuple(), *b.ang_vel.as_tuple()))
            rest.append([p.get_state().cooldown for p in self.pads[i]])
        self.car[places], self.ball[places], self.rest[places] = cars, balls, rest


class Moments:
    """A shard's best plays in the order they were played, and where practice can begin in them."""

    def __init__(self, folder):
        row, view, plans, self.inputs = (np.load(folder / f"{name}.npy", mmap_mode="r") for name in ("row", "perspective", "plans", "inputs"))
        games = [r["start"] for r in json.loads((folder / "manifest.json").read_text())["replays"]]
        self.order = np.lexsort((row, view))
        row, view, plans = row[self.order], view[self.order], plans[self.order]
        game, n = np.searchsorted(games, row, side="right"), len(row)
        new = np.r_[True, (np.diff(row) != 1) | (np.diff(view) != 0) | (np.diff(game) != 0)]
        self.end = np.r_[np.flatnonzero(new)[1:], n][np.cumsum(new) - 1]  # after the last row of each one's stretch
        self.tank, self.left = plans[:, 0], plans[:, 1]  # the full tank that the player is on the way to, and rows until they touch the ball
        some = np.flatnonzero((self.left >= SOON[0]) & (self.left <= SOON[1]) & (self.end - np.arange(n) > 2 * PICK))
        flags = self.rows(some)
        self.starts = some[(flags[:, JUMPING] < .5) & (flags[:, FLIPPING] < .5)]  # how long a jump has lasted isn't in a row
        if not len(self.starts):
            raise ValueError(f"{folder} has no play in which practice could begin")
        hit = np.where(self.left == 0, np.arange(n), -1)
        self.touch = np.maximum.accumulate(hit)  # the last row up to each one in which the player touched the ball, -1 for none

    def rows(self, which):
        """What the player saw in these rows [n, 98]."""
        at = self.order[which]
        sort = np.argsort(at)
        out = np.empty((len(at), self.inputs.shape[1]), np.float32)
        out[sort] = self.inputs[at[sort]]
        return out


def misfit(place, wanted, speed, along, across):
    """How far places are from the wanted ones, less strict along the way that it moves: a row may be a few ticks early or late."""
    gap = place - wanted
    way = speed / np.maximum(np.linalg.norm(speed, axis=1, keepdims=True), 1)
    ahead = (gap * way).sum(1)
    return np.sqrt((ahead / along) ** 2 + ((gap * gap).sum(1) - ahead * ahead).clip(0) / across ** 2)


class Practice:
    """MOMENTS moments side by side, each TRIES times. ask(inputs [n, 98], tanks [n], draws) gives the bot's moves [n * draws]."""

    def __init__(self, moments, field, ask, seed):
        self.moments, self.field, self.ask, self.rng = moments, field, ask, np.random.default_rng(seed)
        self.count = len(field.arenas) // TRIES
        self.places = np.arange(self.count * TRIES).reshape(-1, TRIES)
        self.now, self.begun = np.zeros(self.count, np.int64), np.zeros(self.count, np.int64)
        self.over = np.ones(self.count, bool)  # these moments are finished
        self.since = np.full(self.count * TRIES, NEVER)  # rows since a try touched the ball, NEVER: its ball follows the recording
        self.deck = np.empty(0, np.int64)
        self.ended = dict.fromkeys(("to the end", "too far", "ball elsewhere", "stretch over"), 0)

    def begin(self):
        """New moments in the place of the finished ones."""
        m = self.moments
        short = ~self.over & (self.now + PICK >= m.end[np.minimum(self.now, len(m.end) - 1)])
        self.ended["stretch over"] += int(short.sum())
        new = np.flatnonzero(self.over | short)
        if not len(new):
            return
        while len(self.deck) < len(new):
            self.deck = np.r_[self.deck, self.rng.permutation(m.starts)]
        rows, self.deck = self.deck[:len(new)], self.deck[len(new):]
        x = m.rows(rows)
        cars, balls = bodies(x)
        self.field.begin(self.places[new], cars[:, 0], balls, x[:, 64:] * self.field.view.cooldown, self.rng.uniform(.2, .8, len(new)))
        self.now[new], self.begun[new], self.over[new] = rows, rows, False
        self.since[self.places[new]] = NEVER

    def apart(self, cars, wanted):
        """How far cars [n, 26] are from where the player was, in place, speed, direction and boost. 1 is about 80 units to the side."""
        return (misfit(cars[:, PLACE], wanted[:, PLACE], wanted[:, MOVES], 200, 80) + np.linalg.norm(cars[:, MOVES] - wanted[:, MOVES], axis=1) / 250
                + 2 * np.linalg.norm(cars[:, AHEAD] - wanted[:, AHEAD], axis=1) + 2 * np.linalg.norm(cars[:, UP] - wanted[:, UP], axis=1)
                + np.abs(cars[:, BOOST] - wanted[:, BOOST]) / 50)

    def go(self):
        """PICK rows for every try, of which the best of each moment stays. Returns what it saw [n, 98], pressed [n] and was told of tanks [n]."""
        self.begin()
        field, m, n = self.field, self.moments, self.places.size
        moment = np.repeat(np.arange(self.count), TRIES)
        seen, pressed = np.zeros((PICK, n, 98), np.float32), np.zeros((PICK, n), np.int64)
        apart, off = np.zeros((PICK, n)), np.zeros(n, bool)
        played = [bodies(m.rows(self.now + k)) for k in range(PICK + 1)]
        for k in range(PICK):
            row, (cars, balls), (cars_after, balls_after) = self.now + k, played[k], played[k + 1]
            last = m.touch[row - 1]
            ago = np.where((row > self.begun) & (last >= self.begun), row - last, NEVER)[moment]  # rows since the player touched the ball
            waits = (ago < 4) & (self.since > ago + 3)  # the player has just touched it, this try may still
            fresh = self.since < 4  # it goes where this try has sent it
            missed = (ago == 4) & (self.since >= NEVER)
            judged = (~fresh & (self.since < NEVER)) | missed  # by now the ball has to go where the player's did
            wrong = judged & ((np.linalg.norm(field.ball[:, :3] - balls[moment, :3], axis=1) > BALL)
                              | (np.linalg.norm(field.ball[:, 3:6] - balls[moment, 3:6], axis=1) > SPEED))
            off |= wrong | (field.car[:, DEMO] > .5)
            self.since[judged & ~wrong] = NEVER
            who = np.flatnonzero(~off)
            if not len(who):
                break
            field.place(who, cars[:, 1], moment[who], balls, ~(waits | fresh)[who])
            alike = k == 0  # every try of a moment begins in the same place
            asked = who[np.r_[True, np.diff(moment[who]) != 0]] if alike else who
            seen[k, asked] = field.see(asked, cars[moment[asked], 1])
            drawn = self.ask(seen[k, asked], m.tank[row[moment[asked]]], TRIES if alike else 1)
            if alike:
                seen[k] = seen[k, asked[np.searchsorted(moment[asked], moment).clip(max=len(asked) - 1)]]
                drawn = drawn.reshape(-1, TRIES)[np.searchsorted(moment[asked], moment[who]), who % TRIES]
            pressed[k, who] = drawn
            field.step(who, drawn)
            self.since = np.where(field.touched, 0, np.minimum(self.since + 1, NEVER))
            gap = self.apart(field.car, cars_after[moment, 0])
            tells = (self.since < 4) | waits | (m.left[row] == 0)[moment]  # now the ball says something about a try
            gap += tells * np.minimum(misfit(field.ball[:, :3], balls_after[moment, :3], balls_after[moment, 3:6], 200, 120)
                                      + np.linalg.norm(field.ball[:, 3:6] - balls_after[moment, 3:6], axis=1) / 400, 6)
            apart[k] = gap
        score = np.where(off, np.inf, (apart.mean(0) + apart[-1]) / 2).reshape(-1, TRIES)
        best = self.places[np.arange(self.count), score.argmin(1)]
        lost, far = ~np.isfinite(score.min(1)), score.min(1) > TOO_FAR
        keep = best[~far]
        rows = (self.now + np.arange(PICK)[:, None])[:, ~far]
        self.now += PICK
        done = ~far & (self.now - self.begun >= LONGEST)
        self.over = far | done
        for why, which in ("ball elsewhere", lost), ("too far", far & ~lost), ("to the end", done):
            self.ended[why] += int(which.sum())
        on = np.flatnonzero(~self.over)
        source, target = np.repeat(best[on], TRIES), self.places[on].ravel()
        self.since[target] = self.since[source]
        field.copy(source, target)
        return seen[:, keep].reshape(-1, 98), pressed[:, keep].ravel(), m.tank[rows.ravel()]


def room_for(room, count):
    """A process's shared memory: what the bot sees, the tanks it is told of, and its moves."""
    return (np.ndarray((count, 98), np.float32, room.buf), np.ndarray(count, np.int64, room.buf, count * 392), np.ndarray(count, np.int64, room.buf, count * 400))


def play(folder, rows, seed, field, ask):
    """A process's part of the work: so many rows of practice from one shard, and how its moments ended."""
    practice, kept, count = Practice(Moments(folder), field, ask, seed), [], 0
    while count < rows:
        kept.append(practice.go())
        count += len(kept[-1][1])
    return *(np.concatenate(v)[:rows] for v in zip(*kept)), practice.ended


def work(pipe, name, moments, play):
    """A process. It gets parts of the work for play(), asks for the bot's moves, and sends what comes of it."""
    room = SharedMemory(name)
    inputs, tanks, moves = room_for(room, moments * TRIES)
    field = Field(moments * TRIES, L.load_action_table())

    def ask(seen, told, draws):
        inputs[:len(seen)], tanks[:len(seen)] = seen, told
        pipe.send(("moves", len(seen), draws))
        pipe.recv()
        return moves[:len(seen) * draws].copy()

    try:
        while True:
            pipe.send(("done", *play(*pipe.recv(), field, ask)))
    except (EOFError, OSError):  # the program was stopped
        return
    except Exception:
        pipe.send(("failed", traceback.format_exc()))


class Driver:
    """The bot, which draws the moves of all processes on the graphics card."""

    def __init__(self, checkpoint, device, seed):
        import torch
        from model.light import network_of

        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["average"]
        self.model = network_of(weights).to(device).eval()
        self.model.load_state_dict(weights)
        self.device, self.luck = device, torch.Generator(device).manual_seed(seed)

    def told(self, inputs, tanks):
        """All 234 inputs, with what it is told of the full tank that the player was on the way to."""
        import torch
        from every_play import tell, unfold

        tank = torch.from_numpy(tanks).to(self.device)
        return tell(unfold(torch.from_numpy(inputs).to(self.device)), tank, torch.full_like(tank, -1), air=False)

    def __call__(self, inputs, tanks, draws):
        """inputs [n, 98], tanks [n] and how often to draw [n]: the moves of the first row, then those of the second, ..."""
        import torch
        from loader import OBJ_LENGTHS

        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=str(self.device).startswith("cuda")):
            odds = (self.model(*self.told(inputs, tanks).split(OBJ_LENGTHS, 1)).float() / HEAT).softmax(1)
        odds = odds.repeat_interleave(torch.from_numpy(draws).to(self.device), 0)
        return torch.multinomial(odds, 1, generator=self.luck)[:, 0].cpu().numpy()


class Helper:
    """One of the processes, and the part of the work that it is at."""

    def __init__(self, moments, play):
        context = multiprocessing.get_context("spawn")
        self.room = SharedMemory(create=True, size=moments * TRIES * 408)
        self.inputs, self.tanks, self.moves = room_for(self.room, moments * TRIES)
        self.pipe, there = context.Pipe()
        self.process = context.Process(target=work, args=(there, self.room.name, moments, play), daemon=True)
        main = sys.modules["__main__"].__dict__
        file = main.pop("__file__", None)  # or each process would load all that the running program does, PyTorch too
        try:
            self.process.start()
        finally:
            if file is not None:
                main["__file__"] = file
        there.close()
        self.part = None

    def go(self, part):
        self.part = part
        self.pipe.send(part)

    def close(self):
        self.process.terminate()
        self.process.join()
        self.pipe.close()
        self.inputs = self.tanks = self.moves = None
        self.room.close()
        self.room.unlink()


def together(driver, play, todo, workers, moments):
    """What play() gives for each of these parts, as soon as a process has done it. The driver draws the moves for all of them."""
    todo, team = list(todo), {}
    try:
        for _ in range(min(workers, len(todo))):
            helper = Helper(moments, play)
            team[helper.pipe] = helper
            helper.go(todo.pop(0))
        while team:
            asked = []
            ready = wait([*team, *(helper.process.sentinel for helper in team.values())])
            for pipe, helper in list(team.items()):
                if pipe not in ready and helper.process.sentinel not in ready:
                    continue
                try:
                    if pipe not in ready and not pipe.poll():  # on Windows the pipe of a process that died early stays open
                        raise EOFError
                    kind, *about = pipe.recv()
                except (EOFError, ConnectionResetError):
                    todo.append(helper.part)
                    team.pop(pipe).close()
                    print("  One process was ended from outside, most likely for want of memory. The others do its part.", flush=True)
                    if not team:
                        raise RuntimeError("all processes were ended from outside, most likely for want of memory") from None
                    continue
                if kind == "failed":
                    raise RuntimeError(f"a process failed\n{about[0]}")
                if kind == "moves":
                    asked.append((helper, *about))
                    continue
                if todo:
                    helper.go(todo.pop(0))
                else:
                    team.pop(pipe).close()
                yield about
            if asked:
                drawn = driver(np.concatenate([h.inputs[:n] for h, n, _ in asked]), np.concatenate([h.tanks[:n] for h, n, _ in asked]),
                               np.concatenate([np.full(n, draws) for _, n, draws in asked]))
                for helper, n, draws in asked:
                    helper.moves[:n * draws], drawn = drawn[:n * draws], drawn[n * draws:]
                    helper.pipe.send(None)
    finally:
        for helper in team.values():
            helper.close()


def lessons(checkpoint, folders, rows, device="cuda", workers=4, seed=67, moments=MOMENTS):
    """The bot of this checkpoint drives moments from these prepared shards.
    Returns so many rows to learn from: what it saw [n, 98], as every_play keeps it and with its tank told, and its moves [n]."""
    from every_play import KEPT

    count = -(-rows // PART)
    order = np.random.default_rng(seed).permutation(len(folders))
    todo = [(folders[order[k % len(order)]], min(PART, rows - k * PART), [seed, k]) for k in range(count)]
    driver, start, seen, moves, ended = Driver(checkpoint, device, seed), time.monotonic(), [], [], {}
    for x, move, tank, ends in together(driver, play, todo, workers, moments):
        seen.append(driver.told(x, tank)[:, KEPT].cpu().numpy().astype(np.float16))
        moves.append(move.astype(np.int16))
        for why, times in ends.items():
            ended[why] = ended.get(why, 0) + times
        if len(moves) % 5 == 0 or len(moves) == count:
            done, took = sum(map(len, moves)), time.monotonic() - start
            print(f"  {done:,} of {rows:,} rows, {done / took:,.0f} a second | how the moments ended: "
                  + ", ".join(f"{why} {times / max(sum(ended.values()), 1):.0%}" for why, times in ended.items()), flush=True)
    return np.concatenate(seen), np.concatenate(moves)
