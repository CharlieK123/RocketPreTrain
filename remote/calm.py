"""Calmer play from the same move odds. No retraining: it only changes how a move is picked.

A bot that copies people spreads its odds over many moves, because people differ. Drawing one
move at random every decision then makes the wheel shake and the jumps come at odd moments.
Here the wheel, throttle and air axes are the average of the odds, boost and slide are drawn
with sharpened odds at the bot's own overall rate, and a jump or dodge is pressed once its
odds have added up over a few decisions, so it comes when the bot was most sure of it.

    python calm.py checkpoint_v4_orientfix_1.pt nexto_exact/epoch_001.pt --games 64
"""
import numpy as np

CONTACT, HAS_FLIP, JUMPING = 16, 17, 18  # of the 234 inputs
BALL = slice(48, 54)  # ball position and speed relative to the car
HIT = 59  # the ball has been hit since the kick-off
HEIGHT, UP = 2, 14  # own height, and how upright the car stands
FLICK = 19  # decisions in which a jump out of a carry may still turn into a flip


class Calm:
    """Turns one bot's move odds into controls. Keeps a little memory per game, so use one per bot."""

    def __init__(self, table, fire=.7, keep=.8, power=2., seed=0):
        """fire: summed odds at which a jump or dodge is pressed. keep: share of the sum carried to the
        next decision. power: how much boost and slide odds are sharpened."""
        self.table = np.asarray(table, np.float32)
        self.jumps = self.table[:, 5] > .5
        self.flips = self.jumps & (np.abs(self.table[:, 2:5]).max(1) > .45)
        self.fire, self.keep, self.power = fire, keep, power
        self.rng, self.rate, self.sum = np.random.default_rng(seed), {}, None

    def button(self, odds, name):
        """Drawn with sharpened odds, rescaled so that the button is used as often as the bot asks for."""
        sharp = odds ** self.power
        a, b = self.rate.get(name, (0., 0.))
        self.rate[name] = a, b = a + odds.mean(), b + sharp.mean()
        return self.rng.random(len(odds)) < np.clip(sharp * a / max(b, 1e-9), 0, .98)

    def __call__(self, odds, contact, has_flip, jumping, restart, own=None, carry=None):
        """odds [n, moves], the car's flags [n] and whether each game has just restarted. Returns controls [n, 8].

        own: the bot's odds before they were sharpened. When given, boost, slide and jump keep the rate
        these ask for, and only the wheel, throttle, air stick and the way of a dodge are sharper.
        carry: where the ball lies on the car, see carrying(). People flick from there at moments that vary,
        so no single decision has high odds of a jump and the usual rule hardly ever presses it. When given,
        the bot's own odds add up over the whole carry instead, and after the jump those of a flip.
        """
        n, table, jumps, flips = len(odds), self.table, self.jumps, self.flips
        odds = np.asarray(odds, np.float64)
        own = odds if own is None else np.asarray(own, np.float64)
        if self.sum is None or self.sum.shape[1] != n:
            self.sum, self.held, self.queued, self.way = np.zeros((2, n)), np.zeros(n, bool), np.zeros(n, bool), np.zeros((n, 3))
            self.flick, self.left, self.carried = np.zeros(n), np.zeros(n, int), np.zeros(n, bool)
        self.sum[:, restart], self.held[restart] = 0, False
        self.queued[restart | contact] = False

        # Everything but the jump button: the average over the moves that fit the buttons drawn.
        calm = odds * ~jumps
        calm /= np.maximum(calm.sum(1, keepdims=True), 1e-9)
        u = np.zeros((n, 8), np.float32)
        rate = own * ~jumps
        rate /= np.maximum(rate.sum(1, keepdims=True), 1e-9)
        u[:, 6] = self.button(rate[:, table[:, 6] > .5].sum(1), "boost")
        u[:, 7] = self.button(rate[:, table[:, 7] > .5].sum(1), "slide") & contact
        same_slide = (table[None, :, 7] > .5) == (u[:, 7:] > .5)
        w = calm * ((table[None, :, 6] > .5) == (u[:, 6:7] > .5)) * np.where(same_slide, 1, 1e-3)
        u[:, :5] = w / np.maximum(w.sum(1, keepdims=True), 1e-12) @ table[:, :5]
        u[u[:, 6] > .5, 0] = 1

        # Jump and dodge: press when the odds have added up.
        press = own[:, jumps].sum(1)
        may = np.stack([contact, has_flip & ~contact & ~jumping])
        self.sum = (self.sum * self.keep - np.log(np.clip(1 - press, .01, 1))) * may
        take_off, dodge = self.sum >= self.fire
        self.sum[:, take_off | dodge] = 0
        flick = np.zeros(n, bool)  # in the air after a jump out of a carry
        if carry is not None:
            self.left = np.where(restart | contact, 0, np.maximum(self.left - 1, 0))
            carry, flick = carry & contact, (self.left > 0) & has_flip & ~contact
            self.flick[restart | (carry != self.carried)] = 0
            chance = np.where(contact, own[:, jumps].sum(1), own[:, flips].sum(1))
            self.flick = np.where(carry | flick, self.flick - np.log(np.clip(1 - chance, .01, 1)), 0)
            now = self.flick >= self.fire
            take_off, dodge = np.where(carry, now, take_off), np.where(flick, now, dodge)
            self.flick[now], self.left[carry & now], self.sum[:, carry | flick] = 0, FLICK, 0
            self.carried = carry
        pick = (np.log(odds[:, jumps] + 1e-12) + self.rng.gumbel(size=(n, jumps.sum()))).argmax(1)
        way = table[jumps][pick, 2:5].astype(np.float64)
        if (flick & dodge).any():
            sure = np.log(odds[flick & dodge][:, flips] + 1e-12)
            way[flick & dodge] = table[flips][(sure + self.rng.gumbel(size=sure.shape)).argmax(1), 2:5]
        air = has_flip & ~contact
        luck = self.rng.random((2, n))
        early = (luck[0] < press) & air & jumping & (np.abs(way).max(1) > .45) & ~self.held & ~flick
        hold = (luck[1] < np.where(flick, own[:, jumps & ~flips].sum(1), press)) & jumping & self.held
        due = self.queued & air
        way[due] = self.way[due]
        dodge = dodge | early | due
        wait = dodge & self.held  # the button must come up before it can be pressed again
        self.queued, self.way = wait.copy(), way
        dodge, hold = dodge & ~wait, hold & ~wait
        u[:, 5] = take_off | dodge | hold
        u[dodge, 2:5] = way[dodge]
        u[dodge & (np.abs(way[:, [0, 2]]).max(1) > .45), 3] = 0
        self.held = u[:, 5] > .5
        return u


def restarted(obs):
    """A kick-off is about to start: own car and ball both still, ball in the middle."""
    still = (np.abs(obs[:, 3:6]).max(1) < 1e-3) & (np.abs(obs[:, 51:54]).max(1) < 1e-3)
    return still & (np.abs(obs[:, 0]) < .55) & (np.abs(obs[:, 1]) > .3)


def carrying(obs):
    """The ball lies on the roof: car flat on the floor, ball right above it and moving along with it."""
    ball, speed = obs[:, BALL][:, :3] * 5120, (obs[:, BALL][:, 3:] ** 2).sum(1) ** .5 * 2300  # obs may also be a tensor
    flat = (obs[:, CONTACT] > .5) & (obs[:, HEIGHT] * 2044 < 40) & (obs[:, UP] > .95)
    return flat & (ball[:, 2] > 100) & (ball[:, 2] < 210) & ((ball[:, :2] ** 2).sum(1) ** .5 < 150) & (speed < 500)


def pushing(obs):
    """The ball rolls along the floor right in front of the car, about as fast as the car."""
    ahead, up, ball = obs[:, 9:12], obs[:, 12:15], obs[:, 48:51] * 5120
    height = obs[:, HEIGHT] * 2044 + ahead[:, 2] * ball[:, 0] + np.cross(up, ahead)[:, 2] * ball[:, 1] + up[:, 2] * ball[:, 2]
    return ((obs[:, CONTACT] > .5) & (obs[:, UP] > .99) & (np.abs(ball[:, 1]) < 80) & (ball[:, 0] > 90) & (ball[:, 0] < 240) & (height < 110)
            & (np.linalg.norm(obs[:, 51:54], axis=1) * 2300 < 200) & (np.linalg.norm(obs[:, 3:6], axis=1) * 2300 > 500))


def running_up(obs):
    """On the way to a kick-off ball: nobody has hit it yet and it is more than 1,000 uu away."""
    return (obs[:, HIT] < .5) & (np.linalg.norm(obs[:, BALL][:, :3], axis=1) * 5120 > 1000)


def main():
    import argparse
    import time
    from pathlib import Path

    import torch

    import compare_bots
    from nexto_bc import DIMS

    class CalmBot(compare_bots.Bot):
        def __init__(self, path, device):
            super().__init__(path, device)
            self.calm = Calm(self.table)

        @torch.inference_mode()
        def act(self, obs):
            odds = self.model(*torch.from_numpy(obs).to(self.device).split(DIMS, -1)).float().softmax(-1).cpu().numpy()
            return self.calm(odds, obs[:, CONTACT] > .5, obs[:, HAS_FLIP] > .5, obs[:, JUMPING] > .5, restarted(obs))

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("bot")
    p.add_argument("other")
    p.add_argument("--games", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = p.parse_args()
    names = [f"{Path(x).stem[-9:]} {how}" for x in (a.bot, a.other) for how in ("drawn", "calm")]
    make = [lambda: compare_bots.Bot(a.bot, a.device), lambda: CalmBot(a.bot, a.device),
            lambda: compare_bots.Bot(a.other, a.device), lambda: CalmBot(a.other, a.device)]
    for i, j in ((0, 1), (2, 1), (2, 0), (3, 1)):
        start = time.monotonic()
        goals, stats = compare_bots.play(make[i](), make[j](), a.games)
        compare_bots.report([names[i], names[j]], goals, stats)
        print(f"{time.monotonic() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
