"""When a bot goes for a full boost tank: learned from its own shards, and drawn by the odds instead of by rules.

errand.py's small network learned from public games, and in play thresholds set by hand say when a trip begins and when it
ends. Here the same network learns from the plays that the bot itself learns from. Whether the bot goes, and to which of
the six tanks, is drawn from the odds that a person would, as the bot's own moves are. A trip has to last, so the luck of
the draw is kept until the tank is full, the next kick-off, or for 3 seconds on average.

    net = learn(Trips(folders), Trips([unseen]), device)     # a minute on a graphics card
    tanks = Tanks(net, seed)                                 # one per bot and match
    obs = every_play.tell(obs, tanks(obs, restarted), ...)   # each decision
"""
import math

import numpy as np
import torch
import torch.nn.functional as F

import errand
from bc_loader import IS_BIG, PAD_XY, load_action_table
from every_play import Plays, unfold
from loader import OBJ_LENGTHS
from model.mirror import Mirror

BIG = np.flatnonzero(IS_BIG)
HIT = 59  # input: the ball has been hit since the kick-off
STEPS, BATCH, RATE = 5000, 1024, 1e-3
SHARPEN = 2  # the odds are squared before the draw, as for the bot's moves


class Trips(Plays):
    """Batches of the best plays: rows [n, 234], and the number of the pad with the tank that the person picks up within 3 seconds, -1 for none."""

    def __init__(self, folders, device="cuda"):
        super().__init__(folders, best=True, size=BATCH, device=device)

    def batch(self, inputs, moves, odds, tank, span, good):
        return unfold(inputs.float()), tank.long()


def number(device="cpu"):
    """From a pad's number + 1 to what the network says: 0 for no trip, 1 to 6 for the tanks."""
    out = torch.zeros(len(IS_BIG) + 1, dtype=torch.long, device=device)
    out[torch.as_tensor(BIG, device=device) + 1] = torch.arange(1, len(BIG) + 1, device=device)
    return out


@torch.inference_mode()
def foresight(net, rows):
    """How well a network knows people's trips: its loss, and how often it finds a trip likelier for a row of one than for another row."""
    loss, go, yes = 0, [], []
    say = number(rows[0][0].device)
    for x, tank in rows:
        odds, y = net(x).log_softmax(1), say[tank + 1]
        loss += float(F.nll_loss(odds, y, reduction="sum"))
        go.append(-odds[:, 0])
        yes.append(y > 0)
    go, yes = torch.cat(go), torch.cat(yes)
    rank, trips = go.argsort().argsort().double(), int(yes.sum())
    return loss / len(yes), float((rank[yes].mean() - (trips - 1) / 2) / max(len(yes) - trips, 1))


def learn(plays, unseen, device, steps=STEPS):
    """The small network, trained on Trips, half of them in the mirror. unseen: Trips of a shard that it doesn't learn from."""
    torch.manual_seed(67)
    net, mirror, say = errand.ErrandNet().to(device), Mirror(load_action_table(), PAD_XY, device), number(device)

    def rows():
        epoch = 0
        while True:
            yield from plays(epoch)
            epoch += 1

    source, some = rows(), []
    while sum(map(len, some)) < 50 * BATCH:
        some.append(next(source)[0])
    seen = net.features(torch.cat(some))
    net.mu.copy_(seen.mean(0))
    net.sd.copy_(seen.std(0).clamp_min(1e-2))
    optim = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=1e-2)
    for step in range(steps):
        x, tank = next(source)
        turned = torch.rand(len(x), device=device) < .5
        x = torch.where(turned[:, None], torch.cat(mirror.image(x.split(OBJ_LENGTHS, 1)), 1), x)
        tank = torch.where(turned & (tank >= 0), mirror.pad[tank.clamp_min(0)], tank)
        for group in optim.param_groups:
            group["lr"] = RATE * min(1, (step + 1) / 300) * (.02 + .49 * (1 + math.cos(math.pi * step / steps)))
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=x.is_cuda):  # not every processor can do it
            odds = net(x)
        loss = F.cross_entropy(odds.float(), say[tank + 1])
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.)
        optim.step()
    net.eval()
    check = [batch for batch, _ in zip(unseen(0), range(40))]
    for name, one in ("learned from these shards", net), ("learned from public games", errand.ErrandNet.load().to(device)):
        loss, apart = foresight(one, check)
        print(f"  {name}: loss {loss:.3f} in games it hasn't seen, tells a trip from no trip {apart:.1%} of the time (chance 50%)", flush=True)
    if not math.isfinite(foresight(net, check)[0]):
        raise RuntimeError("The network for full tanks didn't learn")
    return net


class Tanks:
    """Draws in play which full tank the bot is on the way to. Remembers the luck of each game, so use one per bot and match."""

    def __init__(self, net, seed, device="cpu"):
        self.net, self.rng, self.device, self.luck = net.to(device), np.random.default_rng(seed), device, None

    @torch.inference_mode()
    def __call__(self, obs, restarted):
        """obs [n, 234] as an array, restarted [n]: a kick-off is about to start. Returns pad numbers [n], -1 = none."""
        odds = self.net(torch.from_numpy(obs).to(self.device)).log_softmax(1).cpu().numpy()
        luck = self.rng.gumbel(size=odds.shape)
        if self.luck is None or len(self.luck) != len(obs):
            self.luck = luck
        new = (self.rng.random(len(obs)) < 1 / errand.AHEAD) | restarted | (obs[:, errand.BOOST] > .97)
        self.luck[new] = luck[new]
        choice = (SHARPEN * odds + self.luck).argmax(1)
        # Until the kick-off ball is hit, the bot hasn't been told of any trip in training either.
        return np.where((choice > 0) & (obs[:, HIT] > .5), BIG[choice - 1], -1)
