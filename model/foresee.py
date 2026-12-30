"""A bot that also foresees: next to its move it predicts what it will think of the moment a little later.

La-JEPA (arXiv 2611.08156) and JEPA Policy (arXiv 2609.09630) copy robot drivers better when the shared network has to
predict the features of future camera pictures too, in training only. Here the pictures are the five entities. After the
last block each entity has a token, and from the five tokens of now a small extra block predicts the five tokens of 1 to 15
decisions later, told what both players press until then. What it should have predicted comes from the network itself (a slow copy of it, or how it saw that moment
in play) and gets no gradient, so it can't make its own homework easier. In play the extra block isn't used at all.

    agent = Agent(width=256, blocks=8, foresee="latents")   # "inputs": it predicts the plain numbers of later rows instead. "dit": a diffusion transformer
    tokens = agent.tokens(x)                                # x [n, 234]
    agent.moves(tokens), agent.worth(agent.seen(x, tokens)) # log odds of the 279 moves, and the critic's value for PPO
    agent.ahead.loss(tokens, k, pressed, agent.ahead.target(later, x_later), known)
"""
import copy
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from main import Model
from model.modules import MLP, Block, MultiHeadAttPool, ffn_of

DIMS = 26, 22, 9, 7, 170
AHEAD = 1, 2, 4, 8, 15  # decisions, 67 ms each. An agent can have others
WAVES = 64  # numbers that say how much noise there is
HIDDEN = 6, 7, 8, 57, 58, 60, 61, 62, 63  # its own turning, clock, score and kick-off, as in every_play.tell without plans
RETURN = 1.1  # a goal is worth 1 or -1, so no return lies outside
KINDS = "", "latents", "inputs", "dit", "dit-plain"  # the last two foresee latents too, with a diffusion transformer, and the same one without noise (Dit)


def middles(classes, device=None):
    edges = torch.linspace(-RETURN, RETURN, classes + 1, device=device)
    return (edges[1:] + edges[:-1]) / 2


def as_classes(returns, classes):
    """Each return as a bell curve over the ranges, three quarters of a range wide [n, classes]."""
    edges = torch.linspace(-RETURN, RETURN, classes + 1, device=returns.device)
    below = torch.special.ndtr((edges - returns.float().clamp(-RETURN, RETURN)[:, None]) / (.75 * 2 * RETURN / classes))
    odds = below[:, 1:] - below[:, :-1]
    return odds / odds.sum(1, keepdim=True)


def hide(x):
    x = x.clone()
    x[:, HIDDEN] = 0
    return x


class Ahead(nn.Module):
    """The part that is only there in training."""

    def __init__(self, width, kind, told=True, times=AHEAD):
        """told: whether it hears what both players press between now and then. Then what is left to foresee is mostly physics. Without it
        the best it can do is the mean of all that might happen."""
        super().__init__()
        self.kind, self.times = kind, tuple(times)
        if list(times) != sorted(set(times)):
            raise ValueError("the times go up")
        self.presses = nn.ModuleList(nn.Linear(8 * times[-1], width) for _ in range(2)) if told else None
        self.when = nn.Embedding(len(times), width)
        self.block = Block(width, width // 64, 4 * width, ffn="own")
        self.norm = nn.LayerNorm(width)
        # Of a pad only the time until it's back is news, where it lies follows from the car.
        self.sizes = [width] * 5 if kind == "latents" else [26, 22, 9, 7, 34]
        self.out = nn.ModuleList(nn.Linear(width, size) for size in self.sizes)

    def forward(self, tokens, k, pressed):
        """k [n]: which of the times. pressed [n, 2, times[-1], 8]: the controls of the own and the other car in every decision until
        then, zeros after it."""
        x = tokens + self.when(k)[:, None]
        if self.presses:
            own, other = (layer(p.flatten(1)) for layer, p in zip(self.presses, pressed.unbind(1)))
            x = x + F.pad(torch.stack([own, other], 1), (0, 0, 0, 3))
        x = self.norm(self.block(x))
        return [layer(x[:, i]) for i, layer in enumerate(self.out)]

    def target(self, tokens, rows):
        """What a later moment looks like: its tokens [n, 5, width], or its inputs with mean 0 and spread 1 (rows [n, 234] of them)."""
        if self.kind == "latents":
            return F.layer_norm(tokens.detach().float(), tokens.shape[-1:]).unbind(1)
        *rest, pads = rows.detach().split(DIMS, 1)
        return *rest, pads[:, 1::5]

    def loss(self, tokens, k, pressed, target, known):
        """The mean squared error, each entity counting the same. known [n]: whether that later moment is there."""
        share = known.float() / known.sum().clamp_min(1)
        return sum(((guess.float() - true) ** 2).mean(1) @ share for guess, true in zip(self(tokens, k, pressed), target)) / len(self.sizes)


class DitBlock(nn.Module):
    """A block of a diffusion transformer (Peebles and Xie, 2023). The five tokens of the future look at each other and at the five of now, which
    stay as they are. How much noise there is and how far ahead it looks shift and scale what goes into both halves and what comes out (adaLN-zero)."""

    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        self.ask, self.answer, self.now, self.out = nn.Linear(width, width), nn.Linear(width, 2 * width), nn.Linear(width, 2 * width), nn.Linear(width, width)
        self.fwd = ffn_of("own", width, 4 * width)
        self.steer = nn.Linear(width, 6 * width)
        nn.init.zeros_(self.steer.weight)
        nn.init.zeros_(self.steer.bias)

    def forward(self, x, now, how):
        shift, scale, gate, shift2, scale2, gate2 = self.steer(how)[:, None].chunk(6, -1)
        z = self.norm(x) * (1 + scale) + shift
        keys, values = torch.cat((self.answer(z), self.now(now)), 1).chunk(2, -1)
        split = [part.unflatten(-1, (self.heads, -1)).transpose(1, 2) for part in (self.ask(z), keys, values)]
        x = x + gate * self.out(F.scaled_dot_product_attention(*split).transpose(1, 2).flatten(2))
        return x + gate2 * self.fwd(self.norm(x) * (1 + scale2) + shift2)


class Dit(Ahead):
    """The predictor as a diffusion transformer, like the World DiT of La-JEPA.

    Ahead has one answer for a moment, so when the other player may come or stay, the best it can do is the mean of both, which never happens.
    This one learns to turn noise into the later tokens, step by step, and other noise may become another future (imagine). In training it gets the later
    tokens x mixed with noise, z = level * x + (1 - level) * noise, and has to say what x was. That's the flow matching of the paper with the network
    naming x instead of the direction x - noise, which works better for tokens with few directions of their own (JiT, arXiv 2511.13720), and its
    error counts as the error of that direction. The levels are mostly noisy, else z gives the answer away and nothing is learned about now.

    noisy: without it the level is always 0 and there is no noise either. So it's the same network, with one answer like Ahead."""
    LEVEL = -.8, .8  # mean and spread of the level's log odds, from JiT

    def __init__(self, width, told, times, noisy=True, blocks=2):
        super().__init__(width, "latents", told, times)
        self.noisy, heads = noisy, width // 64
        self.block = nn.ModuleList(DitBlock(width, heads) for _ in range(blocks))
        self.before = nn.LayerNorm(width)
        self.own, self.into = nn.Linear(width, width), nn.Linear(width, width) if noisy else None
        self.level = MLP(WAVES, width, width) if noisy else None
        self.last = nn.Linear(width, 2 * width)
        self.norm = nn.LayerNorm(width, eps=1e-6, elementwise_affine=False)
        for layer in self.last, *self.out:
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, tokens, k, pressed, noised=None, level=None):
        """noised [n, 5, width], level [n]: only if it's noisy."""
        now = self.before(tokens)
        how, x = self.when(k), self.own(now)
        if self.presses:
            how = how + sum(layer(p.flatten(1)) for layer, p in zip(self.presses, pressed.unbind(1)))
        if self.noisy:
            angle = 1000 * level[:, None] * torch.exp(-math.log(10_000) * torch.arange(WAVES // 2, device=level.device) / (WAVES // 2))
            how, x = how + self.level(torch.cat((angle.cos(), angle.sin()), 1)), x + self.into(noised)
        how = F.silu(how)
        for block in self.block:
            x = block(x, now, how)
        shift, scale = self.last(how)[:, None].chunk(2, -1)
        x = self.norm(x) * (1 + scale) + shift
        return [layer(x[:, i]) for i, layer in enumerate(self.out)]

    def loss(self, tokens, k, pressed, target, known):
        if not self.noisy:
            return super().loss(tokens, k, pressed, target, known)
        x, share = torch.stack(target, 1), known.float() / known.sum().clamp_min(1)
        level = torch.sigmoid(self.LEVEL[0] + self.LEVEL[1] * torch.randn(len(x), device=x.device))
        noised = torch.lerp(torch.randn_like(x), x, level[:, None, None])
        off = torch.stack(self(tokens, k, pressed, noised, level), 1).float() - x
        return (off ** 2).mean((1, 2)) / (1 - level).clamp_min(.05) ** 2 @ share

    @torch.no_grad()
    def imagine(self, tokens, k, pressed=None, steps=10):
        """One possible future of each row [n, 5, width]: from pure noise in some steps to later tokens. Other noise gives another one."""
        if not self.noisy:
            return torch.stack(self(tokens, k, pressed), 1).float()
        x, levels = torch.randn(tokens.shape, device=tokens.device), torch.linspace(0, 1, steps + 1).tolist()
        for a, b in zip(levels, levels[1:]):
            clean = torch.stack(self(tokens, k, pressed, x, torch.full((len(x),), a, device=x.device)), 1).float()
            x = x + (b - a) * (clean - x) / (1 - a)
        return x


class Far(nn.Module):
    """The big picture: which kind of situation the match is in 3, 6 and 10 seconds later (remote/foresee_kinds.py), or a goal before that.
    It isn't told what anybody presses. It gives odds, so when the other player may come or stay, both can be likely at once. Only there in training."""

    def __init__(self, width, kinds, horizons=3):
        super().__init__()
        self.shape = horizons, kinds + 2  # and a goal for either side
        self.pool = MultiHeadAttPool(width, 4)
        self.odds = MLP(width, 4 * width, horizons * (kinds + 2))

    def loss(self, tokens, kinds):
        """kinds [n, horizons], -1 where nobody knows. The mean over the horizons of -log odds."""
        odds = self.odds(self.pool(tokens)).float().unflatten(1, self.shape)
        return F.cross_entropy(odds.flatten(0, 1), kinds.flatten().long(), ignore_index=-1, reduction="sum") / (kinds >= 0).sum().clamp_min(1)


class Agent(nn.Module):
    def __init__(self, width=256, blocks=8, foresee="", told=True, ffn="own", times=AHEAD, rival=False, eye=False, far=0, classes=0, steady=False):
        """classes, steady: judge_as().
        eye: the critic and the predictor don't share the network of the moves, they look with one of their own, so what they learn can't move
        the policy. True: as large as that of the moves. (width, blocks): of its own size, and a small one costs a big bot next to nothing.
        look() gives one to a bot that has none. rival: it also has a head that guesses the other player's move of now, as odds over the same
        279 moves. Like the predictor, that's only for training."""
        super().__init__()
        self.about = {"width": width, "blocks": blocks, "foresee": foresee, "told": told, "ffn": ffn, "times": list(times), "rival": rival, "eye": False, "far": far, "classes": classes, "steady": steady}
        self.net = Model(sight=True, fine=True, width=width, ffn=ffn)
        del self.net.transformer.blocks[blocks:]
        self.judges(width)
        self.rival = nn.Sequential(MultiHeadAttPool(width, 4), MLP(width, 2 * width, 279)) if rival else None
        self.far = Far(width, far) if far else None  # how many kinds of situation it tells apart
        self.eye = None
        if eye:
            self.look(self if eye is True else Agent(*eye, ffn=ffn))

    def judges(self, width):
        about = self.about
        self.critic = nn.Sequential(MultiHeadAttPool(width, 4), MLP(width, 2 * width, about["classes"] or 1))
        nn.init.zeros_(self.critic[1].fc2.weight)
        self.steady = nn.LayerNorm(width) if about["steady"] else None
        kind, told, times = about["foresee"], about["told"], about["times"]
        self.ahead = Dit(width, told, times, noisy=kind == "dit") if kind.startswith("dit") else Ahead(width, kind, told, times) if kind else None

    def judge_as(self, classes=0, steady=False):
        """A new critic. classes: it doesn't give one number but the odds of so many small ranges of the return between -RETURN and RETURN,
        and learns them by cross-entropy (HL-Gauss, arXiv 2403.03950). steady: it reads the tokens through a LayerNorm, which the network
        itself doesn't have after its last block."""
        self.about.update(classes=classes, steady=steady)
        device, ahead = next(self.parameters()).device, self.ahead
        self.judges((self.about["eye"] if isinstance(self.about["eye"], list) else [self.about["width"]])[0])
        self.ahead = ahead
        return self.to(device)

    def look(self, like=None):
        """From now on the critic and the predictor look with a copy of the network of `like`, any agent, or of this one."""
        like = like or self
        width, blocks = like.about["width"], like.about["blocks"]
        self.about["eye"] = [width, blocks] if like is not self else True
        self.eye = copy.deepcopy(nn.ModuleList([like.net.encoder, like.net.transformer.blocks]))
        if width != self.about["width"]:
            self.judges(width)

    def tokens(self, x):
        x = self.net.encoder(*x.split(DIMS, 1))
        for block in self.net.transformer.blocks:
            x = block(x)
        return x

    def seen(self, x, tokens):
        """What the critic and the predictor see of rows x, whose tokens for the moves are given."""
        if self.eye is None:
            return tokens
        encoder, blocks = self.eye
        x = encoder(*x.split(DIMS, 1))
        for block in blocks:
            x = block(x)
        return x

    def moves(self, tokens):
        return self.net.transformer.policy(self.net.transformer.att_pool(tokens))

    def judged(self, tokens):
        """What the critic says [n, 1 or classes]."""
        return self.critic(tokens if self.steady is None else self.steady(tokens))

    def worth(self, tokens):
        """The value. With classes it's the return itself, otherwise the return in units of its usual size (Practice.unit)."""
        out = self.judged(tokens)
        return (out.float().softmax(1) * middles(out.shape[1], out.device)).sum(1) if self.about.get("classes") else out[:, 0]

    def misjudged(self, tokens, returns):
        """The critic's loss, for returns [n] in the same units as worth()."""
        out = self.judged(tokens).float()
        if not self.about.get("classes"):
            return F.mse_loss(out[:, 0], returns)
        return -(as_classes(returns, out.shape[1]) * out.log_softmax(1)).sum(1).mean()

    def scaled(self, rows):
        """Rows as the network gets them first, every input with mean 0 and spread 1."""
        sight = self.net.encoder.sight
        return (rows.float() - sight.mu[:234]) / sight.sd[:234]

    def forward(self, x):
        return self.moves(self.tokens(x))


def spread(tokens):
    """How much the tokens still tell rows apart. The effective number of directions they use, of `width`, mean of the five
    entities. Near 1 the network has found the lazy way out: every moment looks the same, so the future is easy to predict."""
    out = []
    for x in F.layer_norm(tokens.float(), tokens.shape[-1:]).unbind(1):
        s = torch.linalg.svdvals((x - x.mean(0)).cpu())
        p = s ** 2 / (s ** 2).sum().clamp_min(1e-9)
        out.append(float(torch.exp(-(p * p.clamp_min(1e-12).log()).sum())))
    return sum(out) / len(out)
