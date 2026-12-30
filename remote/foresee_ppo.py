"""Copy people, then play against itself, with and without foreseeing (model/foresee.py). The parts of the comparison.

    games = Games(folders, device)                    # every row of some games in memory, each with its later rows
    copy(agent, games, steps, lr, path)               # Muon, the odds of people's moves, plus the foreseen moments
    Practice(agent, ...).run(decisions)               # PPO against itself, goals only, held near the bot that it started as
    duel(a, b, games, seed)                           # 5-minute games by the networks alone

In PPO the moment that a bot should have foreseen comes from the same rollout, seen by the network that played it. So it costs only the
small extra block, no second look at the rows. While copying, a slow copy of the network looks at the later rows.
"""
import copy as cloning
import itertools
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

import errand
from bc_loader import PAD_XY, load_action_table
from every_play import KEPT, tell, unfold
from fast_sim import Matches
from model.foresee import DIMS, Agent, hide, spread
from model.mirror import CONTROLS, Mirror
from model.muon import Muon
from tanks import BIG, SHARPEN

HIT = 59  # input: the ball has been hit since the kick-off
HEAT = .5  # what a bot's log odds are divided by when it plays, in PPO too
MINUTE = 900  # decisions
FARTHEST = 150  # decisions that can be foreseen, 10 seconds


def half(device):
    """Half precision where it's safe. On some processors PyTorch for Windows dies of it."""
    kind = torch.device(device).type
    on = kind == "cuda" or bool(HALF_ON_CPU)
    return torch.autocast(kind, dtype=torch.bfloat16, enabled=on)


HALF_ON_CPU = False


class Games:
    """Every row of both players of some games in time order, in the memory of the device. Bots copy the plays that are good enough. All
    others are only here because a play's later moments and the other player's moves are among them.

    folders: with inputs [n, 98] as every_play.KEPT, moves and odds [n, 12], game, player, row and good. kicks: kick-offs of people that win
    the ball (learned_kick_offs.py), which take the place of the rows before the first touch, as in all_improvements.py.
    left [n]: how many rows still follow in the same stretch, up to FARTHEST. other [n]: the other player's row of that moment."""

    def __init__(self, folders, device, kicks=None, best=.5, far="far"):
        def parts(name):
            return [np.load(folder / f"{name}.npy", mmap_mode="c") for folder in folders]

        def read(name):
            return np.concatenate(parts(name))

        def on_device(name):
            """Folder by folder, so that the rows aren't in the computer's memory as well."""
            files = [torch.from_numpy(np.asarray(part)) for part in parts(name)]
            if len(files) == 1:
                return files[0].to(device)
            out, a = torch.empty(sum(map(len, files)), *files[0].shape[1:], dtype=files[0].dtype, device=device), 0
            for part in files:
                out[a:a + len(part)], a = part, a + len(part)
            return out

        device = torch.device(device)
        self.inputs, self.moves, self.odds = map(on_device, ("inputs", "moves", "odds"))
        row, player, number = np.array(read("row"), np.int64), np.array(read("player"), np.int64), [np.load(f / "game.npy").astype(np.int64) for f in folders]
        game = np.concatenate([g + 10_000_000 * i for i, g in enumerate(number)])
        n, hit = len(row), np.array(self.inputs[:, KEPT.index(HIT)].cpu()) > .5
        key = (game * 2 + player) * (1 << 24) + row
        order = np.argsort(key)
        at = np.searchsorted(key[order], twin := (game * 2 + 1 - player) * (1 << 24) + row).clip(max=n - 1)
        self.other = torch.from_numpy(np.where(key[order][at] == twin, order[at], -1)).to(device)
        # A stretch ends where rows are missing and at a goal, because a kick-off can't be foreseen.
        on = np.r_[(key[1:] == key[:-1] + 1) & (hit[1:] == hit[:-1]), False]
        ends = np.flatnonzero(~on)
        left = ends[np.searchsorted(ends, np.arange(n))] - np.arange(n)
        self.left = torch.from_numpy(np.minimum(left, FARTHEST)).to(device)
        self.learn = torch.from_numpy(np.flatnonzero(np.asarray(read("good")) > best)).to(device)
        self.device, self.rows, self.table = device, len(self.learn), torch.from_numpy(load_action_table()).to(device)
        # What each row turns into (foresee_kinds.py), for bots that foresee the big picture.
        far = [folder / f"{far}.npz" for folder in folders]
        self.far = torch.from_numpy(np.concatenate([np.load(f)["kinds"] for f in far])).to(device) if all(f.exists() for f in far) else None
        self.kick = torch.full((n,), -1, device=device)
        if kicks is not None:
            before = torch.from_numpy(np.flatnonzero(~hit)).to(device)
            self.kick[before] = torch.randint(len(kicks["move"]), (len(before),), generator=torch.Generator().manual_seed(67)).to(device)
            self.kicks = [torch.from_numpy(np.asarray(kicks[name])).to(device) for name in ("inputs", "move")]
        self.mirror = Mirror(load_action_table(), PAD_XY, device)

    def pressed(self, rows):
        """The controls that a player most likely held in these rows [..., 8], the mean over the odds of the label. Nothing where a row is -1."""
        at = rows.clamp_min(0)
        odds = self.odds[at].float()
        return (odds[..., None] * self.table[self.moves[at].long()]).sum(-2) / odds.sum(-1, keepdim=True).clamp_min(1e-6) * (rows >= 0)[..., None]

    def later(self, rows, turned, times, told=True):
        """One of the later moments of each row, of those that are there: none lies behind a goal or the end of a game. k: which one of `times`, y: what
        the car sees then, pressed [n, 2, times[-1], 8]: what both players pressed until then, None if nobody wants to be told, known: whether there is any."""
        times = torch.tensor(times, device=self.device)
        fits = self.left[rows][:, None] >= times
        k = (torch.rand(fits.shape, device=self.device) * fits).argmax(1)
        known = fits.any(1) & (self.kick[rows] < 0)
        steps = times[k]
        y = self.look(rows + steps * known)
        y = torch.where(turned, torch.cat(self.mirror.image(y.split(DIMS, 1)), 1), y)
        if not told:
            return dict(k=k, y=y, pressed=None, known=known)
        way = torch.arange(int(times[-1]), device=self.device)
        own = torch.where((way < steps[:, None]) & known[:, None], rows[:, None] + way, -1)
        both = self.pressed(torch.stack([own, torch.where(own >= 0, self.other[own.clamp_min(0)], -1)], 1))
        return dict(k=k, y=y, pressed=torch.where(turned[..., None, None], both * both.new_tensor(CONTROLS), both), known=known)

    def rival(self, rows, turned):
        """The other player's move of the same moment, as odds, and whether it's there."""
        at = self.other[rows]
        ids, odds = self.moves[at.clamp_min(0)].long(), self.odds[at.clamp_min(0)].float()
        found = odds * self.mirror.has_image[ids]
        total, usual = found.sum(1, keepdim=True), odds.sum(1, keepdim=True)
        there = (at >= 0) & (self.kick[rows] < 0) & (~turned | (total > self.mirror.least * usual))[:, 0]
        return dict(rival_ids=torch.where(turned, self.mirror.move[ids], ids), rival_odds=torch.where(turned, found / total.clamp_min(1e-9), odds), rival_known=there)

    def look(self, rows):
        return hide(unfold(self.inputs[rows].float()))

    def batch(self, rows, turn=True, times=None, rival=False, told=True):
        """The rows as the bot sees them, a random half in the mirror, the odds of the person's moves, and
        a dictionary with what later() says if there are times, and rival() if it's asked for."""
        x, ids, odds = self.look(rows), self.moves[rows].long(), self.odds[rows].float()
        kick = self.kick[rows]
        if (some := torch.nonzero(kick >= 0)[:, 0]).numel():
            x[some] = hide(self.kicks[0][kick[some]].float())
            ids[some] = self.kicks[1][kick[some]].long()[:, None]
            odds[some] = F.one_hot(torch.zeros(len(some), dtype=torch.long, device=self.device), odds.shape[1]).float()
        turned = torch.zeros(len(x), 1, dtype=torch.bool, device=self.device)
        if turn:
            found = odds * self.mirror.has_image[ids]
            total = found.sum(1, keepdim=True)
            turned = (torch.rand(len(x), 1, device=self.device) < .5) & (total > self.mirror.least * odds.sum(1, keepdim=True))
            x = torch.where(turned, torch.cat(self.mirror.image(x.split(DIMS, 1)), 1), x)
            ids = torch.where(turned, self.mirror.move[ids], ids)
            odds = torch.where(turned, found / total.clamp_min(1e-9), odds)
        return x, ids, odds, {**(self.later(rows, turned, times, told) if times else {}), **(self.rival(rows, turned) if rival else {})}

    def orders(self, size, seed):
        """Batches of row numbers, pass after pass, each in an order of its own."""
        for turn in itertools.count():
            generator = torch.Generator(device=self.device).manual_seed(seed * 1000 + turn)
            order = self.learn[torch.randperm(self.rows, generator=generator, device=self.device)]
            yield from order[: self.rows // size * size].split(size)


def new_agent(games, seed, **about):
    torch.manual_seed(seed)
    agent = Agent(**about).to(games.device)
    rows = torch.cat([games.batch(r)[0] for r in itertools.islice(games.orders(2048, 67), 60)])
    agent.net.scale_to(rows)
    return agent


def people_loss(agent, games, batches=30, size=2048):
    total, size = 0, min(size, games.rows)
    with torch.no_grad(), half(games.device):
        for rows in itertools.islice(games.orders(size, 1), min(batches, games.rows // size)):
            x, ids, odds, _ = games.batch(rows, turn=False)
            total += float(-(odds * agent(x).float().log_softmax(1).gather(1, ids)).sum(1).mean())
    return total / min(batches, games.rows // size)


def copy(agent, games, steps, lr, size=2048, weight=1., seed=0, average=.1, slow=.996, unseen=None, say=print, share=1., rival=0., far=0., anywhere=0.):
    """Teach an agent people's moves. Returns the running mean of its weights as an agent, which is what plays.

    weight: what the foreseen moments count next to the moves. slow: how much of itself the network's slow copy keeps in every step.
    share: for how much of each batch it also has to foresee. rival: what the guess of the other player's move counts, if the agent has that head. far: what the big picture counts, if it has that one.
    anywhere: it learns that from other rows than the moves, from anywhere in the games, so many as a share of a batch. The rows to copy are the
    good plays, which hardly ever end in a goal against."""
    if bool(far) != bool(agent.far) or far and games.far is None:
        raise ValueError("the big picture needs a weight, an agent with Far, and far.npz of foresee_kinds.py in the games' folders")
    if bool(rival) != bool(agent.rival):
        raise ValueError("a weight for the other player's move goes with an agent that has that head")
    device = games.device
    optim = Muon(agent.parameters(), lr=lr)
    weights = list(agent.parameters())
    mean = [w.detach().clone() for w in weights]
    teacher = cloning.deepcopy(agent).requires_grad_(False) if agent.ahead and agent.ahead.kind == "latents" else None
    watched = list(zip(teacher.net.parameters(), agent.net.parameters())) if teacher else []
    batches, start, log = games.orders(size, seed), time.perf_counter(), []
    seen = torch.zeros(4, device=device)
    if anywhere:
        anyone, luck = torch.nonzero((games.far >= 0).any(1) & (games.kick < 0))[:, 0], torch.Generator(device).manual_seed(seed + 11)
    for step in range(steps):
        for group in optim.param_groups:
            group["lr"] = lr * min(1, .01 + 20 * step / steps) * (1 + math.cos(math.pi * step / steps))
        rows = next(batches)
        x, ids, odds, more = games.batch(rows, times=agent.ahead.times if agent.ahead else None, rival=bool(rival), told=agent.about["told"])
        with half(device):
            tokens = agent.tokens(x)
            logits = agent.moves(tokens)
        loss = -(odds * logits.float().log_softmax(1).gather(1, ids)).sum(1).mean()
        seen[0] += loss.detach()
        if agent.ahead:
            m = round(size * share)
            k, y, pressed, known = (more[name] for name in ("k", "y", "pressed", "known"))
            with torch.no_grad(), half(device):
                target = agent.ahead.target(teacher.tokens(y[:m]) if teacher else None, agent.scaled(y[:m]))
            with half(device):
                missed = agent.ahead.loss(tokens[:m], k[:m], None if pressed is None else pressed[:m], target, known[:m])
            seen[1] += missed.detach()
            loss = loss + weight * missed
        if rival:
            with half(device):
                guess = agent.rival(tokens)
            there = more["rival_known"].float()
            missed = -((more["rival_odds"] * guess.float().log_softmax(1).gather(1, more["rival_ids"])).sum(1) * there).sum() / there.sum().clamp_min(1)
            seen[2] += missed.detach()
            loss = loss + rival * missed
        if far:
            if anywhere:
                rows = anyone[torch.randint(len(anyone), (round(size * anywhere),), generator=luck, device=device)]
                x = games.look(rows)
                turned = torch.rand(len(x), 1, device=device, generator=luck) < .5
                x = torch.where(turned, torch.cat(games.mirror.image(x.split(DIMS, 1)), 1), x)
            with half(device):
                missed = agent.far.loss(agent.tokens(x) if anywhere else tokens, torch.where(games.kick[rows, None] < 0, games.far[rows], -1))
            seen[3] += missed.detach()
            loss = loss + far * missed
        optim.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(weights, 1.)
        optim.step()
        with torch.no_grad():
            torch._foreach_lerp_(mean, weights, 1 / (1 + average * (step + 1)))
            if watched:
                torch._foreach_lerp_([a for a, _ in watched], [b for _, b in watched], 1 - slow)
        if (step + 1) % max(1, steps // 10) == 0:
            n = max(1, steps // 10)
            log.append(dict(step=step + 1, moves=round(float(seen[0]) / n, 4), ahead=round(float(seen[1]) / n, 4), seconds=round(time.perf_counter() - start)))
            if rival:
                log[-1]["rival"] = round(float(seen[2]) / n, 4)
            if far:
                log[-1]["far"] = round(float(seen[3]) / n, 4)
            if agent.ahead:
                log[-1]["spread"] = round(spread(tokens[:1024].detach()), 1)
            seen.zero_()
            say(json.dumps(log[-1]))
            if not math.isfinite(log[-1]["moves"]):
                raise FloatingPointError("the loss isn't a number any more")
    out = cloning.deepcopy(agent)
    with torch.no_grad():
        for w, m in zip(out.parameters(), mean):
            w.copy_(m)
    if unseen:
        log.append(dict(unseen=round(people_loss(out, unseen), 4)))
        say(json.dumps(log[-1]))
    return out, log


def save(agent, path, **more):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"about": agent.about, "agent": {k: v.cpu() for k, v in agent.state_dict().items()}, **more}, path.with_suffix(".part"))
    path.with_suffix(".part").replace(path)


def load(path, device="cpu"):
    saved = torch.load(path, map_location="cpu", weights_only=True)
    agent = Agent(**saved["about"])
    agent.load_state_dict(saved["agent"])
    return agent.to(device), saved


class Spread:
    """Running size of the returns, so that the critic learns numbers near 1."""

    def __init__(self, n=0, mean=0., var=1.):
        self.n, self.mean, self.var = n, mean, var

    def update(self, x):
        n, m, v = x.numel(), float(x.mean()), float(x.var())
        a = n / (min(self.n, 2_000_000) + n)
        d = m - self.mean
        self.var = (1 - a) * self.var + a * v + a * (1 - a) * d * d if self.n else v
        self.mean += a * d
        self.n += n

    @property
    def size(self):
        return max(math.sqrt(self.var), 1e-4)


class Plans:
    """Which full tank each of many cars is on the way to, for bots that were told so while they copied. As tanks.Tanks, but all of it on the device."""

    def __init__(self, net, cars, device, rng):
        self.net, self.rng, self.big = net.to(device).eval(), rng, torch.from_numpy(BIG).to(device)
        self.luck = self.draw(cars)

    def draw(self, cars):
        return -torch.empty((cars, 1 + len(self.big)), device=self.big.device).exponential_(generator=self.rng).clamp_min_(1e-20).log_()

    def __call__(self, x, restarted=None, cars=slice(None)):
        """Rows [n, 234] as the bot sees them. restarted [n]: a kick-off is about to start. Without it the luck stays as it is, for one more look at the rows of some cars."""
        if restarted is not None:
            new = (torch.rand(len(x), generator=self.rng, device=x.device) < 1 / errand.AHEAD) | restarted | (x[:, errand.BOOST] > .97)
            self.luck = torch.where(new[:, None], self.draw(len(x)), self.luck)
        choice = (SHARPEN * self.net(x).log_softmax(1) + self.luck[cars]).argmax(1)
        tank = torch.where((choice > 0) & (x[:, HIT] > .5), self.big[choice - 1], -1)  # before the kick-off ball is hit it isn't told of any
        return tell(x, tank, torch.full_like(tank, -1), air=False)


class Practice:
    """PPO of a bot against itself. Both cars of every match are the newest bot, and both learn.

    tether: what it costs to move away from the bot it was at the start (KL of its odds from that bot's), so that it still plays like
    people. weight: what the foreseen moments count. rival: what the guess of the other car's move counts. critic_first: so many rounds only teach the critic, with everything else as it was.
    simulator: what makes the matches, fast_sim or many_matches. tanks: the small network of a bot that is told of full tanks. target: how far the
    bot should move in a round (KL). The learning rate then follows that, from lr on. warm: the first rounds also teach the predictor.
    phase: PPO doesn't foresee, instead every so many rounds have one pass of their own for it, which holds the moves where they are
    (Phasic Policy Gradient, arXiv 2009.04416). hold: what moving away in that pass costs (KL).
    prepare: with phase, how many of the first rounds are only such passes, four over each round's rows, with the moves held at the start bot's.
    check: every so many rounds the log also says whether the network is wearing out (worn).
    A bot with an eye (model/foresee.py) teaches its critic and predictor in a network of their own, with steps of their own (critic_lr)."""

    def __init__(self, agent, seed=0, matches=256, length=96, lr=2e-4, epochs=2, size=4096, clip=.2, entropy=.003, gamma=.995, lam=.95, tether=.03,
                 weight=0., rival=0., critic=.5, critic_first=10, rewards=None, workers=1, device="cpu", total=5_000_000,
                 simulator=None, tanks=None, target=0., warm=False, phase=0, hold=1., prepare=0, critic_lr=4e-4, check=0):
        self.agent, self.device, self.rng = agent.to(device), torch.device(device), torch.Generator(device).manual_seed(seed + 77)
        self.start = cloning.deepcopy(self.agent).eval().requires_grad_(False)
        self.matches, self.length, self.lr, self.epochs, self.size, self.clip = matches, length, lr, epochs, size, clip
        self.entropy, self.gamma, self.lam, self.tether, self.weight, self.rival, self.critic, self.critic_first = entropy, gamma, lam, tether, weight, rival, critic, critic_first
        self.total, self.returns, self.done, self.round, self.check = total, Spread(), 0, 0, check
        self.table = torch.from_numpy(load_action_table()).to(device)
        # A goal is worth 1 to one side and -1 to the other.
        rewards = {"goal": .5, "concede": .5, "zero_sum": 1, "gamma": gamma, **(rewards or {})}
        about = dict(longest=450, idle=225)
        self.sim = simulator(matches, seed * 131 + 17, load_action_table(), **about) if simulator else Matches(matches, seed * 131 + 17, load_action_table(), weights=rewards, workers=workers, **about)
        self.plans, self.new = Plans(tanks, 2 * matches, device, self.rng) if tanks else None, torch.ones(2 * matches, dtype=torch.bool, device=device)
        self.target, self.warm, self.rate, self.phase, self.hold, self.prepare = target, warm, lr, phase, hold, prepare
        self.weights = [p for name, p in self.agent.named_parameters() if not (name.startswith("ahead.") and not weight or name.startswith("rival.") and not rival or name.startswith("far."))]
        apart = {id(p) for part in (agent.eye, agent.critic, agent.steady, agent.ahead) if part is not None for p in part.parameters()} if agent.eye is not None else ()
        # The policy's weights, and those of a critic with an eye. Each is clipped for itself.
        self.groups, self.critic_lr = [g for g in ([p for p in self.weights if id(p) not in apart], [p for p in self.weights if id(p) in apart]) if g], critic_lr
        self.optim = torch.optim.Adam([{"params": g} for g in self.groups], lr=lr, eps=1e-5, fused=self.device.type == "cuda")
        if phase and apart:
            raise ValueError("a phase of its own is for a bot whose critic shares its network")
        self.apart = torch.optim.Adam(self.weights, lr=lr, eps=1e-5, fused=self.device.type == "cuda") if phase else None
        self.spent = {"play": 0., "learn": 0.}

    @property
    def joint(self):
        """Whether this round's steps of PPO (or of the critic, in the first rounds) also teach to foresee."""
        return bool(self.weight) and (self.warm if self.round < self.critic_first else not self.phase)

    @property
    def unit(self):
        """What a critic's value of 1 means. A critic with classes knows the returns as they are."""
        return 1. if self.agent.about.get("classes") else self.returns.size

    @torch.no_grad()
    def worn(self, rows):
        """Signs of a network that wears out in PPO (arXiv 2405.00662), from rows [n, 234]: how large the numbers after the last block are, how
        many directions they use of `width`, and the share of units in the last feed-forward networks, the policy and the critic that no row wakes."""
        agent, kept = self.agent, {}
        ffn, policy = agent.net.transformer.blocks[-1].fwd, agent.net.transformer.policy
        hooks = [part.register_forward_pre_hook(lambda _, x, name=name: kept.update({name: x[0].float()})) for name, part in dict(ffn=ffn, policy=policy, critic=agent.critic[1]).items()]
        tokens = agent.tokens(rows).float()
        agent.moves(tokens), agent.worth(agent.seen(rows, tokens))
        for hook in hooks:
            hook.remove()
        one = [(kept[name], layer) for name, layer in (("policy", policy.fc1), ("critic", agent.critic[1].fc1))]
        many = [(kept["ffn"][:, i], layer) for i, layer in enumerate(ffn.up)] if hasattr(ffn, "up") and hasattr(ffn.up[0], "bias") else [(kept["ffn"].flatten(0, 1), ffn.fc1)]
        asleep = [float((F.gelu(layer(x)).abs().amax(0) < .01).float().mean()) for x, layer in (*one, *many)]
        return dict(large=round(float(tokens.square().mean().sqrt()), 3), spread=round(spread(tokens), 1),
                    asleep=dict(policy=round(asleep[0], 4), critic=round(asleep[1], 4), ffn=round(sum(asleep[2:]) / len(asleep[2:]), 4)))

    def wait(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize()

    def see(self, x, new=None, cars=slice(None)):
        x = torch.from_numpy(x.reshape(-1, 234)).to(self.device)
        return self.plans(x, new, cars) if self.plans else hide(x)

    @torch.no_grad()
    def play(self):
        T, M, agent, device = self.length, 2 * self.matches, self.agent.eval(), self.device
        eye = agent.about["eye"]
        width = agent.about["width"] if eye in (False, True) else eye[0]
        x = torch.empty((T + 1, M, 234), device=device)
        move, chance, value = torch.empty((T, M), dtype=torch.long, device=device), torch.empty((T, M), device=device), torch.empty((T + 1, M), device=device)
        old = torch.empty((T, M, 279), dtype=torch.float16, device=device)
        tokens = torch.empty((T + 1, M, 5, width), dtype=torch.bfloat16, device=device) if self.joint and agent.ahead.kind == "latents" else None
        reward, done, bonus = np.zeros((T, M), np.float32), np.zeros((T, M), bool), torch.zeros((T, M), device=device)
        for t in range(T + 1):
            x[t] = self.see(self.sim.observe(), self.new)
            with half(device):
                z = agent.tokens(x[t])
                seen = agent.seen(x[t], z)
                value[t] = agent.worth(seen).float()
                if tokens is not None:
                    tokens[t] = seen
                if t == T:
                    break
                odds = (agent.moves(z).float() / HEAT).log_softmax(1)
            a = (odds + -torch.empty_like(odds).exponential_(generator=self.rng).clamp_min_(1e-20).log_()).argmax(1)
            move[t], chance[t] = a, odds.gather(1, a[:, None])[:, 0]
            cut, last = self.sim.step(a.cpu().numpy())
            reward[t], done[t] = self.sim.reward.reshape(-1), np.repeat(self.sim.done > 0, 2)
            self.new = torch.from_numpy(done[t]).to(device)
            if len(cut):  # the play was cut off, not decided, so the critic says what it was still worth
                cars = torch.from_numpy((np.asarray(cut)[:, None] * 2 + np.arange(2)).reshape(-1)).to(device)
                with half(device):
                    rows = self.see(last, cars=cars)
                    bonus[t, cars] = agent.worth(agent.seen(rows, agent.tokens(rows) if agent.eye is None else None)).float()
        if self.tether:  # all at once, which is faster than row by row
            with half(device):
                for rows, out in zip(x[:T].flatten(0, 1).split(8192), old.flatten(0, 1).split(8192)):
                    out.copy_((self.start(rows).float() / HEAT).log_softmax(1))
        return x, move, chance, value, old, tokens, torch.from_numpy(reward).to(device), torch.from_numpy(done).to(device), bonus

    def advantages(self, value, reward, done, bonus):
        value, go_on = value * self.unit, (~done).float()
        after = value[1:] * go_on + bonus * self.unit
        delta, out, g = reward + self.gamma * after - value[:-1], torch.empty_like(reward), 0
        for t in range(self.length - 1, -1, -1):
            g = delta[t] + self.gamma * self.lam * go_on[t] * g
            out[t] = g
        return out, out + value[:-1]

    def later(self, done, move):
        """For every row one later row of the same play in this rollout: which time (k), its number, and whether there is one.
        move [T, M]. Also what both cars pressed until then [n, 2, longest, 8]."""
        T, M = done.shape
        left = torch.zeros((T, M), dtype=torch.long, device=self.device)  # rows that still follow in this play
        run = torch.zeros(M, dtype=torch.long, device=self.device)
        for t in range(T - 1, -1, -1):
            run = torch.where(done[t], 0, run + 1)
            left[t] = run
        ahead = torch.tensor(self.agent.ahead.times, device=self.device)
        longest = int(ahead[-1])
        fits = left[..., None] >= ahead
        k = (torch.rand(fits.shape, device=self.device) * fits).argmax(-1)
        at = torch.arange(T, device=self.device)[:, None] * M + torch.arange(M, device=self.device) + ahead[k] * M
        at = torch.where(fits.any(-1), at, 0)
        way = torch.arange(longest, device=self.device)[:, None, None]
        pressed = F.pad(self.table[move], (0, 0, 0, 0, 0, longest)).unfold(0, longest, 1)[:T].permute(3, 0, 1, 2)  # [longest, T, M, 8]
        other = pressed.unflatten(2, (-1, 2)).flip(3).flatten(2, 3)  # the two cars of a match lie next to each other
        pressed = torch.stack([pressed, other]) * (way < ahead[k])[..., None]
        return k.flatten(), at.flatten(), pressed.permute(2, 3, 0, 1, 4).flatten(0, 1), fits.any(-1).flatten()

    def learn(self):
        """One round: play, then learn from it. Returns what the log says."""
        self.wait()
        begin = time.perf_counter()
        x, move, chance, value, old, tokens, reward, done, bonus = self.play()
        self.wait()
        self.spent["play"] += (played := time.perf_counter()) - begin
        gain, returns = self.advantages(value, reward, done, bonus)
        known = 1 - float((returns - value[:-1] * self.unit).var() / returns.var().clamp_min(1e-8))
        self.returns.update(returns)
        goal = (returns / self.unit).flatten()
        gain = ((gain - gain.mean()) / (gain.std() + 1e-8)).flatten()
        theirs = move.unflatten(1, (-1, 2)).flip(2).flatten()  # the two cars of a match lie next to each other
        everything, move, chance, old = x.flatten(0, 1), move.flatten(), chance.flatten(), old.flatten(0, 1)
        n, first = len(move), self.round < self.critic_first
        joint = self.joint
        if joint:
            k, at, pressed, there = self.later(done, move.unflatten(0, done.shape))
            tokens = tokens.flatten(0, 1) if tokens is not None else None
        sums, count = torch.zeros(7, device=self.device), 0
        rate = self.rate if self.target else self.lr * max(.3, 1 - .7 * self.done / self.total)
        for i, group in enumerate(self.optim.param_groups):
            group["lr"] = self.critic_lr if first or i else rate
        self.agent.train()
        prepare = first and self.phase and self.round >= self.critic_first - self.prepare
        for epoch in range(0 if prepare else self.epochs if not first else 4):
            if self.target and epoch and not first and float(sums[4]) / count > 3 * self.target:
                break  # far enough for one round
            for r in torch.randperm(n, device=self.device).split(self.size):
                if len(r) < self.size // 2:
                    continue
                rows = everything[r]
                with torch.set_grad_enabled(not first), half(self.device):
                    z = self.agent.tokens(rows) if not first or self.agent.eye is None else None
                with half(self.device):
                    seen = self.agent.seen(rows, z)
                    missed = self.agent.misjudged(seen, goal[r])
                loss, sums[0] = self.critic * missed, sums[0] + missed.detach()
                if not first:
                    with half(self.device):
                        odds = self.agent.moves(z)
                    odds = (odds.float() / HEAT).log_softmax(1)
                    p = odds.exp()
                    change = odds.gather(1, move[r, None])[:, 0] - chance[r]
                    ratio, unsure = change.exp(), -(p * odds).sum(1).mean()
                    loss = loss - torch.min(ratio * gain[r], ratio.clamp(1 - self.clip, 1 + self.clip) * gain[r]).mean() - self.entropy * unsure
                    if self.tether:
                        away = (p * (odds - old[r].float())).sum(1).mean()
                        loss, sums[1] = loss + self.tether * away, sums[1] + away.detach()
                    if self.rival:
                        with half(self.device):
                            guess = self.agent.rival(z)
                        more = F.cross_entropy(guess.float(), theirs[r])
                        loss, sums[6] = loss + self.rival * more, sums[6] + more.detach()
                    sums[3:6] += torch.stack([unsure.detach(), ((ratio - 1) - change).mean().detach(), ((ratio - 1).abs() > self.clip).float().mean()])
                if joint:
                    with half(self.device):
                        what = self.agent.ahead.target(tokens[at[r]] if tokens is not None else None, self.agent.scaled(everything[at[r]]))
                        more = self.agent.ahead.loss(seen, k[r], pressed[r], what, there[r])
                    loss, sums[2] = loss + self.weight * more, sums[2] + more.detach()
                self.optim.zero_grad(set_to_none=True)
                loss.backward()
                for group in self.groups:
                    torch.nn.utils.clip_grad_norm_(group, .5)
                self.optim.step()
                count += 1
        drift = 0.
        if prepare:
            drift, sums[2], sums[0] = self.foresee(everything, goal, done, move, 4e-4, passes=4, old=old)
        elif self.phase and not first and (self.round - self.critic_first + 1) % self.phase == 0:
            drift, sums[2], _ = self.foresee(everything, goal, done, move, rate)
            sums[2] *= count
        self.wait()
        self.spent["learn"] += time.perf_counter() - played
        self.round += 1
        if not first:
            self.done += n
        critic, away, ahead, unsure, moved, clipped, rival = (sums / max(count, 1)).tolist()
        if self.target and not first:
            self.rate = min(max(self.rate * (1 / 1.5 if moved > 1.5 * self.target else 1.5 if moved < self.target / 1.5 else 1), self.lr / 30), self.lr * 10)
        out = dict(round=self.round, decisions=self.done, seconds=round(sum(self.spent.values())), play=round(self.spent["play"]), goals_a_minute=round(float((reward.abs() > .5).sum()) / 2 / (n / 2 / MINUTE), 2),
                   critic=round(critic, 4), foresight=round(known, 3), away=round(away, 4), ahead=round(ahead, 4), rival=round(rival, 3), unsure=round(unsure, 3), moved=round(moved, 4), clipped=round(clipped, 3), rate=rate, drift=round(drift, 5))
        if not all(math.isfinite(v) for v in out.values()):
            raise FloatingPointError(f"PPO went wrong: {out}")
        if self.check and (self.round - 1) % self.check == 0:
            out.update(self.worn(everything[::max(1, n // 2048)]))
        return out

    def foresee(self, everything, goal, done, move, rate, passes=1, old=None):
        """Passes over the round's rows that teach to foresee and the critic, and hold the moves at old, or where they are now. Returns the means of
        how far they are from that, the error of the foreseen moments and the critic's."""
        latents = self.weight and self.agent.ahead.kind == "latents"
        with torch.no_grad(), half(self.device):
            before = [(z.to(torch.bfloat16) if latents else None, (self.agent.moves(z).float() / HEAT).log_softmax(1).half()) for z in map(self.agent.tokens, everything.split(8192))]
        tokens, old = torch.cat([z for z, _ in before]) if latents else None, old if old is not None else torch.cat([odds for _, odds in before])
        if self.weight:
            k, at, pressed, there = self.later(done, move.unflatten(0, done.shape))
        for group in self.apart.param_groups:
            group["lr"] = rate
        sums, steps = torch.zeros(3, device=self.device), 0
        for r in (r for _ in range(passes) for r in torch.randperm(len(move), device=self.device).split(self.size)):
            if len(r) < self.size // 2:
                continue
            with half(self.device):
                z = self.agent.tokens(everything[r])
                missed, odds = self.agent.misjudged(z, goal[r]), self.agent.moves(z)
            was = old[r].float()
            drift = (was.exp() * (was - (odds.float() / HEAT).log_softmax(1))).sum(1).mean()
            loss = self.critic * missed + self.hold * drift
            sums[0], sums[2] = sums[0] + drift.detach(), sums[2] + missed.detach()
            if self.weight:
                with half(self.device):
                    what = self.agent.ahead.target(tokens[at[r]] if latents else None, self.agent.scaled(everything[at[r]]))
                    more = self.agent.ahead.loss(z, k[r], pressed[r], what, there[r])
                loss, sums[1] = loss + self.weight * more, sums[1] + more.detach()
            self.apart.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.weights, .5)
            self.apart.step()
            steps += 1
        return float(sums[0]) / steps, sums[1] / steps, sums[2] / steps

    def state(self, start=True):
        """What go_on needs. start: also the bot that it's held near, if that isn't known otherwise."""
        return {"optim": self.optim.state_dict(), "done": self.done, "round": self.round, "returns": [self.returns.n, self.returns.mean, self.returns.var], "spent": dict(self.spent), "rate": self.rate, **({"apart": self.apart.state_dict()} if self.phase else {}),
                **({"start": {k: v.cpu() for k, v in self.start.state_dict().items()}} if start else {})}

    def go_on(self, saved):
        self.optim.load_state_dict(saved["optim"])
        if self.phase:
            self.apart.load_state_dict(saved["apart"])
        if "start" in saved:
            self.start.load_state_dict(saved["start"])
        self.rate = saved.get("rate", self.lr)
        self.done, self.round, self.returns, self.spent = saved["done"], saved["round"], Spread(*saved["returns"]), dict(saved["spent"])


@torch.no_grad()
def duel(a, b, games=256, seed=0, device="cpu", steps=5 * MINUTE, workers=1, simulator=None, tanks=(None, None)):
    """Goals [games, 2] of two agents in 5-minute games, by the networks alone at HEAT. Each plays half of its games in blue.
    simulator, tanks: as for Practice, tanks for each of the two."""
    sim = simulator(games, 7_000_003 + seed, load_action_table(), match=True) if simulator else Matches(games, 7_000_003 + seed, load_action_table(), match=True, workers=workers)
    rng = torch.Generator(device).manual_seed(seed)
    sees = [Plans(net, games, device, rng) if net else lambda x, new: hide(x) for net in tanks]
    new = torch.ones(games, dtype=torch.bool, device=device)
    side, every = np.arange(games) % 2, np.arange(games)
    bots, goals = [bot.to(device).eval() for bot in (a, b)], np.zeros((games, 2), int)
    moves = np.zeros((games, 2), np.int32)
    for _ in range(steps):
        x = sim.observe()
        for bot, see, car in zip(bots, sees, (side, 1 - side)):
            with half(device):
                odds = bot(see(torch.from_numpy(x[every, car]).to(device), new)).float() / HEAT
            moves[every, car] = (odds - torch.empty_like(odds).exponential_(generator=rng).clamp_min_(1e-20).log_()).argmax(1).cpu().numpy()
        sim.step(moves)
        new = torch.from_numpy(sim.scorer >= 0).to(device)
        for g in np.flatnonzero(sim.scorer >= 0):
            goals[g, int(sim.scorer[g] != side[g])] += 1
    sim.close()
    return goals


def result(goals):
    d = goals[:, 0] - goals[:, 1]
    return dict(won=int((d > 0).sum()), drew=int((d == 0).sum()), lost=int((d < 0).sum()), goals=goals.sum(0).tolist(), ahead=round(float(d.mean()), 3), error=round(float(d.std(ddof=1) / math.sqrt(len(d))), 3))
