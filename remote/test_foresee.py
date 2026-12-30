"""Checks of the foreseeing bots: the fast simulator against the usual one, the later rows, PPO's sums, and a short run of all of it."""
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import numpy as np
import torch

import fast_sim
from model.foresee import AHEAD

torch.set_num_threads(1)  # the matrices here are small, and others may need the processor
fast_sim.build()


class Simulator(unittest.TestCase):
    def test_pads_as_stored_rows_have_them(self):
        """Rows keep only 98 of the 234 inputs. The others, worked out again, are those that the simulator gives."""
        from bc_loader import load_action_table
        from every_play import KEPT, unfold
        sim = fast_sim.Matches(8, 1, load_action_table(), match=True, workers=2)
        rng = np.random.default_rng(0)
        for t in range(200):
            sim.step(rng.integers(279, size=(8, 2)))
        x = sim.observe().reshape(-1, 234)
        again = unfold(torch.from_numpy(x[:, KEPT])).numpy()
        self.assertLess(np.abs(x - again).max(), 2e-3)
        sim.close()

    def test_a_goal_counts_for_one_side(self):
        from bc_loader import load_action_table
        sim = fast_sim.Matches(1, 1, load_action_table(), weights={"goal": .5, "concede": .5, "zero_sum": 1, "gamma": .99})
        cars, ball, pads, clock = sim.states()
        ball[0, :6] = 0, 5000, 300, 0, 3000, 0
        clock[0, 2] = 1
        sim.put(np.concatenate([v.reshape(1, -1) for v in (cars, ball, pads, clock)], 1))
        for _ in range(5):
            sim.step(np.zeros((1, 2), int))
            if sim.done[0]:
                break
        self.assertEqual((sim.done[0], sim.scorer[0]), (1, 0))
        self.assertEqual(sim.reward[0].tolist(), [1, -1])
        sim.close()


class Foreseeing(unittest.TestCase):
    """The later rows, in made-up games whose rows say where they are."""

    @classmethod
    def setUpClass(cls):
        import foresee_ppo as P
        from bc_loader import load_action_table
        cls.P, cls.tmp = P, tempfile.TemporaryDirectory()
        cls.table = load_action_table()
        sim = fast_sim.Matches(4, 3, cls.table, match=True)
        rng, seen, moves = np.random.default_rng(0), [], []
        for t in range(400):
            x = sim.observe().copy()
            x[..., 59] = 1  # as if the ball had been hit, so that the rows aren't a kick-off
            seen.append(x)
            moves.append(rng.integers(279, size=(4, 2)))
            sim.step(moves[-1])
        sim.close()
        seen, moves = np.stack(seen), np.stack(moves)  # [rows, games, players]
        cls.seen, cls.played = seen, moves
        row, game, player = (v.transpose(1, 2, 0).reshape(-1) for v in np.meshgrid(np.arange(400), np.arange(4), np.arange(2), indexing="ij"))
        cls.where = game, player, row
        folder = Path(cls.tmp.name)
        odds = np.zeros((len(row), 12), np.float16)
        odds[:, 0] = 1
        for name, v in dict(inputs=seen[row, game, player][:, P.KEPT].astype(np.float16), moves=np.repeat(moves[row, game, player][:, None], 12, 1).astype(np.int16), odds=odds,
                            game=game, player=player, row=row, good=np.where(row % 3, 1, 0).astype(np.float32)).items():
            np.save(folder / f"{name}.npy", v)
        cls.games = P.Games([folder], "cpu")

    @classmethod
    def tearDownClass(cls):
        cls.games.__dict__.clear()
        cls.tmp.cleanup()

    def test_later_rows_and_presses(self):
        torch.manual_seed(0)
        g, (game, player, row) = self.games, self.where
        rows = g.learn[torch.randperm(len(g.learn))[:500]]
        k, y, pressed, known = g.later(rows, torch.zeros(500, 1, dtype=torch.bool), AHEAD).values()
        theirs = g.rival(rows, torch.zeros(500, 1, dtype=torch.bool))
        self.assertTrue(theirs["rival_known"].all())
        self.assertEqual(theirs["rival_ids"][:, 0].tolist(), [self.played[row[q], game[q], 1 - player[q]] for q in rows.tolist()])
        self.assertGreater(known.float().mean(), .9)
        for i in range(500):
            if not known[i]:
                continue
            q, steps = int(rows[i]), AHEAD[k[i]]
            want = self.P.hide(torch.from_numpy(self.seen[row[q] + steps, game[q], player[q]][None]))[0]
            self.assertLess(float((y[i] - want).abs().max()), 5e-3)
            for who, p in enumerate((player[q], 1 - player[q])):
                want = self.table[self.played[row[q]:row[q] + steps, game[q], p]]
                np.testing.assert_allclose(pressed[i, who, :steps].numpy(), want, atol=1e-5)
                self.assertEqual(float(pressed[i, who, steps:].abs().sum()), 0)

    def test_ten_seconds_ahead(self):
        """Up to 10 seconds later it's still the right row, and where the game or the play ends before that, a nearer one or none is taken."""
        times, (game, player, row) = (4, 15, 45, 90, 150), self.where
        rows = torch.arange(len(row))
        turned = torch.zeros(len(rows), 1, dtype=torch.bool)
        for told in True, False:
            more = self.games.later(rows, turned, times, told)
            self.assertEqual(more["pressed"] is None, not told)
            steps, left = np.array(times)[more["k"]], 399 - row
            np.testing.assert_array_equal(more["known"], left >= 4)
            there = left >= 4
            self.assertTrue((steps[there] <= left[there]).all())
            self.assertEqual(set(steps[there & (left < 90)]), {4, 15, 45})
            share = np.bincount(more["k"][torch.from_numpy(left >= 150)], minlength=5) / (left >= 150).sum()
            self.assertTrue((np.abs(share - .2) < .05).all(), share)
            what = self.seen[row[there] + steps[there], game[there], player[there]]
            np.testing.assert_allclose(more["y"][torch.from_numpy(there)], self.P.hide(torch.from_numpy(what)), atol=2e-2)

    def test_later_in_ppo(self):
        """The same for rows that the bot played itself. No later row lies behind the end of a play."""
        agent = self.P.new_agent(self.games, 0, width=64, blocks=1, foresee="latents")
        practice = self.P.Practice(agent, matches=8, length=40, weight=1.)
        x, move, _, _, _, tokens, reward, done, _ = practice.play()
        done[7, 4:6] = True
        k, at, pressed, there = practice.later(done, move)
        T, M = move.shape
        for t in range(T):
            for m in range(M):
                i = t * M + m
                if not there[i]:
                    self.assertTrue(t == T or done[t, m])
                    continue
                steps = AHEAD[k[i]]
                self.assertEqual(int(at[i]), (t + steps) * M + m)
                self.assertFalse(bool(done[t:t + steps, m].any()))
                for who, p in enumerate((m, m ^ 1)):
                    np.testing.assert_allclose(pressed[i, who, :steps].numpy(), self.table[move[t:t + steps, p].numpy()])
                    self.assertEqual(float(pressed[i, who, steps:].abs().sum()), 0)

    def test_the_target_gets_no_gradient(self):
        from model.foresee import Agent
        agent = Agent(64, 1, "latents")
        x = torch.randn(32, 234)
        later = torch.randn(32, 5, 64, requires_grad=True)
        loss = agent.ahead.loss(agent.tokens(x), torch.zeros(32, dtype=torch.long), torch.zeros(32, 2, 15, 8), agent.ahead.target(later, None), torch.ones(32, dtype=torch.bool))
        loss.backward()
        self.assertIsNone(later.grad)
        self.assertGreater(float(agent.net.encoder.ball_encoder.fc1.weight.grad.abs().sum()), 0)

    def test_the_diffusion_transformer(self):
        """Of a moment with two possible futures it imagines one or the other, for each horizon the right ones. Without noise it only knows their mean."""
        from model.foresee import Dit
        torch.manual_seed(0)
        now, both = torch.randn(8, 5, 64), torch.nn.functional.layer_norm(torch.randn(3, 8, 5, 64), (64,))
        both[:, :, 1:] = both[:, :, :1]  # what one entity does fits what the others do
        found = {}
        for noisy in True, False:
            dit = Dit(64, False, (4, 8, 15), noisy, blocks=1)
            optim = torch.optim.AdamW(dit.parameters(), 3e-3)
            for step in range(300):
                k, row, side = torch.randint(3, (256,)), torch.randint(8, (256,)), torch.randint(2, (256,)) * 2. - 1
                optim.param_groups[0]["lr"] = 3e-3 * (1 - step / 300)
                loss = dit.loss(now[row], k, None, (both[k, row] * side[:, None, None]).unbind(1), torch.ones(256, dtype=torch.bool))
                optim.zero_grad()
                loss.backward()
                optim.step()
            k, row = torch.arange(3).repeat_interleave(8 * 50), torch.arange(8).repeat(3 * 50)
            found[noisy] = (dit.imagine(now[row], k) * both[k, row]).mean(2)  # 1: exactly the one future, -1: the other
        self.assertGreater(float((found[True].abs() > .7).float().mean()), .9)
        each = (found[True][:, 0] > 0).view(3, 50, 8).float().mean(1)
        self.assertGreater(float(each.min()), .1)
        self.assertLess(float(each.max()), .9)
        self.assertGreater(float((found[True].sign() == found[True][:, :1].sign()).float().mean()), .95)
        self.assertLess(float(found[False].abs().mean()), .1)

    def test_the_diffusion_transformer_teaches_the_network(self):
        """The network that looks at now learns from it, the later moment gets no gradient, and rows without one count nothing."""
        from model.foresee import Agent
        for kind in "dit", "dit-plain":
            for told in True, False:
                agent = Agent(64, 1, kind, told, times=(4, 8, 15))
                torch.nn.init.normal_(agent.ahead.out[0].weight)  # it starts at zero, and then nothing passes it in the first step
                x, k, pressed, known = torch.randn(32, 234), torch.randint(3, (32,)), torch.rand(32, 2, 15, 8), torch.arange(32) < 20
                later = torch.randn(32, 5, 64, requires_grad=True)
                tokens = agent.tokens(x)
                tokens.retain_grad()
                agent.ahead.loss(tokens, k, pressed, agent.ahead.target(later, None), known).backward()
                self.assertIsNone(later.grad)
                self.assertGreater(float(agent.net.encoder.ball_encoder.fc1.weight.grad.abs().sum()), 0)
                self.assertTrue((tokens.grad[:20].abs().sum((1, 2)) > 0).all())
                self.assertEqual(float(tokens.grad[20:].abs().sum()), 0)

    def test_hidden_as_in_training(self):
        from every_play import tell
        x = torch.randn(16, 234)
        self.assertTrue(torch.equal(self.P.hide(x), tell(x, torch.full((16,), -1), torch.full((16,), -1), air=False)))

    def test_all_of_it_and_going_on(self):
        for kind, rival, times in ("", False, AHEAD), ("latents", False, AHEAD), ("inputs", False, (3,)), ("latents", True, (4, 30)), ("", True, AHEAD), ("dit", False, (4, 15, 45, 90, 150)), ("dit-plain", False, (4,)):
            agent = self.P.new_agent(self.games, 0, width=64, blocks=1, foresee=kind, rival=rival, times=times)
            guess = {"rival": .5} if rival else {}
            bot, log = self.P.copy(agent, self.games, 10, 1e-3, size=128, unseen=self.games, say=lambda s: None, **guess)
            self.assertEqual("rival" in log[0], rival)
            path = Path(self.tmp.name) / f"bot{kind}{rival}.pt"
            self.P.save(bot, path)
            bot, _ = self.P.load(path)
            before = {k: v.clone() for k, v in bot.state_dict().items()}
            practice = self.P.Practice(bot, matches=8, length=32, size=128, weight=1. if kind else 0., critic_first=1, **guess)
            first = practice.learn()
            self.assertEqual(first["decisions"], 0)
            changed = {name for name, v in bot.state_dict().items() if not torch.equal(v, before[name])}
            self.assertEqual({name for name in before if name.startswith("critic.")} - {"critic.0.scores.bias"}, changed)  # that one does nothing in a softmax
            out = practice.learn()
            self.assertEqual(out["decisions"], 8 * 2 * 32)
            state = practice.state()
            again = self.P.Practice(self.P.load(path)[0], matches=8, length=32, size=128, weight=1. if kind else 0., critic_first=1, **guess)
            again.go_on(state)
            self.assertEqual(again.learn()["decisions"], 2 * 8 * 2 * 32)
            goals = self.P.duel(bot, bot, 4, steps=60)
            self.assertEqual(goals.shape, (4, 2))

    def test_a_critic_with_classes(self):
        """It learns the mean of returns that are 1 or -1, a return comes back out of its classes, and PPO changes such a critic and goes on with it."""
        from model.foresee import Agent, as_classes, middles
        returns = torch.linspace(-1, 1, 41)
        odds = as_classes(returns, 51)
        np.testing.assert_allclose(odds.sum(1), 1, atol=1e-5)
        np.testing.assert_allclose((odds * middles(51)).sum(1), returns, atol=5e-3)
        torch.manual_seed(0)
        agent = Agent(64, 1).judge_as(51, True)
        tokens, came = torch.randn(2, 5, 64) * 20, torch.tensor([1.] * 3 + [-1.] + [-1.] * 3 + [1.])
        self.assertLess(float(agent.worth(tokens).abs().max()), .05)
        optim = torch.optim.Adam([*agent.critic.parameters(), *agent.steady.parameters()], 1e-3)
        for _ in range(300):
            optim.zero_grad()
            agent.misjudged(tokens.repeat_interleave(4, 0), came).backward()
            optim.step()
        np.testing.assert_allclose(agent.worth(tokens).detach(), (.5, -.5), atol=.05)
        for classes, steady in (51, False), (0, True), (51, True):
            bot = self.P.new_agent(self.games, 0, width=64, blocks=2)
            old = {k: v.clone() for k, v in bot.state_dict().items() if not k.startswith(("critic", "steady"))}
            x = self.games.batch(torch.arange(50))[0]
            moves = bot(x)
            bot.judge_as(classes, steady)
            self.assertTrue(torch.equal(bot(x), moves))
            practice = self.P.Practice(bot, matches=8, length=32, size=128, critic_first=1, check=1)
            self.assertEqual(practice.unit, 1 if classes else practice.returns.size)
            before = {k: v.clone() for k, v in bot.state_dict().items()}
            out = practice.learn()
            self.assertTrue(all(torch.equal(bot.state_dict()[k], v) for k, v in old.items()))
            self.assertTrue(all(not torch.equal(bot.state_dict()[k], before[k]) for k in before if k.startswith(("critic.1", "steady"))))
            self.assertGreater(out["spread"], 1)
            self.assertEqual(set(out["asleep"]), {"policy", "critic", "ffn"})
            practice.learn()
            path = Path(self.tmp.name) / f"judge{classes}{steady}.pt"
            self.P.save(bot, path)
            again, _ = self.P.load(path)
            tokens = bot.tokens(x)
            self.assertTrue(torch.equal(again.worth(tokens), bot.worth(tokens)))

    def test_units_that_never_wake(self):
        bot = self.P.new_agent(self.games, 0, width=64, blocks=2)
        practice = self.P.Practice(bot, matches=8, length=32, size=128)
        x = self.games.batch(torch.arange(100))[0]
        self.assertLess(practice.worn(x)["asleep"]["policy"], .1)
        with torch.no_grad():
            bot.net.transformer.policy.fc1.bias[:64] = -1000  # half of them
        self.assertGreaterEqual(practice.worn(x)["asleep"]["policy"], .5)

    def test_the_big_picture(self):
        """What a row turns into is the mean over the right stretch of the future, or a goal of the right side. Bots can learn it, and PPO leaves it alone."""
        import foresee_kinds as K
        rng = np.random.default_rng(0)
        end = np.repeat([199, 399], 200)
        z = torch.from_numpy(rng.normal(size=(100, 5)).astype(np.float32))
        mean, there = K.means(K.summed(z), torch.from_numpy(end), torch.arange(400))
        for i in rng.integers(400, size=60):
            for h, (after, wide) in enumerate(zip(K.AFTER, K.WIDE)):
                self.assertEqual(bool(there[i, h]), i + after + wide <= end[i])
                if there[i, h]:
                    rows = [j for j in range(i + after - wide, i + after + wide + 1) if j % K.EVERY == 0]
                    self.assertLess(float((mean[i, h] - z[[j // K.EVERY for j in rows]].mean(0)).abs().max()), 1e-5)

        folder = Path(tempfile.mkdtemp(dir=self.tmp.name))
        for file in Path(self.tmp.name).glob("*.npy"):
            np.save(folder / file.name, np.load(file))
        inputs, game, player = (np.load(folder / f"{name}.npy") for name in ("inputs", "game", "player"))
        for i in np.flatnonzero(np.load(folder / "row.npy") == 399):  # player 0 scores in the even games, player 1 in the odd ones
            x = inputs[i].astype(np.float32)
            goal = np.array([0, 5200 if player[i] == game[i] % 2 else -5200, 300]) - x[:3] * (4096, 6000, 2044)
            inputs[i, 48:51] = np.array([goal @ x[9:12], goal @ np.cross(x[12:15], x[9:12]), goal @ x[12:15]]) / 5120
        np.save(folder / "inputs.npy", inputs)
        agent = self.P.new_agent(self.games, 0, width=64, blocks=1, far=8)
        with self.assertRaises(ValueError):
            self.P.copy(agent, self.games, 1, 1e-3, size=128, far=1.)
        self.P.save(agent, folder / "teacher.pt")
        before, sys.argv = sys.argv, ["", str(folder / "teacher.pt"), str(folder), "--kinds", "8", "--device", "cpu"]
        try:
            K.main()
        finally:
            sys.argv = before
        kinds, row = np.load(folder / "far.npz")["kinds"], np.load(folder / "row.npy")
        self.assertTrue(((kinds[row == 100] >= 0) & (kinds[row == 100] < 8)).all())
        self.assertEqual(kinds[row == 390].tolist(), [[8 if p == g % 2 else 9] * 3 for g, p in zip(game[row == 390], player[row == 390])])
        games = self.P.Games([folder], "cpu", far="goals")
        self.assertEqual(sorted(games.far.unique().tolist()), [0, 1, 2])
        self.assertTrue(torch.equal(games.far == 2, torch.from_numpy(kinds) == 9))
        _, log = self.P.copy(self.P.new_agent(games, 0, width=64, blocks=1, far=1), games, 60, 3e-3, size=128, far=1., anywhere=.5, say=lambda s: None)
        self.assertLess(log[-1]["far"], .8 * log[0]["far"])
        games = self.P.Games([folder], "cpu")
        bot, log = self.P.copy(agent, games, 60, 3e-3, size=128, far=1., say=lambda s: None)
        self.assertLess(log[-1]["far"], .8 * log[0]["far"])
        was = {k: v.clone() for k, v in bot.far.state_dict().items()}
        self.P.Practice(bot, matches=8, length=32, size=128, critic_first=0).learn()
        self.assertTrue(all(torch.equal(v, was[k]) for k, v in bot.far.state_dict().items()))

    def test_an_eye_of_its_own(self):
        """A critic with its own network: neither it nor the predictor can reach the moves, both do learn, and it can be saved and go on."""
        agent = self.P.new_agent(self.games, 0, width=64, blocks=1, foresee="latents")
        agent.look()
        x = torch.randn(16, 234)
        z = agent.tokens(x)
        self.assertTrue(torch.equal(z, agent.seen(x, z)))  # it starts as a copy
        odds = agent(x)
        path = Path(self.tmp.name) / "eye.pt"

        def practice(bot):
            return self.P.Practice(bot, matches=8, length=32, size=128, weight=1., critic_first=1, warm=True)
        p = practice(agent)
        before = {k: v.clone() for k, v in agent.state_dict().items()}
        p.learn()
        self.assertTrue(torch.equal(odds, agent(x)))  # the critic's first rounds
        after = agent.state_dict()
        for part in ("eye.", "critic.", "ahead."):
            self.assertTrue(any(not torch.equal(after[k], before[k]) for k in after if k.startswith(part)), part)
        z = agent.tokens(x)
        seen = agent.seen(x, z)
        agent.zero_grad(set_to_none=True)
        k, there = torch.zeros(16, dtype=torch.long), torch.ones(16, dtype=torch.bool)
        (agent.ahead.loss(seen, k, torch.zeros(16, 2, 15, 8), agent.ahead.target(seen, None), there) + agent.worth(seen).sum()).backward()
        self.assertTrue(all(w.grad is None for w in agent.net.parameters()))
        p.learn()
        self.assertFalse(torch.equal(odds, agent(x)))  # PPO does move them
        self.P.save(agent, path)
        bot, _ = self.P.load(path)
        self.assertTrue(torch.equal(bot(x), agent(x)))
        again = practice(bot)
        again.go_on(p.state())
        self.assertEqual(again.learn()["decisions"], 2 * 8 * 2 * 32)
        self.assertEqual([group["lr"] for group in again.optim.param_groups][1], again.critic_lr)

    def test_a_small_critic_for_a_big_bot(self):
        """The critic's network can have another size, a start of its own, and knows the scale of the inputs from the bot that it comes from."""
        big, small = (self.P.new_agent(self.games, i, width=width, blocks=blocks, foresee="latents") for i, (width, blocks) in enumerate(((128, 2), (64, 1))))
        x = torch.randn(16, 234)
        odds = big(x)
        big.look(small)
        self.assertTrue(torch.equal(odds, big(x)))
        self.assertTrue(torch.equal(big.seen(x, None), small.tokens(x)))
        practice = self.P.Practice(big, matches=8, length=32, size=128, weight=1., critic_first=1, warm=True)
        practice.learn()
        self.assertTrue(torch.equal(odds, big(x)))
        practice.learn()
        self.assertFalse(torch.equal(odds, big(x)))
        path = Path(self.tmp.name) / "small_critic.pt"
        self.P.save(big, path)
        again = self.P.load(path)[0]
        self.assertTrue(torch.equal(again.worth(again.seen(x, None)), big.worth(big.seen(x, None))))

    def test_a_phase_of_its_own(self):
        """With phase=2 only every second round of PPO teaches to foresee, and it goes on in the same rhythm."""
        def practice():
            return self.P.Practice(self.P.new_agent(self.games, 0, width=64, blocks=1, foresee="latents"), matches=8, length=32, size=128, weight=1., critic_first=1, phase=2)
        first = practice()

        def rounds(p, n):
            out = []
            for _ in range(n):
                before = {name: v.clone() for name, v in p.agent.ahead.state_dict().items()}
                r = p.learn()
                taught = any(not torch.equal(v, before[name]) for name, v in p.agent.ahead.state_dict().items())
                self.assertEqual((r["ahead"] > 0, r["drift"] > 0), (taught, taught))
                out.append(taught)
            return out
        self.assertEqual(rounds(first, 4), [False, False, True, False])
        again = practice()
        again.agent.load_state_dict(first.agent.state_dict())
        again.go_on(first.state())
        self.assertEqual(rounds(again, 2), [True, False])

    def test_prepared_before_ppo(self):
        """The first rounds that prepare teach the whole network, at moves that stay the start bot's, and the next ones are plain PPO."""
        agent = self.P.new_agent(self.games, 0, width=64, blocks=1, foresee="latents")
        practice = self.P.Practice(agent, matches=8, length=32, size=128, weight=1., critic_first=5, phase=10 ** 6, prepare=4, hold=10.)
        before = {k: v.clone() for k, v in agent.state_dict().items()}
        log = [practice.learn() for _ in range(5)]
        self.assertEqual([r["drift"] > 0 for r in log], [False] + [True] * 4)
        self.assertLess(log[-1]["ahead"], log[1]["ahead"])
        self.assertEqual(log[-1]["decisions"], 0)
        self.assertFalse(torch.equal(before["net.encoder.ball_encoder.fc1.weight"], agent.state_dict()["net.encoder.ball_encoder.fc1.weight"]))
        self.assertLess(log[-1]["drift"], .05)
        after = practice.learn()
        self.assertEqual((after["decisions"], after["ahead"], after["drift"]), (8 * 2 * 32, 0, 0))


if __name__ == "__main__":
    unittest.main(verbosity=2)
