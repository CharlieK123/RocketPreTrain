"""python -m pytest test_errand.py   (or: python test_errand.py)"""
import sys
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]
import errand

PAD = 18  # a full tank halfway down one side


def rows(way, boost, start=100):
    """Prepared inputs of one car that drives along `way` (field units), facing +y, everything else at rest."""
    from bc_loader import IS_BIG, PAD_XY
    n, x = len(way), np.zeros((len(way), 234), np.float32)
    x[:, 0], x[:, 1], x[:, 2] = way[:, 0] / 4096, way[:, 1] / 6000, 17 / 2044
    x[:, 10], x[:, 14], x[:, 15], x[:, 16] = 1, 1, boost, 1
    pads = np.zeros((n, 34, 5), np.float32)
    pads[..., 0] = IS_BIG
    d = PAD_XY[None] - way[:, None]
    pads[..., 2], pads[..., 3] = d[..., 1] / 5120, RIGHT * d[..., 0] / 5120
    x[:, 64:] = pads.reshape(n, 170)
    x[:, 20:22] = np.stack([(-5120 - way[:, 1]) / 5120, RIGHT * -way[:, 0] / 5120], 1)
    x[:, 23:25] = np.stack([(5120 - way[:, 1]) / 5120, RIGHT * -way[:, 0] / 5120], 1)
    x[:, 26:28] = x[:, 48:50] = np.stack([(3000 - way[:, 1]) / 5120, RIGHT * -way[:, 0] / 5120], 1)
    return x, np.arange(start, start + n), np.zeros(n, np.int64)


# "right" of a car that faces +y in the project's inputs: cross(up, forward) = (0,0,1) x (0,1,0) = (-1,0,0)
RIGHT = -1


def drive(speed=80, n=80, boost=.2):
    """Straight to the tank, full on arrival."""
    from bc_loader import PAD_XY
    goal = np.asarray(PAD_XY[PAD], np.float32)
    way = goal + np.stack([np.zeros(n), -speed * np.arange(n - 11, -11, -1)], 1).astype(np.float32)
    b = np.full(n, boost, np.float32)
    b[n - 11:] = 1
    x, row, view = rows(way, b)
    x[n - 11:, errand.PADS + 5 * PAD + 1] = 1 - np.arange(11) / 150  # the pad is empty for 10 seconds
    return x, row, view


def test_labels():
    x, row, view = drive()
    got = errand.labels(x[:, :2], x[:, 15], row, view)
    pick = int(np.flatnonzero(x[:, 15] > .5)[0])
    assert (got[pick - 45:pick] == PAD).all() and (got[:pick - 45] == -1).all() and (got[pick:] == -1).all()
    # Any order, and another perspective of the same rows that never fills up.
    x2 = np.concatenate([x, x])
    x2[len(x):, 15] = .2
    r2, v2 = np.concatenate([row, row]), np.repeat([0, 1], len(x))
    mix, back = np.random.default_rng(0).permutation(len(x2)), np.empty(len(x2), np.int8)
    back[mix] = errand.labels(x2[mix, :2], x2[mix, 15], r2[mix], v2[mix])
    assert (back[:len(x)] == got).all() and (back[len(x):] == -1).all()


def test_labels_stop_at_gaps_and_small_pads():
    x, row, view = drive()
    pick = int(np.flatnonzero(x[:, 15] > .5)[0])
    cut = np.where(np.arange(len(row)) < pick - 10, row - 5, row)  # a kick-off in between
    got = errand.labels(x[:, :2], x[:, 15], cut, view)
    assert (got[pick - 10:pick] == PAD).all() and (got[:pick - 10] == -1).all()
    small = np.where(np.arange(len(row)) < pick, .2, .32)  # a small pad gives 12
    assert (errand.labels(x[:, :2], small, row, view) == -1).all()


def test_tell():
    x, _, _ = drive()
    x[:, 6:9] = .3
    out = errand.tell(x, np.full(len(x), PAD))
    assert (x[:, 6] == np.float32(.3)).all()  # the original stays as it is
    d = 80 * np.arange(len(x) - 11, 0, -1)
    assert np.allclose(out[:len(d), 7], 1 / (1 + d / 2000), atol=1e-4) and np.allclose(out[:len(d), 6], 0, atol=1e-4)
    assert (out[:, 8] == 0).all() and np.array_equal(np.delete(out, errand.FREE, 1), np.delete(x, errand.FREE, 1))
    assert (errand.tell(x, np.full(len(x), -1))[:, 6:9] == 0).all()
    both = errand.tell(torch.from_numpy(x), torch.full((len(x),), PAD))
    assert np.allclose(both.numpy(), out)


def test_tell_and_mirror():
    """The project's left-right mirror after `tell` gives what `tell` gives for the mirrored tank."""
    try:
        from model.mirror import Mirror
    except ImportError:
        return print("model/mirror.py isn't here, skipped")
    from bc_loader import PAD_XY, load_action_table
    mirror = Mirror(load_action_table(), PAD_XY)
    x = torch.from_numpy(rows(np.random.default_rng(1).uniform(-3000, 3000, (50, 2)).astype(np.float32), .3)[0])
    split = lambda q: q.split([26, 22, 9, 7, 170], 1)
    told = torch.cat([q.float() for q in mirror.image(split(errand.tell(x, torch.full((50,), PAD))))], 1)
    other = errand.tell(torch.cat([q.float() for q in mirror.image(split(x))], 1), torch.full((50,), int(mirror.pad[PAD])))
    assert torch.allclose(told, other, atol=1e-5)


def test_net_and_rule():
    x, _, _ = drive(n=60, boost=.1)
    net = errand.ErrandNet.load()
    with torch.inference_mode():
        odds = net(torch.from_numpy(x)).softmax(1).numpy()
        spun = x.copy()
        spun[:, 6:9], spun[:, [57, 60, 61, 63]] = .7, .5
        assert np.allclose(net(torch.from_numpy(spun)).softmax(1).numpy(), odds, atol=1e-5)  # blind to turn rate and clock
    which = 1 + int(np.flatnonzero(errand._pads()[0] == PAD)[0])
    pick = int(np.flatnonzero(x[:, 15] > .5)[0])
    print("odds of the right tank 2, 1 and 0.5 seconds before:", odds[[pick - 30, pick - 15, pick - 8], which].round(2))
    assert odds[pick - 8, which] > .5
    rule, seen = errand.Errands(net), []
    for i in range(len(x)):
        seen.append(rule(x[i:i + 1], np.array([i == 0]))[0])
    assert seen[0] == -1 and PAD in seen[:pick] and seen[pick] != PAD  # not at a kick-off, on the way, over once it's full
    near = x[pick - 5:pick - 4]
    assert rule(near, [False])[0] == PAD and rule(near, [True])[0] == -1  # a kick-off ends it
    assert rule(torch.from_numpy(near), torch.tensor([False])).tolist() == [PAD]


if __name__ == "__main__":
    for name, test in list(globals().items()):
        if name.startswith("test_"):
            test()
            print("ok", name)
