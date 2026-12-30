"""Show a bot part of its training rows in the left-right mirror, inputs and moves alike.

Rocket League is the same game in a mirror, so every human row is worth two. Use it on the batch, before the
forward pass:

    mirror = Mirror(actions_279, PAD_XY, device)
    objects, ids, probs = mirror(batch.objects, batch.topk_ids, batch.soft_target_probs)

In play nothing changes, unless the bot is asked through BothViews.
"""
import torch

# Inputs that point sideways and change sign: own car, other car, ball, one boost pad.
SIDEWAYS = (0, 4, 6, 8, 9, 12, 21, 24), (1, 4, 6, 8, 10, 13), (1, 4, 6, 8), (), (3,)
SIZES = 26, 22, 9, 7, 170
# throttle, steer, pitch, yaw, roll, jump, boost, handbrake
CONTROLS = 1, -1, 1, -1, -1, 1, 1, 1


class Mirror:
    def __init__(self, table, pads, device="cpu", near=.65, least=.9):
        """near: how far (summed over the controls) a move may be from its true mirror image.
        A row stays as it is when less than `least` of its label has a mirror image."""
        table = torch.as_tensor(table, dtype=torch.float32)
        pads = torch.as_tensor(pads, dtype=torch.float32)[:, :2]
        gap = torch.cdist(table * torch.tensor(CONTROLS), table, p=1)
        self.move = gap.argmin(1).to(device)
        self.has_image = (gap.min(1).values <= near).to(device)
        gap = torch.cdist(pads * torch.tensor([-1., 1.]), pads)
        if gap.min(1).values.max() > 1:
            raise ValueError("The boost pads are not symmetric")
        self.pad = gap.argmin(1).to(device)
        self.least = least
        self.sign = []
        for size, sideways in zip(SIZES, SIDEWAYS):
            sign = torch.ones(5 if size == 170 else size)
            sign[list(sideways)] = -1
            self.sign.append(sign.to(device))

    def image(self, objects):
        out = [x * s.to(x.dtype) for x, s in zip(objects[:4], self.sign)]
        pads = objects[4].reshape(-1, 34, 5)[:, self.pad] * self.sign[4].to(objects[4].dtype)
        return (*out, pads.reshape(objects[4].shape))

    def __call__(self, objects, ids, probs, share=.5, generator=None, later=None, chosen=None):
        """later: numbers and odds of the moves that follow [rows, n, some]. Then they come back too, without odds where a move has no mirror image.
        chosen [rows, 1]: which rows, instead of a share of them by chance."""
        found = probs * self.has_image[ids]
        total = found.sum(-1, keepdim=True)
        if chosen is None:
            chosen = torch.rand(len(ids), 1, device=ids.device, generator=generator) < share
        chosen = chosen & (total > self.least * probs.sum(-1, keepdim=True))
        objects = tuple(torch.where(chosen, m, x) for m, x in zip(self.image(objects), objects))
        out = (objects, torch.where(chosen, self.move[ids].to(ids.dtype), ids),
               torch.where(chosen, found / total.clamp_min(1e-9), probs))
        if later is None:
            return out
        (ids, probs), chosen = later, chosen[:, None]
        return *out, (torch.where(chosen, self.move[ids].to(ids.dtype), ids), torch.where(chosen, probs * self.has_image[ids], probs))


class BothViews:
    """A finished network that is asked about every row and about its mirror image. The mean of the two log odds decides.

    A network that has learned from mirrored rows still judges the two views differently. Together they are right more
    often than either, without any training, for twice the computing time."""

    def __init__(self, model, mirror):
        self.model, self.mirror = model, mirror

    def __call__(self, *objects):
        here = self.model(*objects).float().log_softmax(-1)
        there = self.model(*self.mirror.image(objects)).float().log_softmax(-1)[:, self.mirror.move]
        return (here + torch.where(self.mirror.has_image, there, here)) / 2
