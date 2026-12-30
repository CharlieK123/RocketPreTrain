import copy
import time
from pathlib import Path
import torch
import torch.nn.functional as F

from loader import OBJ_LENGTHS, _publish, build_obs_loader
from model.modules import SplitFFN
from model.muon import Muon

LATER = .5  # what the moves after this one count, all together, next to this one, where a batch has them
PULL = .01  # what a SplitFFN pays for an own part as large as the shared one, next to the loss of about 3


def drawn(ids, odds):
    """For each row one of its moves, as likely as its label says. Where it has none, any."""
    return ids.gather(-1, torch.multinomial(odds.flatten(0, -2) + 1e-9, 1).view(*ids.shape[:-1], 1))[..., 0]


class Through(torch.nn.Module):
    """A network to record as a CUDA graph. The network itself stays as it is, for batches of another size."""

    def __init__(self, net):
        super().__init__()
        self.net = net

    def forward(self, *objects):
        return self.net(*objects)


def Optimise(
    epochs,
    minibatch_size,
    shards,
    model,
    device="cuda",
    compile_model=False,
    log_every=10,
    checkpoint_prefix="checkpoint",
    label_version="v2",
    average=0.0,
    mirror=False,
    lr=3e-4,
    go_on=None,
    rate=None,
    muon=False,
    about=None,
    hold=False,
    record=False,
    one_go=False,
    card=False
):
    """shards: prepared shards, or a function that gives the batches of an epoch (remote/every_play.py).

    average: keep a running mean of the weights too, over this share of the steps so far. 0 for none.

    The learning rate never falls, so the last weights still jump around with every batch. The
    mean doesn't. It is saved next to them, as "average", and has no effect on the training.

    mirror: show a random half of every batch in the mirror, left and right swapped in the inputs
    and the moves. It keeps a long training from learning the games by heart.

    go_on: a checkpoint of an earlier training, which goes on after its last epoch with the same weights,
    optimiser and running mean. `epochs` counts from the start of that training.

    rate: what the learning rate is multiplied by, a function of the rows seen so far. None keeps it steady.

    muon: Muon for all weight matrices, AdamW only for biases and scales (model/muon.py). It wants a higher lr that
    falls: small networks were best with one that starts at 1e-2 and ends at a fiftieth of that.

    about: a dictionary that goes into every checkpoint as well, for what else the bot needs in play.

    hold: for a short training that teaches a finished bot something new. In rows with batch.held the bot learns the odds
    that it had before this training, not the move of the row. That keeps the rest of its play as it was. Every batch
    needs heat, held and weight.

    Three ways to go faster that change nothing but rounding. How much each wins depends on the card (remote/faster.py):
    compile_model: True or "reduce-overhead", for torch.compile. It needs triton, which PyTorch for Windows doesn't bring:
    faster.bring_triton gets it. Whatever else this program has compiled is compiled again when it's next used.
    record: the network's way there and back as two CUDA graphs, which the processor starts with one call each.
    one_go: Muon turns the matrices of all shapes together.
    Batches of another size than minibatch_size go through the plain network.

    card: a fourth way, for the networks of model/entity.py. The whole step from the inputs to the running mean, one recorded job of kernels of our own
    (model/card.py). Smaller batches than minibatch_size go through it as well. Or a dictionary of what else its Learner is told.
    """
    if hold and go_on:
        raise ValueError("hold is for a new training, not for one that goes on")
    if card and (hold or compile_model or record or not muon):
        raise ValueError("card needs Muon, and goes neither with hold nor with compile_model or record")
    saved = torch.load(go_on, map_location="cpu", weights_only=True) if go_on else {"epoch": 0}
    first = saved["epoch"]

    for epoch in range(first + 1, epochs + 1):
        path = Path(f"{checkpoint_prefix}_{epoch}.pt")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite checkpoint: {path}. Use a new checkpoint prefix or move the old run first.")

    device = torch.device(device)
    using_cuda = device.type == "cuda"

    torch.set_float32_matmul_precision("high")

    model = model.to(device)
    before = copy.deepcopy(model).eval().requires_grad_(False) if hold else None
    model.train()

    use_bf16 = using_cuda and torch.cuda.is_bf16_supported()

    split = [part for part in model.modules() if isinstance(part, SplitFFN)]
    if record and (compile_model or split):
        raise ValueError("record goes neither with compile_model nor with a network that has a SplitFFN")
    fast = model
    if compile_model:
        torch.compiler.reset()  # a training in pieces compiles a new network for each. PyTorch gives up after a few that share their code
        fast = torch.compile(model, mode=compile_model if isinstance(compile_model, str) else "default")
    if record:
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16, cache_enabled=False):
            fast = torch.cuda.make_graphed_callables(Through(model), tuple(torch.zeros(minibatch_size, n, device=device) for n in OBJ_LENGTHS))

    optim = Muon(model.parameters(), lr=lr, one_go=one_go) if muon else torch.optim.AdamW(
        model.parameters(),
        lr=lr,
        eps=1e-5,
        weight_decay=0.01,
        fused=using_cuda
    )

    print(
        f"BF16: {use_bf16} | "
        f"Compiled: {compile_model} | "
        + "Recorded | " * bool(record)
        + "Own kernels | " * bool(card)
        + ("Muon" if muon else f"Fused AdamW: {using_cuda}")
    )

    if mirror:
        from bc_loader import PAD_XY, load_action_table
        from model.mirror import Mirror
        in_mirror = Mirror(load_action_table(), PAD_XY, device)

    weights = list(model.parameters())
    mean, updates, rows = [w.detach().clone() for w in weights] if average else [], 0, 0

    if go_on:
        model.load_state_dict(saved["model"])
        optim.load_state_dict(saved["optimizer"])
        updates = int(saved["optimizer"]["state"][0]["step"])
        rows = updates * minibatch_size
        mean = [saved["average"][name].to(device) for name, _ in model.named_parameters()] if average else []

    if card:
        from model.card import Learner
        learner = Learner(model, minibatch_size, **{"half": torch.bfloat16 if use_bf16 else torch.float32, **(card if isinstance(card, dict) else {})})
        learner.take(optim, mean)
        if using_cuda:
            learner.record()

    for epoch in range(first, epochs):

        loader = shards(epoch) if callable(shards) else build_obs_loader(
            shards,
            batch_size=minibatch_size,
            epoch=epoch,
            shuffle=True,
            device=device,
            drop_last=compile_model
        )

        total_loss = torch.zeros((), device=device)
        total_correct = torch.zeros(
            (), dtype=torch.long, device=device
        )
        total_samples = 0

        start = time.perf_counter()

        def log(step):
            # Synchronizes, so only now and then
            print(
                f"Epoch {epoch + 1} | "
                f"Step {step + 1:,} | "
                f"Loss: {total_loss.item() / total_samples:.4f} | "
                f"Acc: {100 * total_correct.item() / total_samples:.2f}% | "
                f"{total_samples / (time.perf_counter() - start):,.0f} samples/s"
            )

        for step, batch in enumerate(loader):

            objects = batch.objects
            targets = batch.top1
            topk_ids = batch.topk_ids
            topk_probs = batch.soft_target_probs
            later, told = getattr(batch, "later", None), {}

            if mirror:
                objects, topk_ids, topk_probs, *turned = in_mirror(objects, topk_ids, topk_probs, later=later)
                later = turned[0] if turned else None
                targets = topk_ids.gather(-1, topk_probs.argmax(-1, keepdim=True)).squeeze(-1)

            if rate:
                for group in optim.param_groups:
                    group["lr"] = lr * rate(rows)
            rows += len(targets)

            if later:  # the network writes them too, and is told the moves before each as the person played them
                next_ids, next_odds = later
                there = next_odds.sum(-1).gt(1e-6).cummin(1).values
                told = {"said": torch.cat((drawn(topk_ids, topk_probs)[:, None], drawn(next_ids[:, :-1], next_odds[:, :-1])), 1)}

            if card:
                updates += 1
                lost, right = learner(torch.cat(objects, 1), topk_ids, topk_probs, optim.param_groups[0]["lr"], 1 / (1 + average * updates) if average else 0., later, **told)
                total_loss += lost
                total_correct += right.long()
                total_samples += len(targets)
                if (step + 1) % log_every == 0:
                    log(step)
                continue

            optim.zero_grad(set_to_none=True)

            # Mixed precision forward pass
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16
            ):
                if len(targets) == minibatch_size:
                    if compile_model == "reduce-overhead":
                        torch.compiler.cudagraph_mark_step_begin()
                    logits = fast(*objects, **told)
                else:
                    logits = model(*objects, **told)

            if later:
                logits, next_logits = logits[0], logits[1:]

            # FP32 soft cross-entropy
            heat = getattr(batch, "heat", None)
            log_probs = F.log_softmax(logits.float() if heat is None else logits.float() / heat, dim=-1)
            selected = log_probs.gather(-1, topk_ids)
            losses = -(topk_probs * selected).sum(-1)
            if hold:
                held = batch.held
                with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                    old = before(*(values[held] for values in objects))
                losses[held] = -(F.softmax(old.float() / heat[held], dim=-1) * log_probs[held]).sum(-1)
                losses = losses * batch.weight
            loss = losses.mean()
            all_of_it = loss
            if later:
                chances = F.log_softmax(next_logits.float(), -1).transpose(0, 1).gather(-1, next_ids)
                missed = -(next_odds / next_odds.sum(-1, keepdim=True).clamp_min(1e-6) * chances).sum(-1)
                all_of_it = loss + LATER * (missed * there).mean()

            # Backpropagation
            (all_of_it + PULL * sum(part.size.sum() for part in split)).backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optim.step()

            # Accumulate statistics on GPU
            with torch.no_grad():
                if average:
                    updates += 1
                    torch._foreach_lerp_(mean, weights, 1 / (1 + average * updates))

                B = targets.shape[0]

                total_loss += loss.detach() * B
                total_correct += (
                    logits.argmax(dim=-1) == targets
                ).sum()
                total_samples += B

            if (step + 1) % log_every == 0:
                log(step)

        if card:
            learner.give(optim, mean)
        path = Path(f"{checkpoint_prefix}_{epoch + 1}.pt")
        temporary = path.with_suffix(".pt.part")
        saved = {
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "idm_version": label_version,
            **(about or {})
        }
        if average:
            names = (name for name, _ in model.named_parameters())
            saved["average"] = {**saved["model"], **dict(zip(names, mean))}
        torch.save(saved, temporary)
        _publish(temporary, path)
        print(f"Saved {path}", flush=True)

    return model