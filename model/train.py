import time
from pathlib import Path
import torch
import torch.nn.functional as F

from loader import build_obs_loader


def Optimise(
    epochs,
    minibatch_size,
    shards,
    model,
    device="cuda",
    compile_model=False,
    log_every=10,
    checkpoint_prefix="checkpoint",
    label_version="v2"
):
    for epoch in range(1, epochs + 1):
        path = Path(f"{checkpoint_prefix}_{epoch}.pt")
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite checkpoint: {path}. Use a new checkpoint prefix or move the old run first.")

    device = torch.device(device)
    using_cuda = device.type == "cuda"

    torch.set_float32_matmul_precision("high")

    model = model.to(device)
    model.train()

    use_bf16 = using_cuda and torch.cuda.is_bf16_supported()

    if compile_model:
        model.compile(mode="default")

    optim = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4,
        eps=1e-5,
        weight_decay=0.01,
        fused=using_cuda
    )

    print(
        f"BF16: {use_bf16} | "
        f"Compiled: {compile_model} | "
        f"Fused AdamW: {using_cuda}"
    )

    for epoch in range(epochs):

        loader = build_obs_loader(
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

        for step, batch in enumerate(loader):

            targets = batch.top1
            topk_ids = batch.topk_ids
            topk_probs = batch.soft_target_probs

            optim.zero_grad(set_to_none=True)

            # Mixed precision forward pass
            with torch.autocast(
                device_type=device.type,
                dtype=torch.bfloat16,
                enabled=use_bf16
            ):
                logits = model(*batch.objects)

            # FP32 soft cross-entropy
            log_probs = F.log_softmax(logits.float(), dim=-1)
            selected = log_probs.gather(-1, topk_ids)
            loss = -(topk_probs * selected).sum(-1).mean()

            # Backpropagation
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=1.0
            )

            optim.step()

            # Accumulate statistics on GPU
            with torch.no_grad():
                B = targets.shape[0]

                total_loss += loss.detach() * B
                total_correct += (
                    logits.argmax(dim=-1) == targets
                ).sum()
                total_samples += B

            # Synchronize only when logging
            if (step + 1) % log_every == 0:

                avg_loss = total_loss.item() / total_samples
                accuracy = 100 * total_correct.item() / total_samples
                throughput = total_samples / (time.perf_counter() - start)

                print(
                    f"Epoch {epoch + 1} | "
                    f"Step {step + 1:,} | "
                    f"Loss: {avg_loss:.4f} | "
                    f"Acc: {accuracy:.2f}% | "
                    f"{throughput:,.0f} samples/s"
                )

        path = Path(f"{checkpoint_prefix}_{epoch + 1}.pt")
        temporary = path.with_suffix(".pt.part")
        torch.save({
            "epoch": epoch + 1,
            "model": model.state_dict(),
            "optimizer": optim.state_dict(),
            "idm_version": label_version
        }, temporary)
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite {path}")
        temporary.rename(path)
        print(f"Saved {path}", flush=True)

    return model