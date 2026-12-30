import argparse
import torch
import torch.nn as nn

from loader import BackblazeLoader
from model.modules import EntityEncoder
from model.transformer import Transformer
from model.train import Optimise


class Model(nn.Module):
    def __init__(self, action_space=279, sight=False, fine=False, width=256, ffn="shared", blocks=8, attention="shared", fitted_inputs=False):
        """sight: also sees where the ball is going, and the moment from the field (model/sight.py). Call scale_to before training.
        fine: with sight, also both cars and the ball magnified.
        width: numbers per token. A head of attention always has 64 of them, so a wider network has more heads.
        ffn: whether the entities share their feed-forward networks (ffn_of in model/modules.py). first3: both cars and the ball
        have one together in the first 3 blocks, and each its own in the others.
        attention: own gives each entity queries, keys, values and an output of its own.
        fitted_inputs: with fine, the tokens get exactly what those of model/entity.py get (EntityEncoder)."""
        super().__init__()

        self.encoder = EntityEncoder(
            dim=width,
            hidden_size=width,
            sight=sight,
            fine=fine,
            fitted=fitted_inputs
        )

        self.transformer = Transformer(
            dim=width,
            num_blocks=blocks,
            att_heads=width // 64,
            ffn_hidden=4 * width,
            pool_heads=4,
            policy_hidden=2 * width,
            action_space=action_space,
            drop=0.0,
            ffn=ffn,
            attention=attention
        )

    def scale_to(self, rows):
        """Mean and spread of all it sees, from some training rows [n, 234]."""
        self.encoder.sight.scale_to(rows)
        return self

    def forward(self, *objects):
        x = self.encoder(*objects)
        return self.transformer(x)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--idm", choices=("v2", "v4"), default="v4")
    p.add_argument("--epochs", type=int, default=7)
    p.add_argument("--prepare-only", action="store_true")
    p.add_argument("--data", default="data")
    a = p.parse_args()
    if a.epochs < 1:
        p.error("--epochs must be positive")
    # Runs before the orientation fix are checkpoint_v4_* and checkpoint_v2_new_*.
    prefix = f"checkpoint_{a.idm}_orientfix"

    if not torch.cuda.is_available() and not a.prepare_only:
        raise RuntimeError("CUDA is unavailable")

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Model().to(device)

    print(f"Device: {torch.cuda.get_device_name() if device == 'cuda' else 'CPU'} | IDM {a.idm.upper()}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Verify the model works before downloading anything
    with torch.no_grad():
        dummy = [
            torch.zeros(2, size, device=device)
            for size in (26, 22, 9, 7, 170)
        ]
        assert model(*dummy).shape == (2, 279)

    # Same ten shards and identical prepared observations as the V2 experiment.
    b2 = BackblazeLoader(root=a.data)
    if a.idm == "v4":
        # V4 labels overlay the V2-prepared observations, so those must exist first.
        b2.prepare_shards(rank="gc", indices=range(10), workers=4)
        shards = b2.prepare_v4_shards(rank="gc", indices=range(10), workers=2)
    else:
        shards = b2.prepare_shards(rank="gc", indices=range(10), workers=4)

    print(f"Training samples: {sum(s.rows for s in shards):,}")

    if a.prepare_only:
        return

    # Start fresh, not from a V2 checkpoint.
    Optimise(
        epochs=a.epochs,
        minibatch_size=2048,
        shards=shards,
        model=model,
        device=device,
        checkpoint_prefix=prefix,
        label_version=a.idm
    )


if __name__ == "__main__":
    main()
