import torch
import torch.nn as nn

from loader import BackblazeLoader
from model.modules import EntityEncoder
from model.transformer import Transformer
from model.train import Optimise


class Model(nn.Module):
    def __init__(self):
        super().__init__()

        self.encoder = EntityEncoder(
            dim=256,
            hidden_size=256
        )

        self.transformer = Transformer(
            dim=256,
            num_blocks=8,
            att_heads=4,
            ffn_hidden=1024,
            pool_heads=4,
            policy_hidden=512,
            action_space=279,
            drop=0.0
        )

    def forward(self, *objects):
        x = self.encoder(*objects)
        return self.transformer(x)


def main():

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable")

    device = "cuda"
    model = Model().to(device)

    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")

    # Verify the model works before downloading anything
    with torch.no_grad():
        dummy = [
            torch.zeros(2, size, device=device)
            for size in (26, 22, 9, 7, 170)
        ]
        assert model(*dummy).shape == (2, 279)

    # Download and preprocess 10 shards
    b2 = BackblazeLoader(root="data")

    shards = b2.prepare_shards(
        rank="gc",
        indices=range(10),
        workers=4
    )

    print(f"Training samples: {sum(s.rows for s in shards):,}")

    # Begin training
    Optimise(
        epochs=30,
        minibatch_size=2048,
        shards=shards,
        model=model,
        device=device
    )


if __name__ == "__main__":
    main()