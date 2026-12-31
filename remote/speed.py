"""How fast this PC plays and learns with main.Model, with wider ones, with an FFN for each entity (ffn_test.py), with a small
version, 128 wide with 4 blocks, and with the quick networks for PPO (model/quick.py). On the graphics card also how much
of its memory the learning takes. It learns made-up moves and keeps nothing.

    python remote/speed.py                         # on the graphics card, then on one processor core, about 4 minutes
    python remote/speed.py --seconds 0 --device cpu    # a test
"""
import argparse
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE)]

AT_ONCE = {"cuda": (64, 1024, 2048), "cpu": (1, 64, 1024)}  # rows. It learns the largest number
WIDE = 384, 448, 512, 768, 1024


def main():
    import torch
    import torch.nn.functional as F
    from learned_kick_offs import rows
    from main import Model
    from model.modules import EntityEncoder
    from model.muon import Muon
    from model.quick import Quick
    from model.transformer import Transformer

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--seconds", type=float, default=2, help="for each number")
    p.add_argument("--device", choices=("cuda", "cpu"), help="only this one")
    args = p.parse_args()
    made = rows(max(map(max, AT_ONCE.values())))
    small = Model(sight=True, fine=True)
    small.encoder, small.transformer = EntityEncoder(128, 128, sight=True, fine=True), Transformer(128, 4, 4, 512, 4, 256, 279)
    networks = {"main.Model": Model(sight=True, fine=True), "own FFNs": Model(sight=True, fine=True, ffn="own"),
                "MLP first": Model(sight=True, fine=True, ffn="bodies_first"), "split FFNs": Model(sight=True, fine=True, ffn="split"),
                "first3": Model(sight=True, fine=True, ffn="first3"),
                **{f"{width} wide": Model(sight=True, fine=True, width=width) for width in WIDE},
                "its small": small, **{f"Quick({width})": Quick(width) for width in (1024, 512, 256)}}
    torch.set_num_threads(1)

    for device in [args.device] if args.device else ["cuda", "cpu"]:
        if device == "cuda" and not torch.cuda.is_available():
            print("PyTorch cannot see the graphics card.", flush=True)
            continue
        most = max(AT_ONCE[device])
        x, moves = torch.from_numpy(made["inputs"][:most]).float().to(device), torch.from_numpy(made["move"][:most]).long().to(device)
        print(f"\nRows a second on {'the graphics card, ' + torch.cuda.get_device_name() if device == 'cuda' else 'one processor core'}\n"
              f"{'':12}{'weights':>9}" + "".join(f"{f'plays {n:,}':>14}" for n in AT_ONCE[device]) + f"{f'learns {most:,}':>15}" + f"{'memory':>9}" * (device == "cuda"), flush=True)
        done = torch.cuda.synchronize if device == "cuda" else lambda: None

        def speed(work, n):
            for _ in range(2 if args.seconds else 1):  # the first calls take longer
                work()
            done()
            start, calls = time.perf_counter(), 0
            while not calls or time.perf_counter() - start < args.seconds:
                work()
                done()
                calls += 1
            return calls * n / (time.perf_counter() - start)

        for name, net in networks.items():
            if device == "cpu" and name in ("768 wide", "1024 wide"):
                continue  # minutes for a single step
            net.to(device).train().scale_to(x)
            seen = [part.contiguous() for part in x.split((26, 22, 9, 7, 170), 1)]
            learner = Muon(net.parameters(), lr=1e-4)

            def play(n):
                with torch.inference_mode(), torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    return torch.multinomial((2 * net(*(part[:n] for part in seen)).float()).softmax(1), 1).cpu()

            def learn():
                learner.zero_grad(set_to_none=True)
                with torch.autocast(device, dtype=torch.bfloat16, enabled=device == "cuda"):
                    loss = F.cross_entropy(net(*seen).float(), moves)
                loss.backward()
                learner.step()

            if device == "cuda":
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
            try:
                fast = [speed(lambda: play(n), n) for n in AT_ONCE[device]] + [speed(learn, most)]
                print(f"{name:12}{sum(w.numel() for w in net.parameters()) / 1e6:>8.1f}M" + "".join(f"{v:>14,.0f}" for v in fast[:-1]) + f"{fast[-1]:>15,.0f}"
                      + (f"{torch.cuda.max_memory_reserved() / 1e9:>6.1f} GB" if device == "cuda" else ""), flush=True)
            except torch.cuda.OutOfMemoryError:
                print(f"{name:12} doesn't fit into the graphics card's memory", flush=True)
            net.to("cpu")
            learner = None


if __name__ == "__main__":
    main()
