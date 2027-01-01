"""Train the optional convolutional branch on generated regions, then export to OpenCV."""
from pathlib import Path
import argparse
import numpy as np
import torch
from torch import nn
from armor.synthetic import training_pair


def network():
    blocks = []
    c = 1
    for k in [12, 24, 48]:
        blocks.extend(
            [
                nn.Conv2d(c, k, 3, 2, 1),
                nn.BatchNorm2d(k),
                nn.ReLU(),
                nn.Conv2d(k, k, 3, 1, 1),
                nn.BatchNorm2d(k),
                nn.ReLU(),
            ]
        )
        c = k
    return nn.Sequential(*blocks, nn.Conv2d(c, 64, 6), nn.ReLU(), nn.Conv2d(64, 19, 1))


def batch(rng, n):
    im, d, q = zip(*(training_pair(rng) for _ in range(n)))
    return torch.tensor(np.stack(im))[:, None], torch.tensor(d), torch.tensor(np.stack(q))


def main(steps, output):
    torch.set_num_threads(4)
    torch.manual_seed(27)
    rng = np.random.default_rng(27)
    model = network()
    opt = torch.optim.AdamW(model.parameters(), lr=0.002)
    scheduler = torch.optim.lr_scheduler.OneCycleLR(opt, 0.003, total_steps=steps, pct_start=0.08)
    vx, vd, vq = batch(np.random.default_rng(898), 512)
    for i in range(1, steps + 1):
        x, d, q = batch(rng, 64)
        y = model(x).flatten(1)
        loss = nn.functional.cross_entropy(y[:, :11], d) + 0.28 * nn.functional.smooth_l1_loss(
            y[:, 11:], q
        )
        opt.zero_grad()
        loss.backward()
        opt.step()
        scheduler.step()
        if i % 200 == 0 or i == steps:
            model.eval()
            with torch.no_grad():
                y = model(vx).flatten(1)
                print(
                    i,
                    "synthetic accuracy",
                    float((y[:, :11].argmax(1) == vd).float().mean()),
                    "offset MAE",
                    float((y[:, 11:] - vq).abs().mean()),
                    flush=True,
                )
            torch.onnx.export(
                model,
                vx[:1],
                output,
                opset_version=12,
                input_names=["roi"],
                output_names=["pred"],
                dynamic_axes={"roi": {0: "batch"}, "pred": {0: "batch"}},
            )
            model.train()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=2400)
    ap.add_argument("--output", type=Path, default=Path("models/panel.onnx"))
    args = ap.parse_args()
    main(args.steps, args.output)
