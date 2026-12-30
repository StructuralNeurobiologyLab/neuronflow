"""Trains the 3D U-Net baseline on the organelle crops, with the optimizer settings of nnU-Net."""

import torch

from neuronflow.model import to_unit
from organelle import crops
from training.run import Run, init_distributed, make_loader, optimize, parser


def make_net():
    from monai.networks.nets import DynUNet

    strides = [[1, 1, 1], [1, 2, 2], [2, 2, 2], [2, 2, 2], [2, 2, 2], [1, 2, 2]]
    return DynUNet(
        3,
        1,
        20,
        [[3, 3, 3]] * 6,
        strides,
        strides[1:],
        filters=[32, 64, 128, 256, 320, 320],
        norm_name=("INSTANCE", {"affine": True}),
        res_block=False,
    )


def main():
    rank, world, dev = init_distributed()
    batches = make_loader(crops.Crops(args, latents=False), 1, args.workers, 3)
    net = make_net().to(dev)
    opt = torch.optim.SGD(net.parameters(), lr=args.lr, momentum=0.99, nesterov=True, weight_decay=3e-5)
    run = Run(args, dev, dict(net=net, opt=opt), add_earlier_hours=True)
    model = torch.nn.parallel.DistributedDataParallel(net, device_ids=[dev.index])

    def schedule(step):
        progress = min(max(step / args.max_steps, run.hours() / args.hours), 0.999)
        return (1 - progress) ** 0.9

    def step():
        _, image, _, _, *labels = (a.to(dev, non_blocking=True) for a in next(batches))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            logits = model(to_unit(image))
        loss = crops.loss(logits.float(), *labels)
        optimize(opt, loss, net.parameters(), max_norm=12.0)
        return dict(loss=loss)

    run.train(step, export=lambda: run.save("model_final.pt", net=net.state_dict()), schedule=schedule)


if __name__ == "__main__":
    p = parser(__doc__, hours=22.5)
    p.add_argument("--lr", type=float, default=0.01)
    p.add_argument("--nvar", type=int, default=4, help="in-plane rotations")
    crops.add_args(p)
    p.set_defaults(max_steps=200000, ckpt_min=60)
    args = p.parse_args()
    main()
