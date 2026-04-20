import math


def adjust_learning_rate(optimizer, epoch, args):
    """Decay the learning rate with half-cycle cosine after warmup."""
    warmup_epochs = args.train.warmup_epochs
    total_epochs  = args.train.epochs
    min_lr        = args.optimizer.min_lr
    base_lr       = args.lr   # computed flat key set in train.py

    if epoch < warmup_epochs:
        lr = base_lr * epoch / warmup_epochs
    else:
        lr = min_lr + (base_lr - min_lr) * 0.5 * (
            1. + math.cos(math.pi * (epoch - warmup_epochs) / (total_epochs - warmup_epochs))
        )
    opts = optimizer if isinstance(optimizer, (list, tuple)) else [optimizer]
    for opt in opts:
        for param_group in opt.param_groups:
            if "lr_scale" in param_group:
                param_group["lr"] = lr * param_group["lr_scale"]
            else:
                param_group["lr"] = lr
    return lr
