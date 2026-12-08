import torch
import torch.nn.functional as F
import random
import numpy as np


BASE_B_WEIGHT = 0.2
MAX_B_WEIGHT = 0.4
WEIGHT_FORMULA = "wB=.2+.2*tanh(router(features))"


def adaptive_fusion(logits_a, logits_b, route_logits):
    weight_b = BASE_B_WEIGHT * (1.0 + torch.tanh(route_logits))
    probability_a = F.softmax(logits_a.float(), dim=1)
    probability_b = F.softmax(logits_b.float(), dim=1)
    probability_fused = (1.0 - weight_b) * probability_a + weight_b * probability_b
    return probability_fused, weight_b, weight_b / MAX_B_WEIGHT


def anchor_loss(weight_b):
    return ((weight_b - BASE_B_WEIGHT) / BASE_B_WEIGHT).square().mean()


def use_source_augmentation(seed, index, epoch, probability, family):
    if family == "loveda":
        roll_seed = int(seed) * 100003 + int(index) * 173 + int(epoch) * 997
    elif family == "isprs":
        roll_seed = int(seed) + int(index) * 31 + int(epoch) * 4441
    else:
        raise ValueError(f"Unknown source family: {family}")
    return random.Random(roll_seed).random() < probability


def source_augmentation(image, augment, seed, index, epoch, strength, family):
    if family == "loveda":
        aug_seed = int(seed) * 19997 + int(index) * 1009 + int(epoch) * 5351
    elif family == "isprs":
        aug_seed = int(seed) + 100000 * int(epoch) + int(index) * 977
    else:
        raise ValueError(f"Unknown source family: {family}")
    random_state, numpy_state = random.getstate(), np.random.get_state()
    try:
        random.seed(aug_seed)
        np.random.seed(aug_seed % (2 ** 32 - 1))
        augmented, _, _ = augment(image, strength=float(strength))
    finally:
        random.setstate(random_state)
        np.random.set_state(numpy_state)
    return augmented


def check_checkpoint(checkpoint):
    if checkpoint.get("weight_formula") != WEIGHT_FORMULA:
        raise ValueError(
            "This checkpoint does not identify the BiXDED fusion formula. "
            "Use the corresponding BiXDED router checkpoint, not an older "
            "one-way XDED router."
        )
    if float(checkpoint.get("base_b_weight", -1)) != BASE_B_WEIGHT:
        raise ValueError("BiXDED checkpoint has a different base Expert B weight")
    if float(checkpoint.get("max_b_weight", -1)) != MAX_B_WEIGHT:
        raise ValueError("BiXDED checkpoint has a different Expert B weight range")
