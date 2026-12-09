"""Robustness metric (Bingkun Han).

Idea: each 4x4 region is one block in a tower. We push one block at a time, a
little harder each round, and watch whether the tower falls (the predicted digit
changes). A block that topples the tower with a small push is important.

Score for each region (higher = more important):
  * the prediction changed:  1 + how early it changed      -> between 1 and 2
  * it never changed:        how much the lead shrank       -> between 0 and 1
Then everything is divided by the largest value, so scores end up in [0, 1].

This is empirical testing with a finite set of pushes, not formal verification:
"never changed here" does not prove that the region is safe.
"""
import torch

GRID = 7   # 7 x 7 regions
BLOCK = 4  # each region is 4 x 4 pixels

# Images are normalized like in main.py: Normalize((0.1307,), (0.3081,)).
# Black (0) and white (1) then become these two values.
MEAN, STD = 0.1307, 0.3081
BLACK = (0 - MEAN) / STD   # about -0.4242
WHITE = (1 - MEAN) / STD   # about  2.8215


def _margin(logits, label):
    """Lead of the predicted digit over the runner-up. Below 0 means the prediction changed."""
    others = logits.clone()
    others[:, label] = float("-inf")
    return logits[:, label] - others.max(dim=1).values


def analyze(model, image, eps_steps=10, eps_max=1.0, n_random=20,
            pixel_min=BLACK, pixel_max=WHITE, seed=0):
    """Push every region with growing strength and record what happens.

    image:      tensor shaped (1, 1, 28, 28), normalized like in main.py.
    eps_steps:  how many push strengths to try.
    eps_max:    the strongest push, as a fraction of the pixel range
                (1.0 means a pixel may go all the way from black to white).
    n_random:   how many random pushes to try at each strength.
    pixel_min, pixel_max: the allowed pixel values (black and white). The defaults
                match normalized images; for plain 0-1 images pass 0.0 and 1.0.
    seed:       makes the random pushes the same every run.

    Returns a dict:
        scores        (49,)            importance in [0, 1], higher = more important
        first_flip    (49,)            weakest push (fraction) that changed the prediction, nan if none did
        worst_margin  (49, eps_steps)  smallest lead seen at each push strength
        epsilons      (eps_steps,)     the push strengths, as fractions
        label         int              the model's original prediction
    """
    model.eval()
    image = image.detach()
    span = pixel_max - pixel_min
    epsilons = torch.linspace(eps_max / eps_steps, eps_max, eps_steps)
    gen = torch.Generator().manual_seed(seed)

    # 1. What does the model say now, and which way should each pixel move to hurt it most?
    with torch.enable_grad():
        x = image.clone().requires_grad_(True)
        logits = model(x)
        label = logits.argmax(dim=1).item()
        margin = _margin(logits, label)[0]
        (grad,) = torch.autograd.grad(margin, x)
    start_margin = margin.item()
    worst_way = -grad.sign()  # moving against the gradient shrinks the lead fastest

    first_flip = torch.full((GRID * GRID,), float("nan"))
    worst_margin = torch.zeros(GRID * GRID, eps_steps)

    with torch.no_grad():
        for idx in range(GRID * GRID):
            row, col = divmod(idx, GRID)
            mask = torch.zeros_like(image)
            mask[..., row * BLOCK:(row + 1) * BLOCK, col * BLOCK:(col + 1) * BLOCK] = 1

            # 2. Ways to push this block: the worst way, all brighter, all darker, and random ones.
            random_ways = torch.rand((n_random, *image.shape[1:]), generator=gen) * 2 - 1
            ways = torch.cat([worst_way, torch.ones_like(image), -torch.ones_like(image), random_ways])

            # 3. Push harder and harder. Only this block changes; every other pixel stays as it was.
            for j, eps in enumerate(epsilons):
                moved = (image + eps * span * ways).clamp(pixel_min, pixel_max)
                pushed = image + (moved - image) * mask
                lowest = _margin(model(pushed), label).min()
                worst_margin[idx, j] = lowest
                if lowest < 0 and torch.isnan(first_flip[idx]):
                    first_flip[idx] = eps

    # 4. Turn what happened into a score.
    raw = torch.zeros(GRID * GRID)
    fell = ~torch.isnan(first_flip)
    raw[fell] = 1 + (eps_max - first_flip[fell] + eps_max / eps_steps) / eps_max
    shrink = (start_margin - worst_margin.min(dim=1).values) / max(start_margin, 1e-8)
    raw[~fell] = shrink[~fell].clamp(0, 1)
    scores = raw / raw.max().clamp(min=1e-8)

    return {"scores": scores, "first_flip": first_flip, "worst_margin": worst_margin,
            "epsilons": epsilons, "label": label}


def score(model, image, **options):
    """Return 49 region importance scores for one normalized image shaped (1, 1, 28, 28).

    Extra options (for example pixel_min=0.0, pixel_max=1.0) are passed to analyze().
    """
    return analyze(model, image, **options)["scores"]