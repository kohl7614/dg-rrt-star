"""Shared configuration for the follow-up experiments.

Kept separate because the repository itself contains an ``experiments``
package, so a module called ``experiments`` would be shadowed when the repo
root is on ``sys.path``.
"""

MAPS = ["narrow_passage", "maze", "extreme_narrow"]
MAX_ITER = 2000
MAX_STEP = 10.0
REWIRE = 25.0
GOAL_BIAS = 0.05


def P(kind, sigma=3.0, tau_frac=0.05):
    """A prior specification: (kind, sigma, tau_frac)."""
    return (kind, sigma, tau_frac)


# label -> (variant, prior spec, p, use_ellipse)
VARIANTS_A = {
    "RRT*": ("rrt", None, 0.0, False),
    "Informed RRT*": ("informed", None, 0.0, True),
    "Guided-oracle σ=3": ("guided", P("oracle", 3.0), 0.3, True),
    "Guided-oracle σ=1": ("guided", P("oracle", 1.0), 0.3, True),
    "Guided-corridor": ("guided", P("corridor", 1.0, 0.05), 0.3, True),
    "Guided-random": ("guided", P("random", 0.0), 0.3, True),
    "Guided-flat": ("guided", P("flat", 0.0), 0.3, True),
    "Guided-oracle σ=1 (no ellipse)": ("guided", P("oracle", 1.0), 0.3, False),
}

VARIANTS_C = {
    "Informed RRT*": ("informed", None, 0.0, True),
    "Guided-oracle σ=1": ("guided", P("oracle", 1.0), 0.3, True),
    "Guided-corridor": ("guided", P("corridor", 1.0, 0.05), 0.3, True),
    "Guided-random": ("guided", P("random", 0.0), 0.3, True),
}

P_SWEEP = (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0)
