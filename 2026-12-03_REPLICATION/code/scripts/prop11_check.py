"""Numerical check of Proposition 11, parts (iii) and (iv).

Part (iv): in example (i), G < 0 at some Frisch elasticity eta > 0 and some curvature of workers'
utility omega > 0 if and only if theta > (1 + sigma)/2 and
    (1-theta)(2 theta-1-sigma)^2 + 2 sigma theta^2 (2 theta-1-sigma) > 4 theta^2 (1-theta)(1-sigma),
and the two inequalities hold at some sigma in (0,1) if and only if theta > (12 + 2 sqrt 2)/17.
Part (iii), in example (i): B and G are below their values with fixed hours.

The script draws parameters at random (seed fixed), evaluates B and G from the formulas of
Proposition 7(a) and Proposition 11, and prints the number of violations. No file is written and no
number in the paper comes from this script: the statements are proved in the working paper.
Run time: a few seconds.
"""
import numpy as np


def B_G(theta, sigma, omega, y):
    """B and G of Proposition 11 in example (i); y = 1/eta (y = 0 is perfectly elastic hours)."""
    x = y + omega
    Sig = x + theta
    B = (x * (1 + sigma * (1 - theta)) + theta * (1 - (2 - sigma) * omega)) / Sig
    P = (1 - theta) / (theta * omega * (y + theta))
    Gam = P * Sig
    detJ = P * (1 - theta) * x * (1 - sigma) / sigma ** 2
    return B, B + (sigma / Gam) * (np.sqrt(1 + 4 * detJ) - 1)


def cubic(theta, sigma):
    d = 2 * theta - 1 - sigma
    return (1 - theta) * d ** 2 + 2 * sigma * theta ** 2 * d - 4 * theta ** 2 * (1 - theta) * (1 - sigma)


def main(n=2_000_000, seed=3):
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0.01, 0.999, n)
    sigma = rng.uniform(0.001, 0.999, n)
    omega = 10 ** rng.uniform(-3, 6, n)
    y = 10 ** rng.uniform(-8, 3, n)
    B, G = B_G(theta, sigma, omega, y)
    cond = (theta > (1 + sigma) / 2) & (cubic(theta, sigma) > 0)
    star = (12 + 2 * np.sqrt(2)) / 17
    print(f"draws: {n}")
    print(f"(iv) draws with G < 0: {(G < 0).sum()}; of these, condition false: {((G < 0) & ~cond).sum()}")
    print(f"(iv) smallest capital share with G < 0 in the draws: {theta[G < 0].min():.5f}; bound: {star:.5f}")
    # converse: where the condition holds with a margin, G < 0 at a large omega and nearly elastic hours
    c = cond & (cubic(theta, sigma) > 1e-6)
    _, Gc = B_G(theta[c], sigma[c], 1e9, 1e-9)
    print(f"(iv) converse: condition true in {c.sum()} draws; G >= 0 at omega = 1e9, 1/eta = 1e-9 in {(Gc >= 0).sum()}")
    for t in (star - 1e-4, star + 1e-4):
        s = np.linspace(1e-4, 2 * t - 1 - 1e-6, 200001)
        print(f"(iv) theta = {t:.5f}: inequality holds at some sigma: {bool((cubic(t, s) > 0).any())}")
    # part (iii) in example (i): fixed hours is the limit y -> infinity
    B0 = 1 + sigma * (1 - theta)
    P0 = (1 - theta) / (theta * omega)          # Gamma with fixed hours
    z0 = (1 - theta) * (1 - sigma) / sigma ** 2
    G0 = B0 + (sigma / P0) * (np.sqrt(1 + 4 * P0 * z0) - 1)
    print(f"(iii) draws with B >= B at fixed hours: {(B >= B0).sum()}; with G >= G at fixed hours: {(G >= G0).sum()}")


if __name__ == "__main__":
    main()
