"""The model of the paper, in four modules.

rediscycles.model     the two-class economy, its stationary state, its canonical system and the closed-form
             Jacobian, with the Dockner--Feichtinger invariants K and det J
rediscycles.analysis  the same invariants in dimensionless closed form, for the two examples
rediscycles.dynamics  optimal paths: the linearised saddle path, the nonlinear boundary-value solution, and
             branches of periodic orbits near a Hopf bifurcation
rediscycles.style     the common figure style

Nothing here writes output. Every number, table and figure of the paper comes from
scripts/run_all.py; the checks in tests/ use the same modules and feed nothing.
"""
