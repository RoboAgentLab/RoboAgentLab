"""Sampling-based model-predictive control over gymnasium environments (``exec/mpc``).

``planners.py`` holds MPPI and CEM over action sequences, in numpy. ``envs.py`` says which
environments can serve as their own model: how each one's state is copied out and put back, so a
second in-process copy can be rolled forward from the state the real one is in. ``plan.py`` is the
job that plans episodes that way, with no language model and on a CPU, and writes its account.
"""
