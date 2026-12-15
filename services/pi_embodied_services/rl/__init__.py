"""Reward programs and reinforcement-learning training over gymnasium environments.

``reward.py`` loads a reward program (``act/reward``): Python text that defines
``reward(obs, action, next_obs, info)``. ``ppo.py`` is a small PPO in numpy and ``train.py`` the
job (``exec/rl_train``) that trains a policy on an environment under such a reward and scores it
under the environment's own reward.
"""
