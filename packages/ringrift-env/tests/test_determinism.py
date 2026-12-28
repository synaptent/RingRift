"""Deterministic replay: same seed and policy => identical trajectory."""

from ringrift_env import RingRiftAECEnv


def rollout_actions(seed: int) -> tuple[list[int], object, dict]:
    env = RingRiftAECEnv(board_type="hex8", num_players=2)
    env.reset(seed=seed)
    actions = []
    while env._action_map:
        a = env.sample_random_action()
        actions.append(a)
        env.step(a)
    return actions, env.state, dict(env.rewards)


def test_same_seed_same_trajectory():
    actions1, state1, rewards1 = rollout_actions(123)
    actions2, state2, rewards2 = rollout_actions(123)
    assert actions1 == actions2
    assert rewards1 == rewards2
    assert state1.winner == state2.winner
    assert len(state1.move_history) == len(state2.move_history)


def test_env_import_is_torch_free():
    """The core environment must not require torch (see package README)."""
    import subprocess
    import sys

    # Simulate a rules-only user even if pytest itself has torch installed.
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import sys; sys.modules['torch'] = sys.modules['torchvision'] = None; "
            "from ringrift_env import RingRiftAECEnv; RingRiftAECEnv().reset(seed=42)",
        ],
        check=True,
    )
