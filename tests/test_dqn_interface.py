"""Interface tests for Farhan's hand-written DQN in rl2048/dqn.py (PLAN.md §3, validity gate 1).

These tests never implement DQN. They poke your functions from the outside, using tiny stubs where needed
(e.g. a fake network that always returns the same Q-values), and check the *behaviour* DQN needs.
Any piece you haven't written yet is skipped, not failed: run `pytest tests/test_dqn_interface.py -rs`
to see what's still a TODO.

This is the interface the tests assume. Names are a proposal. If you'd rather structure it differently,
ask Claude to update the tests, not the other way round.

    QNetwork(in_dim=256, n_actions=4, hidden=256)          an nn.Module
        forward(x): float32 tensor [B, in_dim] -> [B, n_actions] Q-values.
        Must also work as QNetwork(in_dim=4, n_actions=2) for CartPole (gate 2 runs the same code there).

    encode_board(board) -> np.ndarray, float32, shape [256]
        One-hot encoding of a 4x4 board of log2 tile values (0 = empty, 1 = "2", ..., 11 = "2048", up to 15).
        16 cells x 16 possible values. Which index means what is up to you; the tests only check properties.

    ReplayBuffer(capacity)
        Optional extra keywords obs_shape / obs_dtype / n_actions: if your constructor has them, the tests pass
        them ((4, 4), uint8, 4 for 2048; (4,), float32, 2 for CartPole). Store states however you like;
        the tests push raw observations (4x4 int boards, CartPole float vectors) and expect them back as given.
        push(state, action, reward, next_state, done, next_legal_mask)
            next_legal_mask: bool array of length n_actions, True where the action is legal in next_state.
            (The target's max over a' must ignore illegal moves, PLAN.md §4, so the buffer has to remember them.)
        __len__() -> number of transitions currently stored (never more than capacity)
        sample(batch_size) -> (states, actions, rewards, next_states, dones, next_legal_masks)
            each with leading dimension batch_size (states: [batch, *state shape], masks: [batch, n_actions]);
            numpy arrays or torch tensors are both fine.

    select_action(q_net, state, legal_actions, epsilon, rng) -> int
        state: an encoded state vector (np.ndarray float32), legal_actions: list of legal action ints
        (as returned by Game2048Env.legal_actions()), rng: np.random.Generator.
        epsilon-greedy over the *legal* actions only.

    td_target(rewards, next_q, dones, next_legal_mask, gamma) -> torch tensor [B]
        rewards: float [B], next_q: float [B, n_actions] (target network's Q(s', .)),
        dones: float [B] of 0.0/1.0, next_legal_mask: bool [B, n_actions], gamma: float.
        target = r + gamma * max over legal a' of next_q[a'],   or just r when done.

    sync_target(online, target)
        Copy the online network's weights into the target network (in place). Afterwards they must be
        equal, but still two independent networks.
"""

import inspect
import random

import numpy as np
import pytest
import torch
import torch.nn as nn

# Import your module, but don't let a half-written file (missing import, syntax error, ...) break
# collection: if it fails, every test skips and says why.
try:
    import rl2048.dqn as dqn
    DQN_IMPORT_ERROR = None
except Exception as e:  # noqa: BLE001 - any error while importing a work-in-progress file
    dqn = None
    DQN_IMPORT_ERROR = f"{type(e).__name__}: {e}"


# ---------------------------------------------------------------------------------------------------------
# Helpers: skip while a piece is still a TODO
# ---------------------------------------------------------------------------------------------------------

def _still_todo(fn):
    """True if fn's source (or its class's __init__) still contains `raise NotImplementedError`."""
    target = fn.__init__ if inspect.isclass(fn) else fn
    try:
        return "raise NotImplementedError" in inspect.getsource(target)
    except (OSError, TypeError):
        return False


def guarded(label, fn):
    """Wrap fn so that calling it skips the test while it's unwritten, instead of failing.

    - raises NotImplementedError                     -> skip ("not implemented yet")
    - signature doesn't fit, body is still a TODO    -> skip
    - signature doesn't fit, body is written         -> fail, pointing at the interface docstring
    """
    def wrapper(*args, **kwargs):
        try:
            inspect.signature(fn).bind(*args, **kwargs)
        except TypeError as e:
            if _still_todo(fn):
                pytest.skip(f"not implemented yet: {label}")
            pytest.fail(f"{label}{inspect.signature(fn)} doesn't accept the arguments these tests use ({e}). "
                        f"See the interface at the top of tests/test_dqn_interface.py.")
        except ValueError:
            pass  # no introspectable signature; just try the call
        try:
            return fn(*args, **kwargs)
        except NotImplementedError:
            pytest.skip(f"not implemented yet: {label}")
    return wrapper


def implemented(name):
    """rl2048.dqn.<name>, guarded. Skips the test if the name doesn't exist yet."""
    if DQN_IMPORT_ERROR is not None:
        pytest.skip(f"rl2048.dqn failed to import: {DQN_IMPORT_ERROR}")
    obj = getattr(dqn, name, None)
    if obj is None:
        pytest.skip(f"not implemented yet: {name}")
    return guarded(name, obj)


def to_np(x):
    """Torch tensor or array-like -> numpy array."""
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


@pytest.fixture(autouse=True)
def _seed_everything():
    """Make every test deterministic, whichever RNG your code happens to use."""
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)


# ---------------------------------------------------------------------------------------------------------
# Stubs (not DQN pieces, just fixed-output stand-ins)
# ---------------------------------------------------------------------------------------------------------

class FixedQ(nn.Module):
    """A fake Q-network that ignores its input and always returns the same Q-values."""

    def __init__(self, q_values):
        super().__init__()
        self.q = torch.tensor(q_values, dtype=torch.float32)
        self.dummy = nn.Parameter(torch.zeros(1))  # so .parameters() isn't empty

    def forward(self, x):
        x = torch.as_tensor(x)
        if x.dim() == 1:
            return self.q.clone()
        return self.q.repeat(x.shape[0], 1)


def tiny_net(in_dim=4, n_actions=2):
    return nn.Sequential(nn.Linear(in_dim, 8), nn.ReLU(), nn.Linear(8, n_actions))


# =========================================================================================================
# QNetwork
# =========================================================================================================

@pytest.mark.parametrize("in_dim, n_actions", [(256, 4), (4, 2)], ids=["2048", "cartpole"])
@pytest.mark.parametrize("batch", [1, 7])
def test_qnetwork_output_shape(in_dim, n_actions, batch):
    net = implemented("QNetwork")(in_dim=in_dim, n_actions=n_actions, hidden=32)
    assert isinstance(net, nn.Module), "QNetwork should be a torch.nn.Module"
    q = guarded("QNetwork.forward", net)(torch.rand(batch, in_dim))
    assert isinstance(q, torch.Tensor), "forward should return a torch tensor"
    assert tuple(q.shape) == (batch, n_actions), \
        f"forward on a [{batch}, {in_dim}] batch should give one Q-value per action: [{batch}, {n_actions}]"
    assert q.dtype == torch.float32, "Q-values should be float32"
    assert torch.isfinite(q).all(), "Q-values should be finite"


def test_qnetwork_defaults_are_2048_sized():
    net = implemented("QNetwork")()
    q = guarded("QNetwork.forward", net)(torch.rand(3, 256))
    assert tuple(q.shape) == (3, 4), "QNetwork() with defaults should map 256 inputs to 4 Q-values"


def test_qnetwork_is_trainable_and_depends_on_input():
    net = implemented("QNetwork")(in_dim=256, n_actions=4, hidden=32)
    forward = guarded("QNetwork.forward", net)
    x = torch.zeros(2, 256)
    x[1, :16] = 1.0
    q = forward(x)
    assert not torch.allclose(q[0], q[1]), "different inputs should (in general) give different Q-values"
    q.sum().backward()
    params = list(net.parameters())
    assert params, "QNetwork should register its layers as parameters (e.g. nn.Linear attributes)"
    assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in params), \
        "gradients from the Q-values should reach the network's parameters"


# =========================================================================================================
# encode_board
# =========================================================================================================

def random_board(rng):
    return rng.integers(0, 12, size=(4, 4)).astype(np.int64)


def test_encode_board_shape_dtype_and_one_hot():
    encode = implemented("encode_board")
    board = np.array([[0, 1, 2, 3], [4, 5, 6, 7], [8, 9, 10, 11], [0, 0, 1, 1]], dtype=np.int64)
    x = encode(board)
    assert isinstance(x, np.ndarray), "encode_board should return a numpy array"
    assert x.shape == (256,), "encoding should be flat: 16 cells x 16 values = 256"
    assert x.dtype == np.float32, "encoding should be float32 (what the network eats)"
    assert set(np.unique(x).tolist()) <= {0.0, 1.0}, "a one-hot encoding contains only 0s and 1s"
    assert x.sum() == 16, "exactly one 1 per cell: 16 ones in total"


def test_encode_empty_board_still_has_16_ones():
    x = implemented("encode_board")(np.zeros((4, 4), dtype=np.int64))
    assert x.sum() == 16, "'empty' is one of the 16 values, so an empty board still has one 1 per cell"


def test_encode_board_handles_2048_and_every_value_up_to_15():
    encode = implemented("encode_board")
    with_2048 = np.zeros((4, 4), dtype=np.int64)
    with_2048[2, 1] = 11
    assert encode(with_2048).sum() == 16, "a board with a 2048 tile (value 11) should encode normally"
    every_value = np.arange(16, dtype=np.int64).reshape(4, 4)
    assert encode(every_value).sum() == 16, "values 0..15 should all be encodable"


def test_encode_board_is_deterministic_and_does_not_modify_input():
    encode = implemented("encode_board")
    board = random_board(np.random.default_rng(1))
    original = board.copy()
    a, b = encode(board), encode(board)
    np.testing.assert_array_equal(a, b, err_msg="encoding the same board twice should give the same vector")
    np.testing.assert_array_equal(board, original, err_msg="encode_board must not modify the board")


def test_encode_board_distinct_boards_distinct_encodings():
    encode = implemented("encode_board")
    rng = np.random.default_rng(2)
    boards = {tuple(random_board(rng).ravel()) for _ in range(300)}
    encodings = {encode(np.array(b, dtype=np.int64).reshape(4, 4)).tobytes() for b in boards}
    assert len(encodings) == len(boards), "two different boards must never get the same encoding"

    # Same tiles, different positions: the encoding must know *where* each tile is.
    a = np.array([[1, 2, 0, 0]] + [[0] * 4] * 3, dtype=np.int64)
    b = np.array([[2, 1, 0, 0]] + [[0] * 4] * 3, dtype=np.int64)
    assert not np.array_equal(encode(a), encode(b)), \
        "swapping two tiles should change the encoding (position matters, not just which tiles exist)"


def test_encode_board_changing_one_cell_moves_one_bit():
    encode = implemented("encode_board")
    rng = np.random.default_rng(3)
    for _ in range(20):
        board = random_board(rng)
        r, c = rng.integers(0, 4, size=2)
        changed = board.copy()
        changed[r, c] = (board[r, c] + 1 + rng.integers(0, 14)) % 16  # a different value
        diff = np.abs(encode(board) - encode(changed)).sum()
        assert diff == 2, ("changing one cell's value should turn exactly one 1 off and one other 1 on "
                           f"(got {diff:g} entries changed); each cell is one-hot on its own")


# =========================================================================================================
# ReplayBuffer
# =========================================================================================================
#
# What gets pushed as `state` is up to you (raw board, encoded vector, ...); the buffer should give back
# exactly what it was given. These tests push the env's raw observations: a 4x4 board of small ints for
# 2048, a float32 vector of 4 for CartPole. Values are chosen so they survive compact storage (e.g. uint8
# boards) unchanged.

GAMES = {
    # name: (observation shape, dtype, n_actions)
    "2048": ((4, 4), np.int64, 4),
    "cartpole": ((4,), np.float32, 2),
}


def make_buffer(capacity, game="2048"):
    """ReplayBuffer(capacity), plus obs_shape / obs_dtype / n_actions keywords *if* your constructor has them."""
    cls = getattr(dqn, "ReplayBuffer", None)
    obs_shape, obs_dtype, n_actions = GAMES[game]
    extra = {}
    if cls is not None:
        try:
            params = inspect.signature(cls).parameters
        except (TypeError, ValueError):
            params = {}
        options = {"obs_shape": obs_shape, "obs_dtype": np.float32 if game == "cartpole" else np.uint8,
                   "n_actions": n_actions}
        extra = {k: v for k, v in options.items() if k in params}
    return implemented("ReplayBuffer")(capacity, **extra)


def transition(i, game="2048"):
    """A transition whose every field is a recognisable function of i (0 <= i < 4096), to check alignment."""
    obs_shape, obs_dtype, n_actions = GAMES[game]
    if game == "2048":
        state = np.zeros(16, dtype=obs_dtype)
        state[:3] = [i % 16, (i // 16) % 16, i // 256]     # i written in base 16 into three cells
        next_state = state.copy()
        next_state[15] = 1 + i % 15                       # a "spawned" tile, so s' differs from s
        state, next_state = state.reshape(obs_shape), next_state.reshape(obs_shape)
    else:
        state = np.array([i, -i, i + 0.25, 0.0], dtype=obs_dtype)
        next_state = state + np.float32(0.5)
    action = i % n_actions
    reward = float(i)
    done = (i % 3 == 0)
    next_legal_mask = np.array([(i >> k) & 1 == 1 for k in range(n_actions)], dtype=bool)
    return state, action, reward, next_state, done, next_legal_mask


def filled_buffer(capacity, n_push, game="2048"):
    buf = make_buffer(capacity, game)
    push = guarded("ReplayBuffer.push", buf.push)
    for i in range(n_push):
        push(*transition(i, game))
    return buf


def sample_np(buf, batch_size):
    out = guarded("ReplayBuffer.sample", buf.sample)(batch_size)
    assert len(out) == 6, ("sample should return 6 things: "
                           "(states, actions, rewards, next_states, dones, next_legal_masks)")
    return [to_np(x) for x in out]


def test_buffer_len_grows_then_caps_at_capacity():
    buf = make_buffer(10)
    push = guarded("ReplayBuffer.push", buf.push)
    assert len(buf) == 0, "a new buffer should be empty"
    for i in range(25):
        push(*transition(i))
        assert len(buf) == min(i + 1, 10), \
            f"after {i + 1} pushes into a capacity-10 buffer, len should be {min(i + 1, 10)}, got {len(buf)}"


def test_buffer_overwrites_oldest_transitions():
    buf = filled_buffer(capacity=10, n_push=25)
    seen = set()
    for _ in range(50):
        rewards = sample_np(buf, 8)[2]
        seen.update(int(r) for r in rewards.ravel())
    old = sorted(r for r in seen if r < 15)
    assert not old, (f"once full, the buffer should forget its oldest transitions; after pushing 0..24 into "
                     f"capacity 10 it sampled old rewards {old} (only 15..24 should remain)")
    missing = sorted(set(range(15, 25)) - seen)
    assert not missing, f"every one of the newest 10 transitions should be sampleable; never saw rewards {missing}"


@pytest.mark.parametrize("game", list(GAMES))
def test_buffer_sample_shapes(game):
    obs_shape, _, n_actions = GAMES[game]
    buf = filled_buffer(capacity=100, n_push=40, game=game)
    B = 16
    states, actions, rewards, next_states, dones, masks = sample_np(buf, B)
    assert states.shape == (B, *obs_shape), f"states should be [batch, *pushed state shape] = {(B, *obs_shape)}"
    assert next_states.shape == (B, *obs_shape), \
        f"next_states should be [batch, *pushed state shape] = {(B, *obs_shape)}"
    for name, arr in [("actions", actions), ("rewards", rewards), ("dones", dones)]:
        assert arr.shape[0] == B and arr.size == B, f"{name} should hold one value per sampled transition: [{B}]"
    assert masks.shape == (B, n_actions), f"next_legal_masks should be [batch, n_actions] = {(B, n_actions)}"


@pytest.mark.parametrize("game", list(GAMES))
def test_buffer_transitions_come_back_intact_and_aligned(game):
    buf = filled_buffer(capacity=100, n_push=50, game=game)
    for _ in range(10):
        states, actions, rewards, next_states, dones, masks = sample_np(buf, 32)
        for j in range(32):
            i = int(rewards.ravel()[j])
            s, a, r, s2, d, m = transition(i, game)
            msg = f"sampled row {j} has reward {i}, but its other fields belong to a different transition"
            np.testing.assert_allclose(states[j], s, err_msg=msg + " (state)")
            assert int(actions.ravel()[j]) == a, msg + " (action)"
            np.testing.assert_allclose(next_states[j], s2, err_msg=msg + " (next_state)")
            assert bool(dones.ravel()[j]) == d, msg + " (done)"
            np.testing.assert_array_equal(masks[j].astype(bool), m, err_msg=msg + " (next_legal_mask)")


def test_buffer_samples_randomly_from_whole_buffer():
    buf = filled_buffer(capacity=1000, n_push=200)
    seen = set()
    for _ in range(20):
        seen.update(int(r) for r in sample_np(buf, 32)[2].ravel())
    assert len(seen) > 150, (f"20 batches of 32 from 200 stored transitions only touched {len(seen)} distinct "
                             f"ones; sampling should be uniformly random over everything stored "
                             f"(that's what breaks the correlation between consecutive steps)")


# =========================================================================================================
# select_action (epsilon-greedy over legal actions)
# =========================================================================================================

STATE = np.zeros(256, dtype=np.float32)


@pytest.mark.parametrize(
    "q, legal, expected",
    [
        ([10.0, 1.0, 5.0, -3.0], [1, 2, 3], 2),       # best overall (0) is illegal -> best legal is 2
        ([10.0, 1.0, 5.0, -3.0], [3], 3),             # only one legal move
        ([0.0, -5.0, -2.0, -10.0], [1, 3], 1),        # all legal Qs negative: illegal ones must not win as "0"
        ([1.0, 2.0, 3.0, 4.0], [0, 1, 2, 3], 3),      # everything legal: plain argmax
    ],
    ids=["best-is-illegal", "one-legal", "negative-qs", "all-legal"],
)
def test_select_action_greedy_picks_best_legal(q, legal, expected):
    select_action = implemented("select_action")
    a = select_action(FixedQ(q), STATE, legal, 0.0, np.random.default_rng(0))
    assert int(a) == expected, (f"with epsilon=0, Q={q} and legal actions {legal}, the greedy choice is the "
                                f"highest-Q *legal* action ({expected}), got {a}")


def test_select_action_returns_plain_int_in_range():
    select_action = implemented("select_action")
    a = select_action(FixedQ([0.0, 1.0, 0.0, 0.0]), STATE, [0, 1, 2, 3], 0.0, np.random.default_rng(0))
    assert isinstance(a, (int, np.integer)) and not isinstance(a, bool), \
        f"select_action should return a Python/numpy int (what env.step expects), got {type(a).__name__}"
    assert 0 <= a < 4


def test_select_action_full_exploration_is_uniform_over_legal():
    select_action = implemented("select_action")
    rng = np.random.default_rng(0)
    legal = [0, 2, 3]
    net = FixedQ([0.0, 100.0, 5.0, 1.0])  # greedy would say 2 (1 is illegal)
    n = 3000
    picks = [int(select_action(net, STATE, legal, 1.0, rng)) for _ in range(n)]
    illegal = sorted(set(picks) - set(legal))
    assert not illegal, f"exploration must only pick legal actions; picked {illegal}"
    for a in legal:
        frac = picks.count(a) / n
        assert 0.25 < frac < 0.42, (f"with epsilon=1 each of the {len(legal)} legal actions should be picked "
                                    f"about 1/{len(legal)} of the time; action {a} got {frac:.0%}")


def test_select_action_epsilon_is_the_exploration_probability():
    select_action = implemented("select_action")
    rng = np.random.default_rng(0)
    net = FixedQ([9.0, 0.0, 0.0, 0.0])
    n = 4000
    greedy = sum(int(select_action(net, STATE, [0, 1, 2, 3], 0.3, rng)) == 0 for _ in range(n)) / n
    # Explore with prob 0.3 (and exploring still hits action 0 a quarter of the time): 0.7 + 0.3/4 = 0.775
    assert 0.73 < greedy < 0.82, (f"with epsilon=0.3 and 4 legal actions the greedy action should be chosen "
                                  f"~77.5% of the time (exploit 70% + explore-and-happen-to-pick-it 7.5%); "
                                  f"got {greedy:.1%}")


def test_select_action_randomness_comes_only_from_rng():
    select_action = implemented("select_action")
    net = FixedQ([1.0, 0.5, 0.2, 0.0])

    def run(global_seed):
        random.seed(global_seed)
        np.random.seed(global_seed)
        torch.manual_seed(global_seed)
        rng = np.random.default_rng(123)
        return [int(select_action(net, STATE, [0, 1, 2, 3], 0.5, rng)) for _ in range(200)]

    assert run(1) == run(2), ("same rng seed should give the same actions no matter what the global "
                              "random/np.random/torch seeds are: draw randomness only from the rng argument, "
                              "so a run is reproducible from its seed")


def test_select_action_works_for_cartpole_sized_nets():
    select_action = implemented("select_action")
    a = select_action(FixedQ([0.0, 1.0]), np.zeros(4, dtype=np.float32), [0, 1], 0.0, np.random.default_rng(0))
    assert int(a) == 1, "select_action should work with 2 actions and a 4-dim state too (CartPole, gate 2)"


# =========================================================================================================
# td_target
# =========================================================================================================

def T(x, dtype=torch.float32):
    return torch.tensor(x, dtype=dtype)


def ALL_LEGAL(B, A=4):
    return torch.ones(B, A, dtype=torch.bool)


def check_target(got, expected, msg):
    assert isinstance(got, torch.Tensor), "td_target should return a torch tensor"
    assert tuple(got.shape) == (len(expected),), \
        f"td_target should return one target per transition, shape [{len(expected)}], got {tuple(got.shape)}"
    np.testing.assert_allclose(to_np(got), np.asarray(expected, dtype=np.float32), rtol=1e-5, atol=1e-5,
                               err_msg=msg)


def test_td_target_bootstraps_from_best_next_q():
    td_target = implemented("td_target")
    rewards = T([1.0, 0.0, -2.0])
    next_q = T([[1.0, 2.0, 3.0, 4.0], [0.0, -1.0, -2.0, -3.0], [5.0, 1.0, 1.0, 1.0]])
    got = td_target(rewards, next_q, T([0.0, 0.0, 0.0]), ALL_LEGAL(3), 0.9)
    check_target(got, [1 + 0.9 * 4, 0 + 0.9 * 0, -2 + 0.9 * 5],
                 "not-done target should be r + gamma * max_a' Q(s', a'), computed per row")


def test_td_target_done_is_just_the_reward():
    td_target = implemented("td_target")
    rewards = T([1.5, -2.0])
    next_q = T([[100.0, 50.0, 7.0, 3.0], [-40.0, 9.0, 80.0, 1.0]])
    got = td_target(rewards, next_q, T([1.0, 1.0]), ALL_LEGAL(2), 0.99)
    check_target(got, [1.5, -2.0], "when done, there is no future: the target must be exactly r")


def test_td_target_mixed_done_and_not_done():
    td_target = implemented("td_target")
    got = td_target(T([1.0, 1.0]), T([[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]),
                    T([0.0, 1.0]), ALL_LEGAL(2), 0.5)
    check_target(got, [2.0, 1.0], "done must only cut off the future for its own row")


def test_td_target_ignores_illegal_next_actions():
    td_target = implemented("td_target")
    next_q = T([[1e6, 2.0, 3.0, 1.0]])
    mask = torch.tensor([[False, True, True, True]])
    got = td_target(T([1.0]), next_q, T([0.0]), mask, 0.9)
    check_target(got, [1 + 0.9 * 3], "illegal actions in s' must not contribute to the max "
                                     "(a huge Q on an illegal move should be ignored)")


def test_td_target_masking_with_negative_q_values():
    td_target = implemented("td_target")
    next_q = T([[0.0, -5.0, -2.0, -10.0]])
    mask = torch.tensor([[False, True, True, False]])
    got = td_target(T([1.0]), next_q, T([0.0]), mask, 0.9)
    check_target(got, [1 + 0.9 * -2.0], "when every legal Q is negative, the max must still be over legal "
                                        "actions only; a masked-out action must not count as 0")


@pytest.mark.parametrize("gamma", [0.0, 0.5, 0.99])
def test_td_target_gamma_scales_the_future(gamma):
    td_target = implemented("td_target")
    got = td_target(T([1.0]), T([[0.0, 10.0, 0.0, 0.0]]), T([0.0]), ALL_LEGAL(1), gamma)
    check_target(got, [1 + gamma * 10], f"with gamma={gamma}, the future term should be gamma * max Q(s')")


def test_td_target_terminal_with_no_legal_actions_is_finite():
    td_target = implemented("td_target")
    next_q = T([[3.0, 1.0, 2.0, 4.0], [1.0, 2.0, 3.0, 4.0]])
    mask = torch.tensor([[False, False, False, False], [True, True, True, True]])
    got = td_target(T([5.0, 1.0]), next_q, T([1.0, 0.0]), mask, 0.9)
    assert torch.isfinite(got).all(), ("a game-over next state has no legal actions (all-False mask) and "
                                       "done=1; its target must still be a finite number, not NaN/inf, "
                                       "and must not poison the other rows")
    check_target(got, [5.0, 1 + 0.9 * 4], "game-over row should give exactly r; other rows unaffected")


def test_td_target_is_detached_from_next_q():
    td_target = implemented("td_target")
    next_q = torch.tensor([[1.0, 2.0, 3.0, 4.0]], requires_grad=True)
    got = td_target(T([1.0]), next_q, T([0.0]), ALL_LEGAL(1), 0.9)
    assert not got.requires_grad, ("the TD target is a fixed regression label: gradients must not flow "
                                   "through it into the target network's Q-values")


def test_td_target_does_not_modify_inputs():
    td_target = implemented("td_target")
    next_q = T([[9.0, 2.0, 3.0, 1.0]])
    rewards = T([1.0])
    mask = torch.tensor([[False, True, True, True]])
    before_q, before_r = next_q.clone(), rewards.clone()
    td_target(rewards, next_q, T([0.0]), mask, 0.9)
    assert torch.equal(next_q, before_q), "td_target must not change next_q in place"
    assert torch.equal(rewards, before_r), "td_target must not change rewards in place"


# =========================================================================================================
# sync_target
# =========================================================================================================

def two_different_nets():
    torch.manual_seed(1)
    online = tiny_net()
    torch.manual_seed(2)
    target = tiny_net()
    return online, target


def assert_same_weights(a, b, msg):
    for (name, pa), pb in zip(a.state_dict().items(), b.state_dict().values()):
        assert torch.equal(pa, pb), f"{msg} (parameter {name} differs)"


def test_sync_target_copies_weights():
    sync_target = implemented("sync_target")
    online, target = two_different_nets()
    sync_target(online, target)
    assert_same_weights(online, target, "after sync_target, the target network should have the online weights")


def test_sync_target_makes_an_independent_copy():
    sync_target = implemented("sync_target")
    online, target = two_different_nets()
    sync_target(online, target)
    snapshot = {k: v.clone() for k, v in target.state_dict().items()}

    # Train the online net a little; the target must stay frozen until the next sync.
    opt = torch.optim.SGD(online.parameters(), lr=0.1)
    online(torch.rand(5, 4)).sum().backward()
    opt.step()
    with torch.no_grad():
        for p in online.parameters():
            p.add_(1.0)

    for k, v in target.state_dict().items():
        assert torch.equal(v, snapshot[k]), (
            "changing the online network after a sync changed the target network too: they share "
            "weights. The target must be a separate copy, frozen between syncs, otherwise it isn't a "
            f"stable target (parameter {k})")


def test_sync_target_again_picks_up_new_weights():
    sync_target = implemented("sync_target")
    online, target = two_different_nets()
    sync_target(online, target)
    with torch.no_grad():
        for p in online.parameters():
            p.mul_(-3.0)
    sync_target(online, target)
    assert_same_weights(online, target, "a second sync should copy the online network's *current* weights")
