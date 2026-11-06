"""Run with: python test_data.py   (pytest also works). Pure-Python checks need no torch."""
from src.data import P, build_equations, split_indices


def test_count():
    assert len(build_equations()) == 97 * 96 == 9312


def test_answers_are_correct_division():
    # x / y = c  <=>  c * y = x (mod p)
    for x, y, c in build_equations():
        assert 0 <= c < P
        assert (c * y) % P == x


def test_inverse_by_fermat():
    for y in range(1, P):
        assert (y * pow(y, 95, P)) % P == 1


def test_no_zero_divisor():
    assert all(y != 0 for _, y, _ in build_equations())


def test_split_sizes_and_disjoint():
    n = len(build_equations())
    tr, va = split_indices(n, 0.5, 0)
    assert len(tr) == 4656 and len(va) == 4656
    assert not set(tr) & set(va)
    assert set(tr) | set(va) == set(range(n))


def test_split_deterministic_and_seed_dependent():
    n = len(build_equations())
    assert split_indices(n, 0.5, 0) == split_indices(n, 0.5, 0)
    assert split_indices(n, 0.5, 0) != split_indices(n, 0.5, 1)


def test_make_data_shapes_if_torch():
    try:
        import torch  # noqa: F401
    except ImportError:
        print("torch not installed: skipped make_data shape test")
        return
    from src.data import make_data
    Xt, yt, Xv, yv = make_data(train_frac=0.5, seed=0)
    assert Xt.shape == (4656, 4) and Xv.shape == (4656, 4)
    assert (Xt[:, 1] == 97).all() and (Xt[:, 3] == 98).all()
    assert Xt[:, [0, 2]].max() <= 96 and yt.max() <= 96


if __name__ == "__main__":
    for name, fn in list(globals().items()):
        if name.startswith("test_"):
            fn()
            print("ok", name)
