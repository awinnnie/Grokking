"""Dataset for x / y mod p (default p = 97).

Token IDs: 0..p-1 are the numbers, p is the "/" token, p+1 is the "=" token.
Each example is the 4-token input [x, "/", y, "="] and the label is x / y mod p.
"""
import random

P = 97


def build_equations(p=P):
    """All (x, y, answer) triples with 0 <= x < p, 0 < y < p.

    By Fermat's little theorem y^(p-1) = 1 (mod p) for y != 0, so y^(p-2) is the
    inverse of y and x / y = x * y^(p-2) (mod p). For p = 97 that is y^95.
    """
    eqs = []
    for x in range(p):
        for y in range(1, p):
            eqs.append((x, y, (x * pow(y, p - 2, p)) % p))
    return eqs


def split_indices(n, train_frac, seed):
    """Deterministic random split: same (n, train_frac, seed) -> same split."""
    idx = list(range(n))
    random.Random(seed).shuffle(idx)
    n_train = int(round(train_frac * n))
    return idx[:n_train], idx[n_train:]


def make_data(p=P, train_frac=0.5, seed=0, op="div"):
    """Returns X_train, y_train, X_val, y_val as LongTensors.

    X: (N, 4) = [x, op_token, y, eq_token]; y: (N,) in 0..p-1.
    Argument order matches the call in src/train.py: make_data(p, train_frac, seed).
    """
    import torch  # imported here so the pure-Python parts work without torch

    if op != "div":
        raise ValueError(f"only op='div' is implemented, got {op!r}")
    eqs = build_equations(p)
    op_tok, eq_tok = p, p + 1
    tr, va = split_indices(len(eqs), train_frac, seed)

    def pack(ids):
        X = torch.tensor([[eqs[i][0], op_tok, eqs[i][1], eq_tok] for i in ids], dtype=torch.long)
        y = torch.tensor([eqs[i][2] for i in ids], dtype=torch.long)
        return X, y

    X_train, y_train = pack(tr)
    X_val, y_val = pack(va)
    return X_train, y_train, X_val, y_val
