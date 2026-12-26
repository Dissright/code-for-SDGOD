"""Rank-six replacements. Only the frozen W determines the SVD basis."""
import torch

SEEDS = (9317, 17389)
SPACES = ('svd',) + tuple(f'random_{s}' for s in SEEDS)


def alternatives(layer, index, q, left, right, compact=False):
    # W is [out,in]. Get the top six left singular vectors from a 1024x1024 Gram.
    w = layer.weight.double()
    frozen = w.cpu()
    vals, v = torch.linalg.eigh(frozen.T @ frozen)
    top = torch.linalg.qr(frozen @ v[:, -6:]).Q.to(w)
    torch.testing.assert_close((top.T @ w).square().sum().cpu(), vals[-6:].sum(), rtol=1e-8, atol=1e-9)
    bases = [top]
    for seed in SEEDS:
        gen = torch.Generator().manual_seed(seed + index)
        bases.append(torch.linalg.qr(torch.randn(q.shape, generator=gen, dtype=torch.double)).Q.to(q))
    learned = left @ (-2*right)
    target = learned.norm()
    assert target > 0
    def representation(matrix, basis):
        if not compact:
            return matrix.float()
        orth = torch.linalg.qr(layer.gate[:, None].double()*basis).Q
        small = orth.T @ matrix
        assert (orth @ small - matrix).norm() < 1e-9 * matrix.norm()
        return (matrix.float(),small.float()) if compact=='both' else small.float()

    result = {'project': representation(learned, q)}
    stats = []
    for name,b in zip(SPACES,bases):
        a = layer.alpha.double()*(layer.gate[:, None].double()*b)
        z = b.T @ w
        update = a @ (-2*z)
        factor = target/update.norm()
        update = update * factor
        rel = (update.float().double().norm()/target-1).abs()
        assert rel < 1e-6 and torch.linalg.matrix_rank(z).item() == 6
        stats.append(torch.stack([target, factor, rel, (q.T @ b).square().sum()/6,
                                  (update*learned).sum()/target.square()]))
        result[name] = representation(update, b)
    return result, torch.stack(stats).cpu().numpy()
