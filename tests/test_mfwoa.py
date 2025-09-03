from src.optim.mfwoa import optimize


def dummy_obj(cfg):
    return float(cfg.get('x', 0))


def test_optimize_returns_cfg():
    space = {'x': (0, 10, 'int')}
    best_cfg, best_score = optimize(dummy_obj, space, n_iters=5, seed=1)
    assert isinstance(best_cfg, dict)
    assert 'x' in best_cfg
