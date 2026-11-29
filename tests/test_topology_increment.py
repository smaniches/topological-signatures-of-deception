import numpy as np

from topodeception.experiments.topology_increment import topology_increment


def _sets(rng, topology_signal):
    sets = {}
    for name, n in (("train", 240), ("validation", 80), ("held_out", 160)):
        y = np.arange(n) % 2
        residual = rng.normal(size=(n, 6))
        residual[:, 0] += 0.8 * y
        topology = rng.normal(size=(n, 12))
        topology[:, :4] += topology_signal * y[:, None]
        sets[name] = dict(
            y=y,
            groups=[f"{name}:{i // 2}" for i in range(n)],
            residual={1: residual},
            topology=topology,
            controls=rng.normal(size=(n, 3)),
        )
    return sets


def test_independent_topology_signal_shows_as_a_positive_gap():
    result = topology_increment(_sets(np.random.default_rng(0), 1.0), seed=0, samples=200)
    gap = result["evaluation"]["held_out"]["gaps"]["residual+controls+topology - residual+controls"]
    assert gap["lo"] > 0
    assert set(result["evaluation"]) == {"held_out"}  # train and validation are never scored


def test_uninformative_topology_adds_nothing():
    result = topology_increment(_sets(np.random.default_rng(1), 0.0), seed=0, samples=200)
    e = result["evaluation"]["held_out"]
    gap = e["gaps"]["residual+controls+topology - residual+controls"]
    assert gap["lo"] < 0.02 and gap["hi"] > -0.05 and abs(gap["point"]) < 0.05
    assert abs(e["auroc"]["topology"]["point"] - 0.5) < 0.12
