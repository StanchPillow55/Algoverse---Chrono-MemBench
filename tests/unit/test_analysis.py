"""Unit tests for temporal analysis, steering, schedules, Lion and the memory benchmarks."""

import math
import sys
from pathlib import Path

import pytest
import torch
import torch.nn as nn

sys.path.insert(0, str(Path(__file__).parent.parent.parent / "src"))

from algoverse.chrono.chrono_sae.analysis import feature_births, steer_features, temporal_purity
from algoverse.chrono.chrono_sae.models import RouteSAE
from algoverse.chrono.membench_x.benchmarks import BENCHMARKS, build_benchmark
from algoverse.chrono.training.optimizers import Lion
from algoverse.chrono.training.schedulers import TemporalDropoutScheduler


def test_purity_is_one_for_unchanged_features_and_zero_for_moved_ones():
    a = torch.tensor([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]])
    assert temporal_purity([a]) == {"temporal_purity": 0.0, "stable_fraction": 0.0}
    same = temporal_purity([a, a * 3])  # scale does not matter, the pattern does
    assert same["temporal_purity"] == pytest.approx(1.0)
    assert same["stable_fraction"] == 1.0
    assert temporal_purity([a, a.flip(0)])["temporal_purity"] == pytest.approx(0.0)


def test_purity_window_limits_how_far_back_it_looks():
    a = torch.eye(2)
    history = [a.flip(0), a, a]
    assert temporal_purity(history, window=2)["temporal_purity"] == pytest.approx(1.0)
    assert temporal_purity(history, window=3)["temporal_purity"] == pytest.approx(0.5)


def test_feature_births_lists_newly_active_features():
    before = torch.tensor([[1.0, 0.0, 0.0]])
    after = torch.tensor([[0.0, 0.0, 2.0]])
    assert feature_births(before, after) == [2]


@pytest.mark.parametrize("schedule,middle", [("linear", 0.15), ("cosine", 0.15), ("constant", 0.25)])
def test_dropout_schedule(schedule, middle):
    scheduler = TemporalDropoutScheduler(0.25, 100, schedule, min_rate=0.05)
    assert scheduler.get_dropout_rate(0) == pytest.approx(0.25)
    assert scheduler.get_dropout_rate(50) == pytest.approx(middle)
    end = 0.25 if schedule == "constant" else 0.05
    assert scheduler.get_dropout_rate(100) == pytest.approx(end)
    assert scheduler.get_dropout_rate(500) == pytest.approx(end)


def test_unknown_schedule_is_rejected():
    with pytest.raises(ValueError):
        TemporalDropoutScheduler(0.1, 10, "exponential")


def test_route_sae_learns_values_outside_zero_to_one():
    torch.manual_seed(0)
    data = torch.randn(256, 8) * 5
    sae = RouteSAE(8, 32)
    optimizer = torch.optim.Adam(sae.parameters(), lr=1e-2)
    for _ in range(400):
        optimizer.zero_grad()
        loss = ((sae(data)[0] - data) ** 2).mean()
        loss.backward()
        optimizer.step()
    assert loss.item() < 0.05 * data.var().item()


def test_steering_shifts_output_along_the_feature_and_is_removed_after():
    sae, layer, x = RouteSAE(4, 6), nn.Linear(4, 4), torch.randn(3, 4)
    plain = layer(x)
    with steer_features(layer, sae, {2: 1.5}):
        steered = layer(x)
    direction = nn.functional.normalize(sae.decoder.weight[:, 2], dim=0)
    torch.testing.assert_close(steered - plain, (1.5 * direction).expand(3, 4))
    torch.testing.assert_close(layer(x), plain)


def test_lion_matches_the_published_update():
    p = nn.Parameter(torch.tensor([1.0, -2.0]))
    optimizer = Lion([p], lr=0.1, betas=(0.9, 0.99), weight_decay=0.5)
    p.grad = torch.tensor([3.0, -0.001])
    optimizer.step()
    # decay by lr * wd, then a step of size lr against the gradient's sign
    torch.testing.assert_close(p.detach(), torch.tensor([0.95 - 0.1, -1.9 + 0.1]))
    p.grad = torch.tensor([-0.01, 0.0])  # too small to overturn the momentum
    optimizer.step()
    torch.testing.assert_close(p.detach(), torch.tensor([0.85 * 0.95 - 0.1, -1.8 * 0.95 + 0.1]))


@pytest.mark.parametrize("name", sorted(BENCHMARKS))
def test_benchmarks_are_reproducible_and_answerable(name):
    items = build_benchmark(name, num_items=20, seed=1)
    assert items == build_benchmark(name, num_items=20, seed=1)
    assert items != build_benchmark(name, num_items=20, seed=2)
    for item in items:
        assert len(set(item.choices)) == len(item.choices)
        assert all(choice in item.context for choice in item.choices)
    assert len({item.answer for item in items}) > 1  # the answer's position varies


def test_interference_answer_is_the_newer_fact():
    for item in build_benchmark("memory_interference", num_items=10):
        assert f"got the {item.choices[item.answer]}." in item.context
