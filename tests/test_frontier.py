from pareto_infer.evaluation.correctness import mean_kl, top1_agreement
from pareto_infer.evaluation.statistics import cautious
from pareto_infer.frontier.dominance import dominates, hypervolume
from pareto_infer.spec import Constraints, Goal, Objective, SearchSpace


def test_hypervolume_two_points():
    # (2, 2) contributes 4 and (3, 1) adds the exclusive column of 1.
    assert hypervolume([[2, 2], [3, 1]], [0, 0]) == 5


def test_dominated_point_adds_no_volume():
    assert hypervolume([[2, 2], [1, 1]], [0, 0]) == 4


def test_dominance_respects_noise():
    directions = ["max", "max"]
    scales = [100, 100]
    assert dominates([110, 110], [100, 100], directions, noise_fraction=0.015, scales=scales)
    # 1% on both axes is inside the 1.5% margin, so it is not a strict improvement.
    assert not dominates([101, 101], [100, 100], directions, noise_fraction=0.015, scales=scales)


def test_cautious_bound_is_the_low_side_for_a_maximized_metric():
    bound = cautious([100, 100, 80], "max")
    assert bound < 100


def test_top1_and_kl():
    assert top1_agreement([[1, 2, 3]], [[1, 2, 4]]) == 2 / 3
    kl = mean_kl([[{1: 0.0, 2: -2.0}]], [[{1: -2.0, 2: 0.0}]])
    assert kl > 0


def test_goal_rejects_a_metric_that_is_both_constraint_and_objective():
    try:
        Goal(
            model_id="m",
            dtype="bfloat16",
            pin_to_shm=False,
            tensor_parallel=1,
            engine_selection="auto",
            engine_include=[],
            baseline_engine=None,
            allowed_engines=[],
            port=8000,
            gpus=[],
            workload="chat-medium",
            concurrencies=[1],
            constraints=Constraints(ttft_p99_ms=200),
            objectives=[Objective("ttft_p99_ms", [1], "min")],
            search=SearchSpace(),
            agent_command=None,
            step_timeout_sec=30,
            max_hours=1,
        )
    except ValueError as exc:
        assert "both" in str(exc)
    else:
        raise AssertionError("expected overlap to be rejected")


def test_top_k_boundary_swap_is_not_treated_as_missing_probability():
    drift = mean_kl(
        [[{"a": -0.05, "b": -4.0}]],
        [[{"a": -0.05, "c": -4.0}]],
    )
    assert drift < 0.008


def test_latency_progress_guard_rejects_larger_tail_or_throughput_regressions(tmp_path):
    from pareto_infer.frontier.dominance import advances_search, search_metrics
    from test_supervisor import _repo, _stats

    goal = _repo(tmp_path)
    baseline = search_metrics([_stats(10, ttft=500, itl=45)], goal)
    assert advances_search(search_metrics([_stats(10, ttft=300, itl=45)], goal), baseline, goal)
    assert not advances_search(search_metrics([_stats(10, ttft=300, itl=55)], goal), baseline, goal)
    assert not advances_search(search_metrics([_stats(9, ttft=300, itl=45)], goal), baseline, goal)
