import pytest

from src.posttraining.sft.compare_losses import best_point, read_eval_points, report

LOG = """noise {'eval_loss': '1.5', 'eval_runtime': '30.1', 'epoch': '0'}
[1A{'loss': '1.2', 'grad_norm': '117.4', 'epoch': '0.025'}
[1A 12%|...| 2/50 {'loss': '1.0', 'grad_norm': '9', 'epoch': '0.05'}
{'eval_loss': '0.9', 'eval_runtime': '29.8', 'epoch': '0.05'}
{'loss': '0.6', 'epoch': '0.075'}
{'loss': '0.4', 'epoch': '0.1'}
{'eval_loss': '0.95', 'eval_runtime': '29.9', 'epoch': '0.1'}
{'train_runtime': '514.9', 'train_loss': '0.8', 'epoch': '0.1'}
"""


def test_read_eval_points_counts_steps_and_averages_the_window_since_the_last_eval():
    points = read_eval_points(LOG)

    assert [(p.step, p.eval_loss, p.train_loss) for p in points] == [(0, 1.5, None), (2, 0.9, 1.1), (4, 0.95, 0.5)]
    assert points[2].gap == pytest.approx(0.45)
    assert points[0].gap is None


def test_best_point_is_the_lowest_eval_loss_and_the_report_names_its_checkpoint():
    points = read_eval_points(LOG)

    assert best_point(points).step == 2
    assert report(points).endswith("Best: step 2, eval loss 0.9000 -> checkpoint-2")


def test_a_log_without_eval_is_refused():
    with pytest.raises(ValueError, match="no eval_loss"):
        best_point(read_eval_points("{'loss': '1.0', 'epoch': '0.1'}"))
