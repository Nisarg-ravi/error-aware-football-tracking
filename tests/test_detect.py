"""IoU / NMS tests on synthetic boxes. No model, no video, no network."""

import numpy as np
import pytest

from src.detect import (
    DETECTION_COLUMNS,
    batched_nms,
    box_area,
    box_iou,
    detections_to_frame,
    foot_points,
    nms,
)

# --------------------------------------------------------------------------- IoU


def test_iou_identical_box_is_one():
    b = np.array([[10, 20, 50, 80]])
    assert box_iou(b, b)[0, 0] == pytest.approx(1.0)


def test_iou_disjoint_and_touching_are_zero():
    a = np.array([[0, 0, 10, 10]])
    far = np.array([[20, 20, 30, 30]])
    touching = np.array([[10, 0, 20, 10]])  # shares an edge, zero-area intersection
    assert box_iou(a, far)[0, 0] == 0.0
    assert box_iou(a, touching)[0, 0] == 0.0


def test_iou_hand_computed_half_overlap():
    # Two 10x10 boxes shifted by 5 px: inter = 5*10 = 50, union = 100+100-50 = 150.
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[5, 0, 15, 10]])
    assert box_iou(a, b)[0, 0] == pytest.approx(50 / 150)


def test_iou_contained_box_is_area_ratio():
    # Ball (4x4) inside a player box (20x40): IoU = 16 / 800, tiny although fully inside.
    player = np.array([[0, 0, 20, 40]])
    ball = np.array([[8, 30, 12, 34]])
    assert box_iou(player, ball)[0, 0] == pytest.approx(16 / 800)


def test_iou_is_symmetric_and_bounded():
    rng = np.random.default_rng(0)
    xy = rng.uniform(0, 100, size=(30, 2))
    wh = rng.uniform(1, 40, size=(30, 2))
    boxes = np.hstack([xy, xy + wh])
    iou = box_iou(boxes, boxes)
    assert iou.shape == (30, 30)
    np.testing.assert_allclose(iou, iou.T)
    np.testing.assert_allclose(np.diag(iou), 1.0)
    assert (iou >= 0).all() and (iou <= 1 + 1e-12).all()


def test_iou_pairwise_shape():
    a = np.zeros((3, 4)) + [0, 0, 1, 1]
    b = np.zeros((5, 4)) + [0, 0, 1, 1]
    assert box_iou(a, b).shape == (3, 5)


def test_iou_zero_area_boxes_do_not_divide_by_zero():
    z = np.array([[5, 5, 5, 5]])
    assert box_iou(z, z)[0, 0] == 0.0
    assert box_area(np.array([[10, 10, 0, 0]]))[0] == 0.0  # inverted box -> area 0


# --------------------------------------------------------------------------- NMS


def test_nms_suppresses_duplicate_keeps_separate():
    boxes = np.array(
        [
            [0, 0, 10, 10],  # 0: best
            [1, 1, 11, 11],  # 1: IoU with 0 = 81/119 ~ 0.68 -> suppressed at 0.5
            [50, 50, 60, 60],  # 2: far away -> kept
        ]
    )
    scores = np.array([0.9, 0.8, 0.7])
    np.testing.assert_array_equal(nms(boxes, scores, 0.5), [0, 2])


def test_nms_threshold_is_strictly_greater():
    # IoU exactly 1/3 (see half-overlap test with 50/150): kept at threshold 1/3.
    boxes = np.array([[0, 0, 10, 10], [5, 0, 15, 10]])
    scores = np.array([0.9, 0.8])
    assert len(nms(boxes, scores, iou_threshold=50 / 150)) == 2
    assert len(nms(boxes, scores, iou_threshold=0.3)) == 1


def test_nms_returns_score_order_not_input_order():
    boxes = np.array([[0, 0, 10, 10], [100, 100, 110, 110], [200, 200, 210, 210]])
    scores = np.array([0.2, 0.9, 0.5])
    np.testing.assert_array_equal(nms(boxes, scores, 0.5), [1, 2, 0])


def test_nms_occluded_players_failure_mode():
    # Two real players, one half behind the other. IoU ~ 0.6: a 0.5 threshold deletes a
    # real player, 0.7 keeps both. This is why the threshold matters in crowded boxes.
    front = [100, 100, 130, 180]
    behind = [106, 96, 136, 176]
    boxes = np.array([front, behind])
    scores = np.array([0.9, 0.85])
    iou = box_iou(boxes[:1], boxes[1:])[0, 0]
    assert 0.5 < iou < 0.7
    assert len(nms(boxes, scores, 0.5)) == 1
    assert len(nms(boxes, scores, 0.7)) == 2


def test_nms_empty_input():
    assert nms(np.zeros((0, 4)), np.zeros(0)).shape == (0,)


def test_nms_mismatched_lengths_raise():
    with pytest.raises(ValueError):
        nms(np.zeros((2, 4)), np.zeros(3))


def test_batched_nms_does_not_cross_classes():
    # Identical boxes, different classes: plain NMS keeps one, class-aware keeps both.
    boxes = np.array([[0, 0, 10, 10], [0, 0, 10, 10]])
    scores = np.array([0.9, 0.8])
    assert len(nms(boxes, scores, 0.5)) == 1
    assert len(batched_nms(boxes, scores, np.array([0, 32]), 0.5)) == 2
    assert len(batched_nms(boxes, scores, np.array([0, 0]), 0.5)) == 1


def test_nms_matches_torchvision_on_random_boxes():
    torch = pytest.importorskip("torch")
    tv_ops = pytest.importorskip("torchvision.ops")
    rng = np.random.default_rng(42)
    for _ in range(20):
        n = int(rng.integers(1, 60))
        xy = rng.uniform(0, 200, size=(n, 2))
        wh = rng.uniform(5, 60, size=(n, 2))
        boxes = np.hstack([xy, xy + wh])
        scores = rng.permutation(n) / n + 0.01  # distinct scores: no tie-break ambiguity
        thr = float(rng.uniform(0.2, 0.8))
        ours = nms(boxes, scores, thr)
        theirs = tv_ops.nms(torch.from_numpy(boxes), torch.from_numpy(scores), thr).numpy()
        np.testing.assert_array_equal(ours, theirs)


# --------------------------------------------------------------------------- packing


def test_foot_points_are_bottom_centre():
    np.testing.assert_allclose(foot_points(np.array([[10, 20, 30, 100]])), [[20, 100]])


def test_detections_to_frame_columns_and_empty():
    df = detections_to_frame(7, np.array([[0, 0, 10, 20]]), np.array([0.5]), np.array([0.0]))
    assert list(df.columns) == DETECTION_COLUMNS
    assert df.loc[0, "frame"] == 7 and df.loc[0, "foot_y"] == 20
    empty = detections_to_frame(0, np.zeros((0, 4)), np.zeros(0), np.zeros(0))
    assert empty.empty and list(empty.columns) == DETECTION_COLUMNS
