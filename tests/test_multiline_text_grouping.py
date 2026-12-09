import pytest

from src.analysis.text_grouper import TextGrouper
from src.core.evidence import Evidence


def make_evidence(
    text,
    left,
    top,
    right,
    bottom,
    confidence=0.9,
):
    return Evidence(
        evidence_type="text",
        value=text,
        confidence=confidence,
        source="ocr",
        location={
            "bounding_box": [
                [left, top],
                [right, top],
                [right, bottom],
                [left, bottom],
            ],
            "image_width": 1000,
            "image_height": 1000,
        },
    )


def test_vertical_text_grouping():
    evidence = [
        (
            0,
            make_evidence("SHARED", 100, 100, 180, 120),
        ),
        (
            1,
            make_evidence("ZONE", 110, 123, 170, 143),
        ),
    ]

    groups = TextGrouper().group(evidence)

    assert len(groups) == 1
    assert groups[0].text == "SHARED ZONE"
    assert groups[0].evidence_indices == (0, 1)
    assert groups[0].is_reconstructed


def test_vertical_grouping_can_be_disabled():
    evidence = [
        (
            0,
            make_evidence("SHARED", 100, 100, 180, 120),
        ),
        (
            1,
            make_evidence("ZONE", 110, 123, 170, 143),
        ),
    ]

    groups = TextGrouper(enable_vertical_grouping=False).group(evidence)

    assert len(groups) == 2


def test_vertical_order_is_spatial():
    evidence = [
        (
            0,
            make_evidence("GROSSO", 100, 123, 180, 143),
        ),
        (
            1,
            make_evidence("CAPIM", 110, 100, 170, 120),
        ),
    ]

    groups = TextGrouper().group(evidence)

    assert groups[0].text == "CAPIM GROSSO"
    assert groups[0].evidence_indices == (1, 0)


def test_large_vertical_gap_prevents_grouping():
    evidence = [
        (
            0,
            make_evidence("FIRST", 100, 100, 180, 120),
        ),
        (
            1,
            make_evidence("SECOND", 100, 160, 180, 180),
        ),
    ]

    groups = TextGrouper().group(evidence)

    assert len(groups) == 2


def test_horizontal_misalignment_prevents_grouping():
    evidence = [
        (
            0,
            make_evidence("FIRST", 100, 100, 180, 120),
        ),
        (
            1,
            make_evidence("SECOND", 220, 123, 300, 143),
        ),
    ]

    groups = TextGrouper().group(evidence)

    assert len(groups) == 2


def test_horizontal_grouping_preserved():
    evidence = [
        (
            0,
            make_evidence("NEW", 100, 100, 145, 120),
        ),
        (
            1,
            make_evidence("YORK", 150, 100, 210, 120),
        ),
    ]

    groups = TextGrouper().group(evidence)

    assert len(groups) == 1
    assert groups[0].text == "NEW YORK"


def test_multiline_group_preserves_minimum_confidence():
    evidence = [
        (
            0,
            make_evidence(
                "NEW",
                100,
                100,
                180,
                120,
                confidence=0.9,
            ),
        ),
        (
            1,
            make_evidence(
                "YORK",
                100,
                123,
                180,
                143,
                confidence=0.4,
            ),
        ),
    ]

    groups = TextGrouper().group(evidence)

    assert groups[0].confidence == pytest.approx(0.4)


def test_group_fragment_limit():
    evidence = [
        (
            index,
            make_evidence(
                str(index),
                100,
                100 + index * 23,
                180,
                120 + index * 23,
            ),
        )
        for index in range(5)
    ]

    groups = TextGrouper(max_fragments=2).group(evidence)

    assert all(len(group.fragments) <= 2 for group in groups)

    indices = [index for group in groups for index in group.evidence_indices]

    assert sorted(indices) == list(range(5))


@pytest.mark.parametrize(
    "parameters",
    [
        {"min_horizontal_overlap": 0},
        {"min_horizontal_overlap": 1.1},
        {"max_vertical_gap": -1},
        {"max_vertical_gap": float("nan")},
        {"max_vertical_center_offset": -1},
        {"max_vertical_center_offset": float("inf")},
    ],
)
def test_invalid_vertical_configuration(parameters):
    with pytest.raises(ValueError):
        TextGrouper(**parameters)
