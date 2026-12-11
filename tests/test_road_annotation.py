from dataclasses import FrozenInstanceError, replace
from pathlib import Path

import pytest

from src.evaluation.road_annotation import (
    DrivingSideAnnotation,
    ImageRoadAnnotation,
    RoadAnnotationDataset,
    RoadAnnotationPoint,
    RoadAnnotationPolygon,
    RoadAnnotationPolyline,
    RoadMarkingAnnotation,
    RoadRegionAnnotation,
)


@pytest.fixture
def polygon():
    return RoadAnnotationPolygon(
        points=(
            RoadAnnotationPoint(0.1, 0.5),
            RoadAnnotationPoint(0.9, 0.5),
            RoadAnnotationPoint(0.9, 1.0),
            RoadAnnotationPoint(0.1, 1.0),
        )
    )


@pytest.fixture
def polyline():
    return RoadAnnotationPolyline(
        points=(
            RoadAnnotationPoint(0.5, 0.6),
            RoadAnnotationPoint(0.5, 0.9),
        )
    )


@pytest.fixture
def region(polygon):
    return RoadRegionAnnotation(
        region_id="road_1",
        polygon=polygon,
        material="asphalt",
    )


@pytest.fixture
def marking(polyline):
    return RoadMarkingAnnotation(
        marking_id="marking_1",
        polylines=(polyline,),
        color="yellow",
        pattern="dashed",
        role="center",
    )


@pytest.fixture
def pending_record():
    return ImageRoadAnnotation(
        image_id="image_1",
        image_path=Path("data/evaluation/images/image_1.jpg"),
        annotation_status="pending",
    )


@pytest.fixture
def verified_record(region, marking):
    return ImageRoadAnnotation(
        image_id="image_1",
        image_path=Path("data/evaluation/images/image_1.jpg"),
        annotation_status="verified",
        road_visibility="visible",
        marking_visibility="visible",
        road_regions=(region,),
        road_markings=(marking,),
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
        ),
    )


@pytest.fixture
def dataset(verified_record):
    return RoadAnnotationDataset(
        schema_version=1,
        dataset_type="road_annotation",
        source_manifest=Path("data/evaluation/manifest.csv"),
        source_split="development",
        path_base="repository_root",
        records=(verified_record,),
    )


def test_valid_point():
    point = RoadAnnotationPoint(0.25, 0.75)

    assert point.as_tuple() == (0.25, 0.75)


def test_boundary_coordinates():
    assert RoadAnnotationPoint(0.0, 1.0).as_tuple() == (0.0, 1.0)


@pytest.mark.parametrize(
    "value",
    [
        -0.01,
        1.01,
        float("nan"),
        float("inf"),
        float("-inf"),
        True,
        "0.5",
        None,
    ],
)
def test_invalid_coordinates(value):
    with pytest.raises(ValueError):
        RoadAnnotationPoint(value, 0.5)

    with pytest.raises(ValueError):
        RoadAnnotationPoint(0.5, value)


def test_point_is_immutable():
    point = RoadAnnotationPoint(0.2, 0.3)

    with pytest.raises(FrozenInstanceError):
        point.x = 0.8


def test_polygon_area(polygon):
    assert polygon.area == pytest.approx(0.4)

    assert polygon.point_count == 4


def test_polygon_requires_three_points():
    with pytest.raises(ValueError):
        RoadAnnotationPolygon(
            points=(
                RoadAnnotationPoint(0.0, 0.0),
                RoadAnnotationPoint(1.0, 1.0),
            )
        )


def test_duplicate_polygon_points():
    with pytest.raises(ValueError):
        RoadAnnotationPolygon(
            points=(
                RoadAnnotationPoint(0.0, 0.0),
                RoadAnnotationPoint(1.0, 0.0),
                RoadAnnotationPoint(0.0, 0.0),
            )
        )


def test_collinear_polygon_rejected():
    with pytest.raises(ValueError):
        RoadAnnotationPolygon(
            points=(
                RoadAnnotationPoint(0.0, 0.0),
                RoadAnnotationPoint(0.5, 0.5),
                RoadAnnotationPoint(1.0, 1.0),
            )
        )


def test_self_intersecting_polygon_rejected():
    with pytest.raises(ValueError):
        RoadAnnotationPolygon(
            points=(
                RoadAnnotationPoint(0.0, 0.0),
                RoadAnnotationPoint(1.0, 1.0),
                RoadAnnotationPoint(0.0, 1.0),
                RoadAnnotationPoint(1.0, 0.0),
            )
        )


def test_valid_concave_polygon():
    polygon = RoadAnnotationPolygon(
        points=(
            RoadAnnotationPoint(0.0, 0.0),
            RoadAnnotationPoint(1.0, 0.0),
            RoadAnnotationPoint(0.5, 0.5),
            RoadAnnotationPoint(1.0, 1.0),
            RoadAnnotationPoint(0.0, 1.0),
        )
    )

    assert polygon.area == pytest.approx(0.75)


def test_polyline_counts(polyline):
    assert polyline.point_count == 2

    assert polyline.segment_count == 1


def test_polyline_requires_two_points():
    with pytest.raises(ValueError):
        RoadAnnotationPolyline(points=(RoadAnnotationPoint(0.5, 0.5),))


def test_duplicate_consecutive_polyline_points():
    with pytest.raises(ValueError):
        RoadAnnotationPolyline(
            points=(
                RoadAnnotationPoint(0.5, 0.5),
                RoadAnnotationPoint(0.5, 0.5),
            )
        )


def test_region_known_material(region):
    assert region.has_known_material


def test_region_unknown_material(region):
    result = replace(region, material="unknown")

    assert not result.has_known_material


def test_invalid_material(region):
    with pytest.raises(ValueError):
        replace(region, material="invalid")


def test_empty_region_id(region):
    with pytest.raises(ValueError):
        replace(region, region_id=" ")


def test_invalid_region_limitation(region):
    with pytest.raises(ValueError):
        replace(region, limitations=("invalid",))


def test_duplicate_region_limitations(region):
    with pytest.raises(ValueError):
        replace(region, limitations=("blur", "blur"))


def test_valid_region_limitations(region):
    result = replace(
        region,
        limitations=("blur", "occlusion"),
    )

    assert result.limitations == ("blur", "occlusion")


def test_marking_attributes(marking):
    assert marking.has_known_color
    assert marking.has_known_pattern
    assert marking.has_known_role
    assert marking.polyline_count == 1


@pytest.mark.parametrize(
    "field",
    [
        "color",
        "pattern",
        "role",
    ],
)
def test_invalid_marking_attribute(marking, field):
    with pytest.raises(ValueError):
        replace(marking, **{field: "invalid"})


def test_unknown_marking_attributes(marking):
    result = replace(
        marking,
        color="unknown",
        pattern="unknown",
        role="unknown",
    )

    assert not result.has_known_color
    assert not result.has_known_pattern
    assert not result.has_known_role


def test_empty_marking_id(marking):
    with pytest.raises(ValueError):
        replace(marking, marking_id="")


def test_marking_requires_polyline(marking):
    with pytest.raises(ValueError):
        replace(marking, polylines=())


def test_duplicate_marking_polylines(marking, polyline):
    with pytest.raises(ValueError):
        replace(
            marking,
            polylines=(polyline, polyline),
        )


def test_disconnected_marking_segments(marking, polyline):
    second = RoadAnnotationPolyline(
        points=(
            RoadAnnotationPoint(0.5, 0.2),
            RoadAnnotationPoint(0.5, 0.4),
        )
    )

    result = replace(
        marking,
        polylines=(polyline, second),
    )

    assert result.polyline_count == 2


@pytest.mark.parametrize(
    "side",
    [
        "left",
        "right",
    ],
)
def test_determinate_driving_side(side):
    result = DrivingSideAnnotation(
        side=side,
        notes="Observed traffic orientation supports this assessment.",
    )

    assert result.is_determinate


@pytest.mark.parametrize(
    "side",
    [
        "left",
        "right",
    ],
)
def test_determinate_driving_side_requires_notes(side):
    with pytest.raises(ValueError):
        DrivingSideAnnotation(side=side)


@pytest.mark.parametrize(
    "side",
    [
        "unknown",
        "indeterminate",
    ],
)
def test_indeterminate_driving_side(side):
    assert not DrivingSideAnnotation(side=side).is_determinate


def test_invalid_driving_side():
    with pytest.raises(ValueError):
        DrivingSideAnnotation(side="invalid")


def test_pending_record(pending_record):
    assert not pending_record.is_verified

    assert pending_record.region_count == 0
    assert pending_record.marking_count == 0

    assert pending_record.road_visibility == "unknown"
    assert pending_record.marking_visibility == "unknown"


def test_pending_record_rejects_annotations(pending_record, region):
    with pytest.raises(ValueError):
        replace(
            pending_record,
            road_visibility="visible",
            road_regions=(region,),
        )


def test_pending_record_rejects_assessed_visibility(pending_record):
    with pytest.raises(ValueError):
        replace(
            pending_record,
            road_visibility="absent",
        )


def test_verified_record(verified_record):
    assert verified_record.is_verified
    assert verified_record.has_visible_road
    assert verified_record.has_visible_markings

    assert verified_record.region_count == 1
    assert verified_record.marking_count == 1
    assert verified_record.known_material_count == 1


def test_invalid_annotation_status(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            annotation_status="invalid",
        )


def test_invalid_road_visibility(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_visibility="invalid",
        )


def test_invalid_marking_visibility(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            marking_visibility="invalid",
        )


def test_empty_image_id(verified_record):
    with pytest.raises(ValueError):
        replace(verified_record, image_id="")


def test_duplicate_region_ids(verified_record, region):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_regions=(region, region),
        )


def test_duplicate_marking_ids(verified_record, marking):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_markings=(marking, marking),
        )


def test_verified_visible_road_requires_polygon(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_regions=(),
        )


def test_verified_visible_marking_requires_polyline(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_markings=(),
        )


def test_verified_record_requires_assessed_driving_side(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            driving_side=DrivingSideAnnotation(),
        )


def test_absent_road_rejects_regions(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_visibility="absent",
        )


def test_absent_road_rejects_visible_markings(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_visibility="absent",
            road_regions=(),
        )


def test_absent_markings_reject_annotations(verified_record):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            marking_visibility="absent",
        )


def test_verified_absent_road():
    result = ImageRoadAnnotation(
        image_id="image_2",
        image_path=Path("image_2.jpg"),
        annotation_status="verified",
        road_visibility="absent",
        marking_visibility="not_visible",
        driving_side=DrivingSideAnnotation(
            side="indeterminate",
        ),
        image_notes="Image shows a pedestrian courtyard without a road.",
    )

    assert result.is_verified
    assert not result.has_visible_road
    assert not result.has_visible_markings


def test_verified_absent_road_requires_notes():
    with pytest.raises(ValueError):
        ImageRoadAnnotation(
            image_id="image_2",
            image_path=Path("image_2.jpg"),
            annotation_status="verified",
            road_visibility="absent",
            marking_visibility="not_visible",
            driving_side=DrivingSideAnnotation(
                side="indeterminate",
            ),
        )


def test_not_visible_markings_distinct_from_absent(verified_record):
    hidden = replace(
        verified_record,
        marking_visibility="not_visible",
        road_markings=(),
        image_notes="Marking locations are occluded.",
    )

    absent = replace(
        verified_record,
        marking_visibility="absent",
        road_markings=(),
        image_notes="Visible road surface has no markings.",
    )

    assert hidden.marking_visibility != absent.marking_visibility

    assert not hidden.has_visible_markings
    assert not absent.has_visible_markings


def test_verified_unknown_material_requires_notes(
    verified_record,
    region,
):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_regions=(replace(region, material="unknown"),),
        )


def test_verified_unknown_material_with_notes(
    verified_record,
    region,
):
    result = replace(
        verified_record,
        road_regions=(
            replace(
                region,
                material="unknown",
                notes="Surface material cannot be distinguished.",
            ),
        ),
    )

    assert result.is_verified
    assert result.known_material_count == 0


def test_verified_unknown_marking_requires_notes(
    verified_record,
    marking,
):
    with pytest.raises(ValueError):
        replace(
            verified_record,
            road_markings=(replace(marking, role="unknown"),),
        )


def test_verified_unknown_marking_with_notes(
    verified_record,
    marking,
):
    result = replace(
        verified_record,
        road_markings=(
            replace(
                marking,
                role="unknown",
                notes="Road boundaries are outside the image.",
            ),
        ),
    )

    assert result.is_verified
    assert not result.road_markings[0].has_known_role


def test_review_required_allows_incomplete_annotations():
    result = ImageRoadAnnotation(
        image_id="image_3",
        image_path=Path("image_3.jpg"),
        annotation_status="review_required",
        road_visibility="visible",
    )

    assert not result.is_verified
    assert result.region_count == 0


def test_dataset_counts(dataset):
    assert dataset.sample_count == 1
    assert dataset.region_count == 1
    assert dataset.marking_count == 1
    assert dataset.verified_count == 1
    assert dataset.visible_road_count == 1
    assert dataset.visible_marking_count == 1
    assert dataset.determinate_driving_side_count == 0


def test_verified_dataset(dataset, verified_record):
    assert dataset.is_fully_verified

    assert dataset.verified_records == (verified_record,)

    assert dataset.require_verified_records() == (verified_record,)


def test_unverified_dataset(dataset, pending_record):
    result = replace(
        dataset,
        records=(pending_record,),
    )

    assert not result.is_fully_verified
    assert result.verified_count == 0

    with pytest.raises(ValueError):
        result.require_verified_records()


def test_partially_verified_dataset(dataset, pending_record):
    second = replace(
        pending_record,
        image_id="image_2",
        image_path=Path("image_2.jpg"),
    )

    result = replace(
        dataset,
        records=dataset.records + (second,),
    )

    assert result.sample_count == 2
    assert result.verified_count == 1
    assert not result.is_fully_verified

    with pytest.raises(ValueError):
        result.require_verified_records()


@pytest.mark.parametrize(
    "version",
    [
        0,
        2,
        True,
        1.0,
        "1",
    ],
)
def test_invalid_schema_version(dataset, version):
    with pytest.raises(ValueError):
        replace(dataset, schema_version=version)


def test_invalid_dataset_type(dataset):
    with pytest.raises(ValueError):
        replace(
            dataset,
            dataset_type="text_annotation",
        )


def test_invalid_source_split(dataset):
    with pytest.raises(ValueError):
        replace(dataset, source_split="invalid")


def test_invalid_path_base(dataset):
    with pytest.raises(ValueError):
        replace(dataset, path_base="absolute")


def test_empty_dataset(dataset):
    with pytest.raises(ValueError):
        replace(dataset, records=())


def test_duplicate_dataset_image_ids(dataset, verified_record):
    second = replace(
        verified_record,
        image_path=Path("another_image.jpg"),
    )

    with pytest.raises(ValueError):
        replace(
            dataset,
            records=(verified_record, second),
        )


def test_duplicate_dataset_image_paths(dataset, verified_record):
    second = replace(
        verified_record,
        image_id="another_image",
    )

    with pytest.raises(ValueError):
        replace(
            dataset,
            records=(verified_record, second),
        )


def test_dataset_determinate_driving_side(dataset, verified_record):
    record = replace(
        verified_record,
        driving_side=DrivingSideAnnotation(
            side="left",
            notes="Visible traffic orientation supports left-side driving.",
        ),
    )

    result = replace(
        dataset,
        records=(record,),
    )

    assert result.determinate_driving_side_count == 1
