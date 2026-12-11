from dataclasses import replace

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


def _next_identifier(
    prefix: str,
    existing: tuple[str, ...],
) -> str:
    used = set(existing)
    index = 1

    while f"{prefix}_{index}" in used:
        index += 1

    return f"{prefix}_{index}"


class RoadAnnotationSession:
    """Manage validated road annotations without GUI dependencies."""

    def __init__(
        self,
        dataset: RoadAnnotationDataset,
    ) -> None:
        if not isinstance(dataset, RoadAnnotationDataset):
            raise ValueError("Expected RoadAnnotationDataset")

        self._dataset = dataset
        self._saved_dataset = dataset
        self._current_index = 0

        self._undo_history: list[tuple[int, RoadAnnotationDataset]] = []

        self._redo_history: list[tuple[int, RoadAnnotationDataset]] = []

    @property
    def dataset(self) -> RoadAnnotationDataset:
        return self._dataset

    @property
    def current_index(self) -> int:
        return self._current_index

    @property
    def current_record(self) -> ImageRoadAnnotation:
        return self._dataset.records[self._current_index]

    @property
    def image_count(self) -> int:
        return self._dataset.sample_count

    @property
    def verified_count(self) -> int:
        return self._dataset.verified_count

    @property
    def is_dirty(self) -> bool:
        return self._dataset != self._saved_dataset

    @property
    def can_undo(self) -> bool:
        return bool(self._undo_history)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo_history)

    @property
    def has_previous(self) -> bool:
        return self._current_index > 0

    @property
    def has_next(self) -> bool:
        return self._current_index < self.image_count - 1

    def select_image(
        self,
        index: int,
    ) -> ImageRoadAnnotation:
        if type(index) is not int:
            raise ValueError("Image index must be an integer")

        if not 0 <= index < self.image_count:
            raise ValueError("Image index is outside the dataset")

        self._current_index = index

        return self.current_record

    def select_image_by_id(
        self,
        image_id: str,
    ) -> ImageRoadAnnotation:
        for index, record in enumerate(self._dataset.records):
            if record.image_id == image_id:
                return self.select_image(index)

        raise ValueError(f"Unknown image ID: {image_id}")

    def next_image(self) -> ImageRoadAnnotation:
        if not self.has_next:
            raise ValueError("Already at the final image")

        return self.select_image(self._current_index + 1)

    def previous_image(self) -> ImageRoadAnnotation:
        if not self.has_previous:
            raise ValueError("Already at the first image")

        return self.select_image(self._current_index - 1)

    def next_unverified_image(
        self,
    ) -> ImageRoadAnnotation | None:
        for offset in range(1, self.image_count + 1):
            index = (self._current_index + offset) % self.image_count

            if not self._dataset.records[index].is_verified:
                return self.select_image(index)

        return None

    def _commit_record(
        self,
        record: ImageRoadAnnotation,
    ) -> ImageRoadAnnotation:
        current = self.current_record

        if record.image_id != current.image_id:
            raise ValueError("Cannot change image identity")

        if record.image_path != current.image_path:
            raise ValueError("Cannot change image path")

        if record == current:
            return current

        records = list(self._dataset.records)
        records[self._current_index] = record

        updated_dataset = replace(
            self._dataset,
            records=tuple(records),
        )

        self._undo_history.append(
            (
                self._current_index,
                self._dataset,
            )
        )

        self._dataset = updated_dataset
        self._redo_history.clear()

        return record

    def _edit_record(
        self,
        **changes,
    ) -> ImageRoadAnnotation:
        current = self.current_record

        if all(getattr(current, name) == value for name, value in changes.items()):
            return current

        updated = replace(
            current,
            annotation_status="review_required",
            **changes,
        )

        return self._commit_record(updated)

    def undo(self) -> ImageRoadAnnotation:
        if not self.can_undo:
            raise ValueError("No annotation changes to undo")

        index, dataset = self._undo_history.pop()

        self._redo_history.append(
            (
                index,
                self._dataset,
            )
        )

        self._dataset = dataset
        self._current_index = index

        return self.current_record

    def redo(self) -> ImageRoadAnnotation:
        if not self.can_redo:
            raise ValueError("No annotation changes to redo")

        index, dataset = self._redo_history.pop()

        self._undo_history.append(
            (
                index,
                self._dataset,
            )
        )

        self._dataset = dataset
        self._current_index = index

        return self.current_record

    def mark_saved(self) -> None:
        """Record the current dataset as successfully persisted."""

        self._saved_dataset = self._dataset

    def set_image_assessment(
        self,
        road_visibility: str,
        marking_visibility: str,
        image_notes: str,
        limitations: tuple[str, ...],
    ) -> ImageRoadAnnotation:
        """Validate and commit an image assessment as one edit.

        All assessment fields are validated together before the
        dataset or editing history is modified.

        A successful changed assessment creates one undo entry.
        An unchanged assessment preserves the current status and
        editing history.
        """

        return self._edit_record(
            road_visibility=road_visibility,
            marking_visibility=marking_visibility,
            image_notes=image_notes,
            limitations=tuple(limitations),
        )

    def set_visibility(
        self,
        road_visibility: str,
        marking_visibility: str,
    ) -> ImageRoadAnnotation:
        return self._edit_record(
            road_visibility=road_visibility,
            marking_visibility=marking_visibility,
        )

    def set_road_visibility(
        self,
        visibility: str,
    ) -> ImageRoadAnnotation:
        return self._edit_record(
            road_visibility=visibility,
        )

    def set_marking_visibility(
        self,
        visibility: str,
    ) -> ImageRoadAnnotation:
        return self._edit_record(
            marking_visibility=visibility,
        )

    def set_image_notes(
        self,
        notes: str,
    ) -> ImageRoadAnnotation:
        return self._edit_record(
            image_notes=notes,
        )

    def set_image_limitations(
        self,
        limitations: tuple[str, ...],
    ) -> ImageRoadAnnotation:
        return self._edit_record(
            limitations=tuple(limitations),
        )

    def set_driving_side(
        self,
        side: str,
        notes: str = "",
    ) -> ImageRoadAnnotation:
        driving_side = DrivingSideAnnotation(
            side=side,
            notes=notes,
        )

        return self._edit_record(
            driving_side=driving_side,
        )

    def add_road_region(
        self,
        points: tuple[RoadAnnotationPoint, ...],
        material: str = "unknown",
        limitations: tuple[str, ...] = (),
        notes: str = "",
    ) -> RoadRegionAnnotation:
        current = self.current_record

        polygon = RoadAnnotationPolygon(
            points=tuple(points),
        )

        region_id = _next_identifier(
            "road",
            tuple(region.region_id for region in current.road_regions),
        )

        region = RoadRegionAnnotation(
            region_id=region_id,
            polygon=polygon,
            material=material,
            limitations=tuple(limitations),
            notes=notes,
        )

        visibility = current.road_visibility

        if visibility not in ("visible", "uncertain"):
            visibility = "visible"

        self._edit_record(
            road_visibility=visibility,
            road_regions=(
                *current.road_regions,
                region,
            ),
        )

        return region

    def get_road_region(
        self,
        region_id: str,
    ) -> RoadRegionAnnotation:
        for region in self.current_record.road_regions:
            if region.region_id == region_id:
                return region

        raise ValueError(f"Unknown road region ID: {region_id}")

    def update_road_region(
        self,
        region_id: str,
        material: str,
        limitations: tuple[str, ...] = (),
        notes: str = "",
    ) -> RoadRegionAnnotation:
        original = self.get_road_region(region_id)

        updated = replace(
            original,
            material=material,
            limitations=tuple(limitations),
            notes=notes,
        )

        self._replace_road_region(updated)

        return updated

    def replace_road_polygon(
        self,
        region_id: str,
        points: tuple[RoadAnnotationPoint, ...],
    ) -> RoadRegionAnnotation:
        original = self.get_road_region(region_id)

        updated = replace(
            original,
            polygon=RoadAnnotationPolygon(
                points=tuple(points),
            ),
        )

        self._replace_road_region(updated)

        return updated

    def _replace_road_region(
        self,
        updated: RoadRegionAnnotation,
    ) -> None:
        self._edit_record(
            road_regions=tuple(
                updated if region.region_id == updated.region_id else region
                for region in self.current_record.road_regions
            ),
        )

    def delete_road_region(
        self,
        region_id: str,
    ) -> ImageRoadAnnotation:
        self.get_road_region(region_id)

        return self._edit_record(
            road_regions=tuple(
                region
                for region in self.current_record.road_regions
                if region.region_id != region_id
            ),
        )

    def add_road_marking(
        self,
        polylines: tuple[RoadAnnotationPolyline, ...],
        color: str = "unknown",
        pattern: str = "unknown",
        role: str = "unknown",
        limitations: tuple[str, ...] = (),
        notes: str = "",
    ) -> RoadMarkingAnnotation:
        current = self.current_record

        marking_id = _next_identifier(
            "marking",
            tuple(marking.marking_id for marking in current.road_markings),
        )

        marking = RoadMarkingAnnotation(
            marking_id=marking_id,
            polylines=tuple(polylines),
            color=color,
            pattern=pattern,
            role=role,
            limitations=tuple(limitations),
            notes=notes,
        )

        road_visibility = current.road_visibility
        marking_visibility = current.marking_visibility

        if road_visibility not in (
            "visible",
            "uncertain",
        ):
            road_visibility = "visible"

        if marking_visibility not in (
            "visible",
            "uncertain",
        ):
            marking_visibility = "visible"

        self._edit_record(
            road_visibility=road_visibility,
            marking_visibility=marking_visibility,
            road_markings=(
                *current.road_markings,
                marking,
            ),
        )

        return marking

    def get_road_marking(
        self,
        marking_id: str,
    ) -> RoadMarkingAnnotation:
        for marking in self.current_record.road_markings:
            if marking.marking_id == marking_id:
                return marking

        raise ValueError(f"Unknown road marking ID: {marking_id}")

    def update_road_marking(
        self,
        marking_id: str,
        color: str,
        pattern: str,
        role: str,
        limitations: tuple[str, ...] = (),
        notes: str = "",
    ) -> RoadMarkingAnnotation:
        original = self.get_road_marking(marking_id)

        updated = replace(
            original,
            color=color,
            pattern=pattern,
            role=role,
            limitations=tuple(limitations),
            notes=notes,
        )

        self._replace_road_marking(updated)

        return updated

    def _replace_road_marking(
        self,
        updated: RoadMarkingAnnotation,
    ) -> None:
        self._edit_record(
            road_markings=tuple(
                updated if marking.marking_id == updated.marking_id else marking
                for marking in self.current_record.road_markings
            ),
        )

    def append_marking_polyline(
        self,
        marking_id: str,
        points: tuple[RoadAnnotationPoint, ...],
    ) -> RoadMarkingAnnotation:
        original = self.get_road_marking(marking_id)

        polyline = RoadAnnotationPolyline(
            points=tuple(points),
        )

        updated = replace(
            original,
            polylines=(
                *original.polylines,
                polyline,
            ),
        )

        self._replace_road_marking(updated)

        return updated

    def replace_marking_polyline(
        self,
        marking_id: str,
        index: int,
        points: tuple[RoadAnnotationPoint, ...],
    ) -> RoadMarkingAnnotation:
        original = self.get_road_marking(marking_id)

        self._validate_polyline_index(
            original,
            index,
        )

        polylines = list(original.polylines)

        polylines[index] = RoadAnnotationPolyline(
            points=tuple(points),
        )

        updated = replace(
            original,
            polylines=tuple(polylines),
        )

        self._replace_road_marking(updated)

        return updated

    def delete_marking_polyline(
        self,
        marking_id: str,
        index: int,
    ) -> RoadMarkingAnnotation:
        original = self.get_road_marking(marking_id)

        self._validate_polyline_index(
            original,
            index,
        )

        if original.polyline_count == 1:
            raise ValueError(
                "Cannot remove the final polyline. Delete the marking instead."
            )

        updated = replace(
            original,
            polylines=tuple(
                polyline
                for current_index, polyline in enumerate(original.polylines)
                if current_index != index
            ),
        )

        self._replace_road_marking(updated)

        return updated

    @staticmethod
    def _validate_polyline_index(
        marking: RoadMarkingAnnotation,
        index: int,
    ) -> None:
        if type(index) is not int or not 0 <= index < marking.polyline_count:
            raise ValueError("Invalid polyline index")

    def delete_road_marking(
        self,
        marking_id: str,
    ) -> ImageRoadAnnotation:
        self.get_road_marking(marking_id)

        return self._edit_record(
            road_markings=tuple(
                marking
                for marking in self.current_record.road_markings
                if marking.marking_id != marking_id
            ),
        )

    def mark_review_required(
        self,
    ) -> ImageRoadAnnotation:
        updated = replace(
            self.current_record,
            annotation_status="review_required",
        )

        return self._commit_record(updated)

    def verify_current(
        self,
    ) -> ImageRoadAnnotation:
        updated = replace(
            self.current_record,
            annotation_status="verified",
        )

        return self._commit_record(updated)

    def reset_current(
        self,
    ) -> ImageRoadAnnotation:
        current = self.current_record

        updated = ImageRoadAnnotation(
            image_id=current.image_id,
            image_path=current.image_path,
            annotation_status="pending",
        )

        return self._commit_record(updated)
