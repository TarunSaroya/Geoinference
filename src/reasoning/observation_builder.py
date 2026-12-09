from collections.abc import Sequence
from copy import deepcopy
from math import isfinite
from typing import Any

from src.analysis.text_script import analyze_text_script
from src.core.evidence import Evidence
from src.core.meta import GeographicMeta
from src.knowledge.meta_catalog import META_CATALOG
from src.reasoning.observation import (
    ConfidenceStatus,
    GeographicObservation,
    GeographicObservationSet,
    ObservationProvenance,
)

CATALOG_FAMILIES = {definition.name: definition.category for definition in META_CATALOG}


SEMANTIC_PRESENCE_CLASSES = {
    "road_presence": "road",
    "vegetation_presence": "vegetation",
    "terrain_presence": "terrain",
    "building_presence": "building",
    "pole_presence": "pole",
    "traffic_sign_presence": "traffic sign",
    "traffic_light_presence": "traffic light",
}


SEMANTIC_FAMILIES = {
    "road": "road",
    "vegetation": "environment",
    "terrain": "environment",
    "building": "architecture",
    "pole": "infrastructure",
    "traffic sign": "signs",
    "traffic light": "signs",
    "car": "vehicles",
    "truck": "vehicles",
    "bus": "vehicles",
    "train": "vehicles",
    "motorcycle": "vehicles",
    "bicycle": "vehicles",
    "sky": "environment",
    "sidewalk": "road",
    "wall": "architecture",
    "fence": "street_furniture",
}


META_FAMILIES = {
    "road_presence": "road",
    "vegetation_presence": "environment",
    "terrain_presence": "environment",
    "building_presence": "architecture",
    "pole_presence": "infrastructure",
    "traffic_light_presence": "signs",
}


META_LIMITATIONS = {
    "road_geometry": (
        "Image-space line geometry is not compass direction.",
        "Driving side has not been established.",
        "Detected lines are not necessarily road boundaries.",
    ),
    "road_surface_characteristics": (
        "Measurements describe the lower image region.",
        "Road surface identity and material are not verified.",
    ),
    "lane_marking_candidates": (
        "Bright elongated regions are not verified lane markings.",
        "Marking color conventions have not been established.",
    ),
    "lane_marking_distribution": (
        "Derived from the same lane-marking candidates.",
        "Spatial distribution does not establish driving side.",
    ),
    "vegetation_presence": (
        "Vegetation species and biome are unknown.",
        "Image coverage is not regional vegetation coverage.",
    ),
    "terrain_presence": (
        "Semantic terrain presence does not establish elevation.",
        "Mountain presence and mountain ranges are unknown.",
    ),
    "building_presence": ("Architectural style and building materials are unknown.",),
    "pole_presence": (
        "Pole class does not establish utility-pole identity.",
        "Pole material and structural type are unknown.",
    ),
    "utility_pole_candidates": (
        "Connected semantic regions are not verified pole instances.",
        "Pole material and national design are unknown.",
    ),
    "overhead_wire_candidates": (
        "Line segments may represent branches or roof edges.",
        "Electrical wiring identity is not verified.",
    ),
    "traffic_sign_presence": (
        "Sign shape, color and national conventions are unknown.",
    ),
    "traffic_light_presence": ("Traffic-light configuration and style are unknown.",),
    "road_presence": ("Road presence does not establish traffic direction.",),
}


class GeographicObservationBuilder:
    def _confidence(
        self,
        confidence: float,
        source: str,
        metadata: dict[str, Any],
    ) -> tuple[float | None, ConfidenceStatus]:
        if metadata.get("confidence_status") == "not_calibrated":
            return None, "not_calibrated"

        value = float(confidence)

        if not isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Observation confidence must be between 0 and 1")

        if source in {"ocr", "semantic_scene"}:
            return value, "model_reported"

        return value, "heuristic"

    def _meta_family(
        self,
        meta: GeographicMeta,
    ) -> str:
        return META_FAMILIES.get(
            meta.meta_type,
            CATALOG_FAMILIES.get(
                meta.meta_type,
                "other",
            ),
        )

    def _related_evidence(
        self,
        meta: GeographicMeta,
        evidence: Sequence[Evidence],
        evidence_offset: int,
    ) -> tuple[int, ...]:
        if meta.source == "road":
            return tuple(
                evidence_offset + index
                for index, item in enumerate(evidence)
                if item.source == "road" and item.evidence_type == "road"
            )

        semantic_class = SEMANTIC_PRESENCE_CLASSES.get(meta.meta_type)

        if meta.meta_type == "utility_pole_candidates":
            semantic_class = "pole"

        if semantic_class is not None:
            return tuple(
                evidence_offset + index
                for index, item in enumerate(evidence)
                if item.source == "semantic_scene"
                and item.evidence_type == "semantic_scene"
                and item.value == semantic_class
            )

        return ()

    def _meta_correlation(
        self,
        meta: GeographicMeta,
        extractor_result_index: int,
    ) -> str:
        prefix = f"extractor:{extractor_result_index}"

        if meta.source == "road":
            return f"{prefix}:road"

        if meta.source == "wiring":
            return f"{prefix}:wiring"

        if meta.meta_type == "utility_pole_candidates":
            return f"{prefix}:semantic:pole"

        semantic_class = SEMANTIC_PRESENCE_CLASSES.get(meta.meta_type)

        if semantic_class is not None:
            return f"{prefix}:semantic:{semantic_class}"

        return f"{prefix}:meta:{meta.meta_type}"

    def _build_meta_observation(
        self,
        meta: GeographicMeta,
        meta_index: int,
        evidence_indices: tuple[int, ...],
        extractor_result_index: int,
    ) -> GeographicObservation:
        confidence, confidence_status = self._confidence(
            meta.confidence,
            meta.source,
            meta.metadata,
        )

        limitations = META_LIMITATIONS.get(
            meta.meta_type,
            ("Geographic discriminative value is not established.",),
        )

        return GeographicObservation(
            observation_id=f"meta:{meta_index}",
            family=self._meta_family(meta),
            feature_type=meta.meta_type,
            value={
                "description": deepcopy(meta.observation),
                "measurements": deepcopy(meta.metadata),
            },
            provenance=ObservationProvenance(
                source=meta.source,
                extractor_result_index=extractor_result_index,
                evidence_indices=evidence_indices,
                meta_indices=(meta_index,),
                correlation_id=self._meta_correlation(
                    meta,
                    extractor_result_index,
                ),
            ),
            detection_confidence=confidence,
            confidence_status=confidence_status,
            geographic_reliability=None,
            status="unassessed",
            reason=(
                "Visual observation available; "
                "geographic compatibility is not implemented."
            ),
            limitations=limitations,
            spatial=deepcopy(meta.spatial),
        )

    def _build_evidence_observation(
        self,
        evidence: Evidence,
        evidence_index: int,
        extractor_result_index: int,
    ) -> GeographicObservation:
        confidence, confidence_status = self._confidence(
            evidence.confidence,
            evidence.source,
            evidence.metadata,
        )

        prefix = f"extractor:{extractor_result_index}"

        family = "other"
        feature_type = evidence.evidence_type

        correlation_id = f"{prefix}:evidence:{evidence_index}"

        limitations = ("Geographic discriminative value is not established.",)

        value = {
            "observation": deepcopy(evidence.value),
            "measurements": deepcopy(evidence.metadata),
        }

        status = "unassessed"

        reason = "Geographic compatibility is not implemented."

        if evidence.evidence_type == "text" and evidence.source == "ocr":
            family = "text"
            feature_type = "detected_text"

            correlation_id = f"{prefix}:ocr:{evidence_index}"

            limitations = (
                "OCR transcription may contain recognition errors.",
                "Visible text does not necessarily describe its location.",
            )

            reason = (
                "Geographic text is evaluated by the existing text reasoning subsystem."
            )

        elif evidence.evidence_type == "semantic_scene":
            semantic_class = str(evidence.value)

            family = SEMANTIC_FAMILIES.get(
                semantic_class,
                "scene",
            )

            feature_type = f"semantic_{semantic_class.replace(' ', '_')}"

            correlation_id = f"{prefix}:semantic:{semantic_class}"

            limitations = (
                "Semantic segmentation identifies broad scene classes.",
                "Image-level presence is not a geographic distribution.",
            )

        elif evidence.evidence_type == "scene":
            family = "scene"

            feature_type = str(
                evidence.metadata.get(
                    "feature",
                    "scene_characteristic",
                )
            )

            correlation_id = f"{prefix}:scene"

            limitations = (
                "Scene statistics may depend on lighting and camera settings.",
            )

        elif evidence.evidence_type == "road":
            family = "road"
            feature_type = "road_geometry"
            correlation_id = f"{prefix}:road"

            limitations = META_LIMITATIONS["road_geometry"]

        else:
            status = "unsupported"

            reason = (
                "No normalized geographic interpretation "
                "is defined for this evidence type."
            )

        return GeographicObservation(
            observation_id=f"evidence:{evidence_index}",
            family=family,
            feature_type=feature_type,
            value=value,
            provenance=ObservationProvenance(
                source=evidence.source,
                extractor_result_index=extractor_result_index,
                evidence_indices=(evidence_index,),
                correlation_id=correlation_id,
            ),
            detection_confidence=confidence,
            confidence_status=confidence_status,
            geographic_reliability=None,
            status=status,
            reason=reason,
            limitations=limitations + tuple(evidence.warnings),
            spatial=deepcopy(evidence.location),
        )

    def _build_script_observation(
        self,
        evidence: Evidence,
        evidence_index: int,
        extractor_result_index: int,
    ) -> GeographicObservation | None:
        if (
            evidence.evidence_type != "text"
            or evidence.source != "ocr"
            or not isinstance(evidence.value, str)
        ):
            return None

        script_analysis = analyze_text_script(evidence.value)

        if script_analysis.letter_count == 0:
            return None

        confidence, confidence_status = self._confidence(
            evidence.confidence,
            evidence.source,
            evidence.metadata,
        )

        return GeographicObservation(
            observation_id=f"script:{evidence_index}",
            family="linguistic",
            feature_type="writing_script",
            value={
                "text": evidence.value,
                "letter_count": script_analysis.letter_count,
                "dominant_script": script_analysis.dominant_script,
                "is_mixed": script_analysis.is_mixed,
                "distributions": [
                    {
                        "script": distribution.script,
                        "character_count": (distribution.character_count),
                        "fraction": distribution.fraction,
                    }
                    for distribution in script_analysis.distributions
                ],
            },
            provenance=ObservationProvenance(
                source="ocr",
                extractor_result_index=extractor_result_index,
                evidence_indices=(evidence_index,),
                correlation_id=(
                    f"extractor:{extractor_result_index}:ocr:{evidence_index}"
                ),
            ),
            detection_confidence=confidence,
            confidence_status=confidence_status,
            geographic_reliability=None,
            status="unassessed",
            reason=(
                "Writing script is identified from OCR output; "
                "geographic reliability is not assessed."
            ),
            limitations=(
                "OCR confidence is not script-classification confidence.",
                "Writing script does not uniquely identify a language.",
                "Visible script does not uniquely identify a country.",
                "Text may originate from an interface or camera overlay.",
            ),
            spatial=deepcopy(evidence.location),
        )

    def build(
        self,
        evidence: Sequence[Evidence],
        metas: Sequence[GeographicMeta],
        extractor_result_index: int,
        evidence_offset: int = 0,
        meta_offset: int = 0,
    ) -> GeographicObservationSet:
        if extractor_result_index < 0 or evidence_offset < 0 or meta_offset < 0:
            raise ValueError("Observation indices and offsets must be nonnegative")

        observations = []

        represented_evidence: set[int] = set()

        for index, meta in enumerate(metas):
            related = self._related_evidence(
                meta,
                evidence,
                evidence_offset,
            )

            represented_evidence.update(related)

            observations.append(
                self._build_meta_observation(
                    meta=meta,
                    meta_index=meta_offset + index,
                    evidence_indices=related,
                    extractor_result_index=extractor_result_index,
                )
            )

        for index, item in enumerate(evidence):
            evidence_index = evidence_offset + index

            if evidence_index not in represented_evidence:
                observations.append(
                    self._build_evidence_observation(
                        evidence=item,
                        evidence_index=evidence_index,
                        extractor_result_index=extractor_result_index,
                    )
                )

            script = self._build_script_observation(
                evidence=item,
                evidence_index=evidence_index,
                extractor_result_index=extractor_result_index,
            )

            if script is not None:
                observations.append(script)

        return GeographicObservationSet(
            observations=tuple(observations),
        )
