from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from src.core.application import Application
from src.core.geographic_candidate import GeographicCandidate
from src.core.image import ImageData
from src.core.prediction import GeographicPrediction
from src.knowledge.candidate_enricher import (
    CandidateEnrichmentResult,
    EnrichedCandidate,
)
from src.knowledge.geographic_profile import (
    GeographicLocation,
    GeographicProfile,
)
from src.knowledge.geographic_text_evidence import (
    GeographicTextAnalysis,
    GeographicTextEvidence,
    GeographicTextMatch,
)
from src.knowledge.place import GeographicPlace
from src.reasoning.configuration import ReasoningConfiguration


@pytest.fixture
def mock_environment(monkeypatch, tmp_path):
    candidates = (
        GeographicCandidate(
            latitude=30.0,
            longitude=20.0,
            score=0.8,
            rank=1,
            source="geoclip",
        ),
        GeographicCandidate(
            latitude=10.0,
            longitude=20.0,
            score=0.2,
            rank=2,
            source="geoclip",
        ),
    )

    prediction = GeographicPrediction(
        source="geoclip",
        candidates=candidates,
        execution_time_ms=10.0,
        model_loading_time_ms=0.0,
        device="cpu",
        model_version="test",
        score_type="gallery_softmax_uncalibrated",
    )

    enrichment = CandidateEnrichmentResult(
        candidates=tuple(
            EnrichedCandidate(
                candidate=candidate,
                profile=GeographicProfile(
                    location=GeographicLocation(
                        latitude=candidate.latitude,
                        longitude=candidate.longitude,
                        country_code="AA",
                        country_name="Example Country",
                    )
                ),
            )
            for candidate in candidates
        ),
        execution_time_ms=1.0,
    )

    place = GeographicPlace(
        geonames_id=1,
        name="Example City",
        ascii_name="Example City",
        latitude=10.0,
        longitude=20.0,
        country_code="AA",
        feature_class="P",
        feature_code="PPL",
    )

    analysis = GeographicTextAnalysis(
        observations=(
            GeographicTextEvidence(
                evidence_index=0,
                original_text="Example City",
                ocr_confidence=0.9,
                matches=(
                    GeographicTextMatch(
                        matched_text="example city",
                        entity_type="populated_place",
                        places=(place,),
                    ),
                ),
                classification="possible_location_text",
            ),
        ),
        execution_time_ms=1.0,
    )

    services = Mock()

    services.geoclip.predict.return_value = prediction

    services.knowledge.is_loaded = False
    services.knowledge.loading_time_ms = 5.0
    services.knowledge.enrich.return_value = enrichment
    services.knowledge.analyze_text.return_value = analysis

    def load_knowledge():
        services.knowledge.is_loaded = True

    services.knowledge.load.side_effect = load_knowledge

    pipeline = Mock()
    pipeline.run.return_value = []

    monkeypatch.setattr(
        "src.core.application.ServiceContainer",
        lambda: services,
    )

    monkeypatch.setattr(
        "src.core.application.Pipeline",
        lambda: pipeline,
    )

    monkeypatch.setattr(
        Application,
        "_register_extractors",
        lambda self: None,
    )

    image_path = tmp_path / "test.jpg"
    image_path.touch()

    image = ImageData(
        image=np.zeros(
            (32, 32, 3),
            dtype=np.uint8,
        ),
        width=32,
        height=32,
        channels=3,
        path=str(image_path),
    )

    return SimpleNamespace(
        services=services,
        pipeline=pipeline,
        image=image,
        prediction=prediction,
        enrichment=enrichment,
        analysis=analysis,
    )


def test_reasoning_enabled_by_default(mock_environment):
    app = Application()

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert result.reasoning_available
        assert result.reranked_candidate_count == 2
        assert result.top_candidate_changed
        assert result.best_candidate.rank == 2

    finally:
        app.close()


def test_original_prediction_preserved(mock_environment):
    app = Application()

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert result.geographic_prediction is mock_environment.prediction

        assert result.baseline_candidate.rank == 1

        assert result.best_candidate.rank == 2

    finally:
        app.close()


def test_knowledge_disabled(mock_environment):
    app = Application(enable_knowledge=False)

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert not app.enable_reasoning
        assert result.candidate_enrichment is None
        assert result.geographic_text_analysis is None
        assert result.reasoning_result is None

        mock_environment.services.knowledge.load.assert_not_called()

        mock_environment.services.knowledge.enrich.assert_not_called()

        mock_environment.services.knowledge.analyze_text.assert_not_called()

    finally:
        app.close()


def test_reasoning_disabled(mock_environment):
    app = Application(enable_reasoning=False)

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert result.candidate_enrichment is not None
        assert result.geographic_text_analysis is not None
        assert result.reasoning_result is None
        assert result.best_candidate.rank == 1

    finally:
        app.close()


def test_reasoning_requires_knowledge(mock_environment):
    with pytest.raises(
        ValueError,
        match="Reasoning requires geographic knowledge",
    ):
        Application(
            enable_knowledge=False,
            enable_reasoning=True,
        )


def test_zero_fusion_strength(mock_environment):
    app = Application(fusion_strength=0.0)

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert result.reasoning_available
        assert result.best_candidate.rank == 1
        assert not result.top_candidate_changed

        assert all(
            hypothesis.evidence_support == 0.0
            for hypothesis in result.reasoning_result.hypotheses
        )

    finally:
        app.close()


def test_custom_reasoning_configuration(mock_environment):
    configuration = ReasoningConfiguration(
        locality_weight=0.0,
    )

    app = Application(
        reasoning_configuration=configuration,
    )

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert result.reasoning_result.configuration is configuration

        assert result.best_candidate.rank == 1

    finally:
        app.close()


def test_knowledge_loaded_only_once(mock_environment):
    app = Application()

    try:
        first = app.run(
            mock_environment.image,
            top_k=2,
        )

        second = app.run(
            mock_environment.image,
            top_k=2,
        )

        mock_environment.services.knowledge.load.assert_called_once()

        assert first.knowledge_loading_time_ms == 5.0
        assert second.knowledge_loading_time_ms == 0.0

        assert first.reasoning_available
        assert second.reasoning_available

    finally:
        app.close()


def test_reasoning_time_included_in_application_time(
    mock_environment,
):
    app = Application()

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert result.reasoning_execution_time_ms >= 0

        assert result.execution_time_ms >= result.reasoning_execution_time_ms

    finally:
        app.close()


@pytest.mark.parametrize(
    "top_k",
    [0, -1, 101],
)
def test_invalid_candidate_count(
    mock_environment,
    top_k,
):
    app = Application()

    try:
        with pytest.raises(ValueError):
            app.run(
                mock_environment.image,
                top_k=top_k,
            )

        mock_environment.pipeline.run.assert_not_called()

    finally:
        app.close()


def test_services_closed(mock_environment):
    app = Application()

    app.close()

    mock_environment.services.close.assert_called_once()


def test_knowledge_results_preserved(mock_environment):
    app = Application()

    try:
        result = app.run(
            mock_environment.image,
            top_k=2,
        )

        assert result.candidate_enrichment is mock_environment.enrichment

        assert result.geographic_text_analysis is mock_environment.analysis

    finally:
        app.close()


def test_geoclip_called_once(mock_environment):
    app = Application()

    try:
        app.run(
            mock_environment.image,
            top_k=2,
        )

        mock_environment.services.geoclip.predict.assert_called_once()

    finally:
        app.close()
