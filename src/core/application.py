from pathlib import Path
from time import perf_counter

from src.analysis.text_analyzer import TextAnalyzer
from src.core.application_result import ApplicationResult
from src.core.evidence_builder import EvidenceBuilder
from src.core.evidence_store import EvidenceStore
from src.core.geographic_meta_builder import GeographicMetaBuilder
from src.core.image import ImageData
from src.core.meta_store import GeographicMetaStore
from src.core.pipeline import Pipeline
from src.core.services import ServiceContainer
from src.extractors.image_info import ImageInfoExtractor
from src.extractors.ocr import OCRExtractor
from src.extractors.road import RoadExtractor
from src.extractors.scene import SceneExtractor
from src.extractors.semantic_scene import SemanticSceneExtractor
from src.extractors.wiring import WiringExtractor
from src.reasoning.configuration import ReasoningConfiguration
from src.reasoning.observation import (
    GeographicObservation,
    GeographicObservationSet,
)
from src.reasoning.observation_builder import (
    GeographicObservationBuilder,
)
from src.reasoning.reranker import CandidateReranker


class Application:
    def __init__(
        self,
        enable_knowledge: bool = True,
        enable_reasoning: bool | None = None,
        reasoning_configuration: ReasoningConfiguration | None = None,
        fusion_strength: float = 1.0,
    ) -> None:
        self.enable_knowledge = enable_knowledge

        self.enable_reasoning = (
            enable_knowledge if enable_reasoning is None else enable_reasoning
        )

        if self.enable_reasoning and not self.enable_knowledge:
            raise ValueError("Reasoning requires geographic knowledge")

        self.reasoning_configuration = (
            reasoning_configuration or ReasoningConfiguration()
        )

        self.fusion_strength = fusion_strength

        self.reranker = CandidateReranker(
            configuration=self.reasoning_configuration,
            fusion_strength=self.fusion_strength,
        )

        self.services = ServiceContainer()
        self.pipeline = Pipeline()

        self.evidence_store = EvidenceStore()
        self.evidence_builder = EvidenceBuilder()

        self.geographic_meta_store = GeographicMetaStore()
        self.geographic_meta_builder = GeographicMetaBuilder()

        self.observation_builder = GeographicObservationBuilder()

        self.text_analyzer = TextAnalyzer()

        self._register_extractors()

    def _register_extractors(self) -> None:
        self.pipeline.register(ImageInfoExtractor())

        self.pipeline.register(SceneExtractor())

        self.pipeline.register(SemanticSceneExtractor())

        self.pipeline.register(RoadExtractor())

        self.pipeline.register(OCRExtractor(self.services.ocr))

        self.pipeline.register(WiringExtractor())

    def run(
        self,
        image: ImageData,
        top_k: int = 5,
    ) -> ApplicationResult:
        if image.path is None:
            raise ValueError("Image path is required for geographic prediction")

        image_path = Path(image.path)

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        if not 1 <= top_k <= 100:
            raise ValueError("top_k must be between 1 and 100")

        start = perf_counter()

        self.evidence_store.clear()
        self.geographic_meta_store.clear()

        results = self.pipeline.run(image)

        observations: list[GeographicObservation] = []

        evidence_offset = 0
        meta_offset = 0

        observation_time_ms = 0.0

        for result_index, result in enumerate(results):
            evidence_items = self.evidence_builder.build(
                result,
            )

            analyzed_items = []

            for evidence in evidence_items:
                analyzed_evidence = self.text_analyzer.analyze(
                    evidence,
                )

                self.evidence_store.add(analyzed_evidence)

                analyzed_items.append(analyzed_evidence)

            geographic_metas = self.geographic_meta_builder.build(result)

            self.geographic_meta_store.add_many(
                geographic_metas,
            )

            observation_start = perf_counter()

            observation_set = self.observation_builder.build(
                evidence=analyzed_items,
                metas=geographic_metas,
                extractor_result_index=result_index,
                evidence_offset=evidence_offset,
                meta_offset=meta_offset,
            )

            observations.extend(
                observation_set.observations,
            )

            observation_time_ms += (perf_counter() - observation_start) * 1000

            evidence_offset += len(analyzed_items)
            meta_offset += len(geographic_metas)

        evidence = tuple(
            self.evidence_store.get_all(),
        )

        geographic_metas = tuple(
            self.geographic_meta_store.get_all(),
        )

        geographic_observations = GeographicObservationSet(
            observations=tuple(observations),
        )

        print("Running geographic prediction")

        geographic_prediction = self.services.geoclip.predict(
            image_path,
            top_k=top_k,
        )

        candidate_enrichment = None
        geographic_text_analysis = None
        reasoning_result = None
        knowledge_loading_time = 0.0

        if self.enable_knowledge:
            print("Running geographic knowledge analysis")

            knowledge = self.services.knowledge

            if not knowledge.is_loaded:
                knowledge.load()

                knowledge_loading_time = knowledge.loading_time_ms

            candidate_enrichment = knowledge.enrich(
                geographic_prediction,
            )

            geographic_text_analysis = knowledge.analyze_text(
                evidence,
            )

        if self.enable_reasoning:
            if candidate_enrichment is None or geographic_text_analysis is None:
                raise RuntimeError(
                    "Required geographic knowledge results are unavailable"
                )

            print("Running geographic evidence fusion")

            reasoning_result = self.reranker.rerank(
                candidate_enrichment,
                geographic_text_analysis,
                observations=geographic_observations,
            )

        execution_time = (perf_counter() - start) * 1000

        return ApplicationResult(
            extractor_results=tuple(results),
            evidence=evidence,
            geographic_metas=geographic_metas,
            geographic_prediction=geographic_prediction,
            execution_time_ms=execution_time,
            candidate_enrichment=candidate_enrichment,
            geographic_text_analysis=geographic_text_analysis,
            knowledge_loading_time_ms=knowledge_loading_time,
            reasoning_result=reasoning_result,
            geographic_observations=geographic_observations,
            observation_building_time_ms=observation_time_ms,
        )

    def close(self) -> None:
        self.services.close()
