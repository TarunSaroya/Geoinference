from src.services.geoclip_service import GeoCLIPService
from src.services.geographic_knowledge_service import (
    GeographicKnowledgeService,
)
from src.services.ocr_service import OCRService


class ServiceContainer:
    """
    Holds long-lived services used by the application.
    """

    def __init__(self) -> None:
        self.ocr = OCRService()
        self.geoclip = GeoCLIPService()
        self.knowledge = GeographicKnowledgeService()

    def close(self) -> None:
        self.knowledge.close()
