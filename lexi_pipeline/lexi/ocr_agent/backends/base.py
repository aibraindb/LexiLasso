from abc import ABC, abstractmethod
from typing import List
from .. import types as T

class OCRBackend(ABC):
    name: str = "base"
    @abstractmethod
    def run(self, pdf_path: str) -> List[T.OCRToken]: ...
