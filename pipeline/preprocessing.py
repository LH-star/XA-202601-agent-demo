"""Reference online preprocessing for the Contracts v1 pipeline."""

from __future__ import annotations

from common.contracts import ImageInput
from common.errors import ContractError


class IdentityPreprocessor:
    """Accept the raw reference path without mutating FrameMeta."""

    supported_ops = {"raw"}

    def process(self, item: ImageInput, ops: tuple[str, ...]) -> ImageInput:
        if not all(operation in self.supported_ops for operation in ops):
            raise ContractError("reference preprocessor only supports raw")
        return item
