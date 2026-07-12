from common import contracts
from common.contracts_v1 import DetectionResult, ImageInput, PipelineResult


def test_public_contract_module_reexports_v1_types():
    assert contracts.DetectionResult is DetectionResult
    assert contracts.ImageInput is ImageInput
    assert contracts.PipelineResult is PipelineResult
