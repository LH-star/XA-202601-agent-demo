"""
四类模型最小 v1 spec

Scene
Decision
Detector
Incremental Candidate
"""


def _base_tensor(name):
    return {
        "name": name,
        "shape": [1, 3, 224, 224],
        "dtype": "float32"
    }


def scene_spec():
    return {
        "role": "scene",
        "inputs": [_base_tensor("input")],
        "outputs": [_base_tensor("output")],
        "opset_version": 17
    }


def decision_spec():
    return {
        "role": "decision",
        "inputs": [_base_tensor("input")],
        "outputs": [_base_tensor("output")],
        "opset_version": 17
    }


def detector_spec():
    return {
        "role": "detector",
        "inputs": [_base_tensor("input")],
        "outputs": [_base_tensor("output")],
        "opset_version": 17
    }


def incremental_candidate_spec():
    return {
        "role": "incremental_candidate",
        "inputs": [_base_tensor("input")],
        "outputs": [_base_tensor("output")],
        "opset_version": 17
    }