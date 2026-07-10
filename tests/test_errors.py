from common.errors import BackendUnavailable, RecoverableModelError


def test_backend_unavailable_is_recoverable():
    assert issubclass(BackendUnavailable, RecoverableModelError)
