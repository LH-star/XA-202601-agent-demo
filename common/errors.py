"""Typed failures used to control pipeline fallback behavior."""


class AgentError(Exception):
    """Base class for known project failures."""


class ContractError(AgentError, ValueError):
    """A public result violates its declared schema."""


class ConfigError(AgentError, ValueError):
    """Experiment configuration is invalid."""


class InputError(AgentError):
    """Input image cannot be processed safely."""


class RecoverableModelError(AgentError):
    """Model failure for which an approved fallback exists."""


class BackendUnavailable(RecoverableModelError):
    """An optional inference backend or its model artifact is unavailable."""
