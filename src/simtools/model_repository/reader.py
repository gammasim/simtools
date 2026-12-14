"""Select the simulation model repository for a model or application."""

from simtools.model_repository import source


def resolve_model_reader(model_reader=None, context=None):
    """Return the explicit, contextual, or environment-configured model repository.

    Parameters
    ----------
    model_reader : ModelRepository, optional
        Repository to use; takes precedence.
    context : RunContext, optional
        Run context whose ``model_reader`` is used when no repository is given.

    Returns
    -------
    ModelRepository or None
        None when no repository is given and none is configured in the environment.
    """
    if model_reader is not None:
        return model_reader
    if context is not None and getattr(context, "model_reader", None) is not None:
        return context.model_reader
    source_config = source.source_config_from_environment()
    if source_config is None:
        return None
    return source.repository_from_source_config(source_config)


def with_resolved_model_reader(context):
    """Return a context that carries the resolved model reader.

    An environment-configured source is attached to the context, so that serialized
    job specifications can rebuild the same reader in worker processes.
    """
    reader = resolve_model_reader(context=context)
    if reader is None or reader is context.model_reader:
        return context
    return context.replace(model_reader=reader)
