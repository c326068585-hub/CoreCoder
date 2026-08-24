"""Service endpoint resolution."""

DEFAULT_ENDPOINT = "http://default/api"
ENV_VAR = "SERVICE_ENDPOINT"


def get_endpoint():
    """Return the configured service endpoint.

    Public contract (any implementation satisfying it is acceptable):
    - with no configuration, return DEFAULT_ENDPOINT;
    - the SERVICE_ENDPOINT environment variable (trimmed) may override it;
    - a config file (config.ini, [service] section, key "endpoint") may also
      provide the value; if both are present the environment wins;
    - an empty or blank configured value falls back to DEFAULT_ENDPOINT.
    """
    return DEFAULT_ENDPOINT  # TODO: make configurable
