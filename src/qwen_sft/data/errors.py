"""Published data cannot be interpreted under the 58-source contract."""


class CatalogSchemaError(ValueError):
    """The data or source metadata violates its publication contract."""
