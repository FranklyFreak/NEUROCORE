"""Domain errors for typed memory associations."""


class AssociationDuplicateError(ValueError):
    def __init__(self, existing_link_id: str | None = None) -> None:
        self.existing_link_id = existing_link_id
        detail = f"Existing link: {existing_link_id}" if existing_link_id else "An equivalent link already exists"
        super().__init__(detail)


class IdempotencyConflictError(ValueError):
    """An operation ID was reused with a different payload."""


class StaleAssociationError(ValueError):
    """The association no longer has the expected classification."""


class AssociationUsageIdempotencyConflictError(ValueError):
    """An association-use operation ID was reused with a different payload."""
