"""Errors that are safe to show to the person who caused them."""


class AppError(Exception):
    status = 400

    def __init__(self, code: str, message: str, *, retry_after: int | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.message = message
        self.retry_after = retry_after


class Invalid(AppError):
    status = 422


class NotSignedIn(AppError):
    status = 401

    def __init__(self, message: str = "Sign in to continue.") -> None:
        super().__init__("not_signed_in", message)


class NotAllowed(AppError):
    status = 403


class NotFound(AppError):
    status = 404

    def __init__(self, what: str = "page") -> None:
        super().__init__("not_found", f"This {what} does not exist, or it is not yours.")


class Conflict(AppError):
    status = 409


class TooLarge(AppError):
    status = 413


class TooMany(AppError):
    status = 429
