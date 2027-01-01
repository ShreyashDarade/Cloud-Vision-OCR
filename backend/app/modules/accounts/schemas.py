import re
import uuid
from datetime import datetime
from typing import Annotated, Literal

from pydantic import AfterValidator, BaseModel, Field, StringConstraints


def _valid_email(value: str) -> str:
    value = value.strip()
    if len(value) > 254 or not re.fullmatch(
        r"[^\s@<>\",;:\\]+@[^\s@<>\",;:\\]+\.[^\s@.<>\",;:\\]+", value
    ):
        raise ValueError("Enter an email address such as name@example.com.")
    return value


def _one_line(value: str) -> str:
    if any(ord(character) < 32 for character in value):
        raise ValueError("Use a single line of text.")
    return value


Email = Annotated[str, AfterValidator(_valid_email)]
Name = Annotated[
    str,
    StringConstraints(strip_whitespace=True, min_length=1, max_length=100),
    AfterValidator(_one_line),
]
Secret = Annotated[str, Field(min_length=1, max_length=1000)]


class SignUp(BaseModel):
    name: Name
    email: Email
    password: Secret
    password_again: Secret
    setup_code: str | None = Field(default=None, max_length=100)
    invitation: str | None = Field(default=None, max_length=200)


class SignIn(BaseModel):
    email: Email
    password: Secret


class TokenOnly(BaseModel):
    token: Secret


class EmailOnly(BaseModel):
    email: Email


class ResetPassword(BaseModel):
    token: Secret
    password: Secret
    password_again: Secret


class ChangePassword(BaseModel):
    current_password: Secret
    password: Secret
    password_again: Secret


class ChangeEmail(BaseModel):
    current_password: Secret
    email: Email


class ConfirmWithPassword(BaseModel):
    current_password: Secret


class UpdateAccount(BaseModel):
    name: Name | None = None
    auto_delete_days: int | None = Field(default=None, ge=1, le=3650)
    default_engine: str | None = Field(default=None, max_length=60)


class AccountView(BaseModel):
    id: uuid.UUID
    name: str
    email: str
    role: str
    email_confirmed: bool
    auto_delete_days: int | None
    default_engine: str | None
    payments: bool
    created_at: datetime


class SignUpResult(BaseModel):
    next: Literal["signed_in", "check_inbox"]


class SessionView(BaseModel):
    id: uuid.UUID
    device: str
    ip: str
    created_at: datetime
    last_seen_at: datetime
    current: bool


class MemberView(BaseModel):
    id: uuid.UUID
    name: str
    email: str
    role: str


class NewInvitation(BaseModel):
    email: Email | None = None


class InvitationView(BaseModel):
    id: uuid.UUID
    email: str | None
    created_at: datetime
    expires_at: datetime
    used: bool


class CreatedInvitation(InvitationView):
    link: str


class InstanceView(BaseModel):
    mode: Literal["private", "public"]
    sign_up: Literal["setup", "invitation", "open"]
    sends_mail: bool
    operator_name: str | None
    operator_contact: str | None
    operator_country: str | None
    max_file_mb: int
    max_files_per_upload: int
    max_pages_per_file: int
