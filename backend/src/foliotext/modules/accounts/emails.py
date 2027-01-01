"""The emails Foliotext sends about accounts."""

import uuid

from foliotext.core.config import get_settings
from foliotext.core.database import transaction
from foliotext.core.email_sender import send_mail
from foliotext.modules.accounts.models import User
from foliotext.modules.accounts.service import issue_link_token


def send_account_mail(payload: dict[str, str]) -> None:
    base = get_settings().public_url.rstrip("/")
    purpose = payload["purpose"]
    with transaction() as session:
        user = session.get(User, uuid.UUID(payload["user_id"]))
        if user is None:
            return
        to = user.email
        # Tokens go after "#", so they never reach a server log or a Referer header.
        if purpose in ("confirm", "email"):
            to = payload.get("new_email", user.email)
            token = issue_link_token(session, user.id, purpose, payload.get("new_email"))
            subject = "Confirm your email address"
            body = (
                f"Open this link and press the button to confirm this address:\n\n"
                f"{base}/confirm-email#{token}\n\n"
                "The link works once, for 24 hours. If you did not ask for it, ignore this email."
            )
        elif purpose == "reset":
            token = issue_link_token(session, user.id, "reset")
            subject = "Reset your Foliotext password"
            body = (
                f"Open this link to choose a new password:\n\n{base}/reset-password#{token}\n\n"
                "The link works once, for 30 minutes. If you did not ask for it, ignore this email."
            )
        elif purpose == "already_registered":
            subject = "You already have a Foliotext account"
            body = (
                "Someone tried to sign up with this address, which already has an account.\n\n"
                f"Sign in: {base}/sign-in\nForgot your password? {base}/forgot-password\n\n"
                "If this was not you, there is nothing you need to do."
            )
        else:
            to = payload.get("old_email", user.email)
            subject, event = {
                "password_changed": ("Your password was changed", "password was changed"),
                "email_changed": ("Your email address was changed", "email address was changed"),
                "api_key_created": ("An API key was created", "account has a new API key"),
                "connection_created": ("An account was connected", "account has a new connection"),
                "connector_paired": ("A computer was connected", "account has a new connector"),
            }[purpose]
            body = (
                f"Your Foliotext {event}.\n\nIf this was not you, reset your password now: "
                f"{base}/forgot-password"
            )
    send_mail(to, subject, body)
