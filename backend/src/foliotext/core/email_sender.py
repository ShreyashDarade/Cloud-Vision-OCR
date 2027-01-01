"""Sending email. Without a mail server, a private instance writes messages to a folder."""

import smtplib
import ssl
from email.message import EmailMessage

from foliotext.core.config import get_settings
from foliotext.core.database import new_id
from foliotext.core.logging import get_logger

log = get_logger("mail")


def mail_is_configured() -> bool:
    return get_settings().smtp_host is not None


def send_mail(to: str, subject: str, body: str) -> None:
    settings = get_settings()
    message = EmailMessage()
    message["To"] = to
    message["From"] = settings.mail_from or "foliotext@localhost"
    message["Subject"] = subject
    message.set_content(body)

    if settings.smtp_host is None:
        folder = settings.mailbox_folder
        folder.mkdir(parents=True, exist_ok=True)
        (folder / f"{new_id()}.eml").write_bytes(bytes(message))
        log.info("mail_saved_to_folder", reason="no mail server is configured")
        return

    context = ssl.create_default_context()
    connect = smtplib.SMTP_SSL if settings.smtp_security == "tls" else smtplib.SMTP
    options = {"context": context} if settings.smtp_security == "tls" else {}
    with connect(settings.smtp_host, settings.smtp_port, timeout=20, **options) as server:  # type: ignore[arg-type]
        if settings.smtp_security == "starttls":
            server.starttls(context=context)
        if settings.smtp_username and settings.smtp_password:
            server.login(settings.smtp_username, settings.smtp_password.get_secret_value())
        server.send_message(message)
    log.info("mail_sent")
