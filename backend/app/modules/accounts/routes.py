import uuid

from fastapi import APIRouter, Depends, Response

from app.api.dependencies import (
    From,
    SignedIn,
    check_origin,
    clear_session_cookie,
    set_session_cookie,
)
from app.core.config import get_settings
from app.core.database import now, transaction
from app.core.email_sender import mail_is_configured
from app.modules.accounts import schemas, service
from app.modules.accounts.models import Invitation, User
from app.modules.billing.plans import is_on as payments_are_on

public = APIRouter(tags=["Instance"])
auth = APIRouter(prefix="/auth", tags=["Sign in"], dependencies=[Depends(check_origin)])
account = APIRouter(tags=["Account"])


@public.get("/instance")
def about_this_instance() -> schemas.InstanceView:
    settings = get_settings()
    return schemas.InstanceView(
        mode=settings.mode,
        sign_up=service.sign_up_kind(),
        sends_mail=mail_is_configured(),  # type: ignore[arg-type]
        operator_name=settings.operator_name,
        operator_contact=settings.operator_contact,
        operator_country=settings.operator_country,
        max_file_mb=settings.max_file_mb,
        max_files_per_upload=settings.max_files_per_upload,
        max_pages_per_file=settings.max_pages_per_file,
    )


@auth.post("/sign-up")
def sign_up(form: schemas.SignUp, response: Response, visitor: From) -> schemas.SignUpResult:
    token = service.sign_up(
        name=form.name,
        email=form.email,
        password=form.password,
        password_again=form.password_again,
        setup_code=form.setup_code,
        invitation=form.invitation,
        visitor=visitor,
    )
    if token is None:
        return schemas.SignUpResult(next="check_inbox")
    set_session_cookie(response, token)
    return schemas.SignUpResult(next="signed_in")


@auth.post("/confirm-email", status_code=204)
def confirm_email(form: schemas.TokenOnly, visitor: From) -> None:
    service.confirm_email(form.token, visitor)


@auth.post("/resend-confirmation", status_code=204)
def resend_confirmation(who: SignedIn) -> None:
    service.resend_confirmation(who.user)


@auth.post("/sign-in", status_code=204)
def sign_in(form: schemas.SignIn, response: Response, visitor: From) -> None:
    set_session_cookie(response, service.sign_in(form.email, form.password, visitor))


@auth.post("/sign-out", status_code=204)
def sign_out(who: SignedIn, response: Response) -> None:
    if who.session_id:
        service.end_session(who.user.id, who.session_id)
    clear_session_cookie(response)


@auth.post("/forgot-password", status_code=204)
def forgot_password(form: schemas.EmailOnly, visitor: From) -> None:
    service.forgot_password(form.email, visitor)


@auth.post("/reset-password", status_code=204)
def reset_password(form: schemas.ResetPassword, visitor: From) -> None:
    service.reset_password(form.token, form.password, form.password_again, visitor)


def _view(user: User) -> schemas.AccountView:
    return schemas.AccountView(
        id=user.id,
        name=user.name,
        email=user.email,
        role=user.role,
        email_confirmed=user.email_confirmed_at is not None,
        auto_delete_days=user.auto_delete_days,
        default_engine=user.default_engine,
        payments=payments_are_on(),
        created_at=user.created_at,
    )


@account.get("/account")
def get_account(who: SignedIn) -> schemas.AccountView:
    return _view(who.user)


@account.patch("/account")
def update_account(changes: schemas.UpdateAccount, who: SignedIn) -> schemas.AccountView:
    with transaction() as session:
        user = session.get_one(User, who.user.id)
        for field in changes.model_fields_set:
            value = getattr(changes, field)
            if field != "name" or value:
                setattr(user, field, value)
    return _view(user)


@account.delete("/account", status_code=204)
def delete_account(form: schemas.ConfirmWithPassword, who: SignedIn, response: Response) -> None:
    service.delete_account(who.user, form.current_password)
    clear_session_cookie(response)


@account.post("/account/password", status_code=204)
def change_password(form: schemas.ChangePassword, who: SignedIn, visitor: From) -> None:
    assert who.session_id  # noqa: S101
    service.change_password(
        who.user,
        form.current_password,
        form.password,
        form.password_again,
        who.session_id,
        visitor,
    )


@account.post("/account/email", status_code=204)
def change_email(form: schemas.ChangeEmail, who: SignedIn) -> None:
    service.change_email(who.user, form.current_password, form.email)


@account.get("/account/sessions")
def list_sessions(who: SignedIn) -> list[schemas.SessionView]:
    return [
        schemas.SessionView(
            id=row.id,
            device=row.device,
            ip=row.ip,
            created_at=row.created_at,
            last_seen_at=row.last_seen_at,
            current=row.id == who.session_id,
        )
        for row in service.list_sessions(who.user.id)
    ]


@account.delete("/account/sessions", status_code=204)
def sign_out_everywhere(who: SignedIn, response: Response) -> None:
    service.end_all_sessions(who.user.id)
    clear_session_cookie(response)


@account.delete("/account/sessions/{session_id}", status_code=204)
def end_session(session_id: uuid.UUID, who: SignedIn) -> None:
    service.end_session(who.user.id, session_id)


def _invitation(row: Invitation) -> dict[str, object]:
    return {
        "id": row.id,
        "email": row.email,
        "created_at": row.created_at,
        "expires_at": row.expires_at,
        "used": row.used_at is not None or row.expires_at < now(),
    }


@account.get("/members")
def list_members(who: SignedIn) -> list[schemas.MemberView]:
    return [
        schemas.MemberView(id=row.id, name=row.name, email=row.email, role=row.role)
        for row in service.list_members(who.user)
    ]


@account.delete("/members/{member_id}", status_code=204)
def remove_member(member_id: uuid.UUID, form: schemas.ConfirmWithPassword, who: SignedIn) -> None:
    """Deletes the person's account with everything in it."""
    service.remove_member(who.user, member_id, form.current_password)


@account.get("/invitations")
def list_invitations(who: SignedIn) -> list[schemas.InvitationView]:
    return [
        schemas.InvitationView.model_validate(_invitation(row))
        for row in service.list_invitations(who.user)
    ]


@account.post("/invitations", status_code=201)
def invite(new: schemas.NewInvitation, who: SignedIn) -> schemas.CreatedInvitation:
    row, link = service.invite(who.user, new.email)
    return schemas.CreatedInvitation.model_validate({**_invitation(row), "link": link})


@account.delete("/invitations/{invitation_id}", status_code=204)
def withdraw_invitation(invitation_id: uuid.UUID, who: SignedIn) -> None:
    service.withdraw_invitation(who.user, invitation_id)
