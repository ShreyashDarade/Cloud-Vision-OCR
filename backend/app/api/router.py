"""Every address under /api/v1."""

from fastapi import APIRouter

from app.modules.accounts import routes as accounts
from app.modules.api_keys import routes as api_keys
from app.modules.billing import routes as billing
from app.modules.billing.plans import is_on as payments_are_on
from app.modules.connections import routes as connections
from app.modules.connectors import routes as connectors
from app.modules.documents import routes as documents
from app.modules.engines import routes as engines
from app.modules.exports import routes as exports
from app.modules.recognition import routes as recognition

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(accounts.public)
api_router.include_router(accounts.auth)
api_router.include_router(accounts.account)
api_router.include_router(api_keys.router)
api_router.include_router(engines.router)
api_router.include_router(connections.router)
api_router.include_router(connectors.website)
api_router.include_router(connectors.computer)
api_router.include_router(documents.router)
api_router.include_router(recognition.router)
api_router.include_router(exports.router)
if payments_are_on():
    api_router.include_router(billing.router)
