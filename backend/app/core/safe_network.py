"""Outgoing connections that cannot be pointed at our own network."""

import ipaddress
import socket

import httpcore

from app.core.exceptions import Invalid

# These hand out a cloud machine's own credentials. Never allowed, whatever the settings say.
ALWAYS_REFUSED = [
    ipaddress.ip_network(network)
    for network in ("169.254.0.0/16", "fe80::/10", "fd00:ec2::/32", "100.100.100.200/32")
]


def inner_address(address: str) -> ipaddress.IPv4Address | ipaddress.IPv6Address:
    """An IPv4 address can hide inside an IPv6 one."""
    found = ipaddress.ip_address(address)
    if isinstance(found, ipaddress.IPv6Address):
        inner = found.ipv4_mapped or found.sixtofour or (found.teredo or (None, None))[1]
        if inner is None and found in ipaddress.ip_network("64:ff9b::/96"):
            inner = ipaddress.IPv4Address(int(found) & 0xFFFFFFFF)
        return inner or found
    return found


def is_allowed(address: str, *, allow_private: bool) -> bool:
    found = inner_address(address)
    if any(found.version == network.version and found in network for network in ALWAYS_REFUSED):
        return False
    if allow_private and (found.is_private or found.is_loopback):
        return not found.is_unspecified
    return found.is_global and not found.is_multicast


class CheckedNetwork(httpcore.NetworkBackend):
    """Resolves a name once, checks every answer, and connects to the address it checked."""

    def __init__(self, *, allow_private: bool = False) -> None:
        self._inner = httpcore.SyncBackend()
        self._allow_private = allow_private

    def connect_tcp(self, host: str, port: int, **options: object) -> httpcore.NetworkStream:  # type: ignore[override]
        try:
            found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
        except OSError:
            raise httpcore.ConnectError("name not found") from None
        answers = sorted({str(info[4][0]) for info in found}, key=lambda a: ":" in a)
        if not answers or not all(
            is_allowed(a, allow_private=self._allow_private) for a in answers
        ):
            raise Invalid("link_not_public", "This address does not lead to a public website.")
        return self._inner.connect_tcp(answers[0], port, **options)  # type: ignore[arg-type]
