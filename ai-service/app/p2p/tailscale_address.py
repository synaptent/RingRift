"""Finds this machine's own Tailscale addresses.

Services use these to decide where to listen, so a wrong answer either exposes a
service or makes it unreachable. Only addresses in Tailscale's ranges are returned.
"""

from __future__ import annotations

import ipaddress
import socket
import subprocess

from app.p2p.constants import TAILSCALE_CGNAT_NETWORK, TAILSCALE_IPV6_NETWORK

_Network = ipaddress.IPv4Network | ipaddress.IPv6Network


def _in_network(address: str, network: _Network) -> str:
    """Return the address without its zone if it is in the network, else ""."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return ""
    return str(ip) if ip.version == network.version and ip in network else ""


def _from_interfaces(network: _Network) -> str:
    """Look on the network interfaces.

    The macOS app does not put a ``tailscale`` command on PATH, and the hostname
    usually resolves to the LAN address, so the other lookups find nothing there.
    Only tunnel interfaces count: some providers use the same IPv4 range for
    ordinary networks.
    """
    try:
        import psutil

        interfaces = psutil.net_if_addrs()
    except (ImportError, OSError):
        return ""
    for name, addresses in interfaces.items():
        if name.startswith(("tailscale", "utun")):
            for entry in addresses:
                if found := _in_network(entry.address, network):
                    return found
    return ""


def _from_hostname(network: _Network) -> str:
    family = socket.AF_INET if network.version == 4 else socket.AF_INET6
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, family):
            if found := _in_network(info[4][0], network):
                return found
    except OSError:
        pass
    return ""


def _from_command(network: _Network) -> str:
    try:
        result = subprocess.run(
            ["tailscale", "ip", f"-{network.version}"],
            capture_output=True,
            text=True,
            timeout=5,
        )
    except (subprocess.TimeoutExpired, OSError):
        return ""
    if result.returncode != 0 or not result.stdout.strip():
        return ""
    return _in_network(result.stdout.split()[0], network)


def _find(network: _Network) -> str:
    return _from_interfaces(network) or _from_hostname(network) or _from_command(network)


def get_local_tailscale_ipv4() -> str:
    """Return this machine's Tailscale IPv4 address, or an empty string."""
    return _find(TAILSCALE_CGNAT_NETWORK)


def get_local_tailscale_ipv6() -> str:
    """Return this machine's Tailscale IPv6 address, or an empty string."""
    return _find(TAILSCALE_IPV6_NETWORK)


def get_local_tailscale_ips() -> tuple[str, str]:
    """Return this machine's Tailscale (IPv4, IPv6) addresses, empty where missing."""
    return get_local_tailscale_ipv4(), get_local_tailscale_ipv6()


def _source_for(address: str) -> str:
    """Return the local address this machine would use to reach the given one, or "".

    Connecting a UDP socket only looks up the route. It sends nothing.
    """
    family = socket.AF_INET6 if ":" in address else socket.AF_INET
    try:
        with socket.socket(family, socket.SOCK_DGRAM) as sock:
            sock.connect((address, 9))
            return sock.getsockname()[0].split("%")[0]
    except OSError:
        return ""


def is_reached_over_tailscale(address: str) -> bool:
    """True if it is a Tailscale address and this machine reaches it through Tailscale.

    The range alone proves little: without Tailscale here, or for an address that is
    no peer, the traffic can go out on an ordinary network.
    """
    for network in (TAILSCALE_CGNAT_NETWORK, TAILSCALE_IPV6_NETWORK):
        if _in_network(address, network):
            # Not from the hostname: some providers use the IPv4 range for ordinary networks
            own = _from_interfaces(network) or _from_command(network)
            return bool(own) and _source_for(address) == own
    return False
