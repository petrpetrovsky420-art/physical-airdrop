#!/usr/bin/env python3
"""Generate a local CA + HTTPS server certificate in /certs (cross-platform, no openssl needed).

* certs/ca.crt / ca.key        - long-lived local CA (optionally install it on the phone to avoid
                                  the certificate warning when connecting over Wi-Fi)
* certs/server.crt / server.key - leaf cert for localhost, 127.0.0.1 and every current LAN IP.
                                  Re-issued automatically when IPs change.

Mobile browsers only expose the camera (getUserMedia) and WebXR on secure origins, hence HTTPS.
"""
from __future__ import annotations

import argparse
import datetime as dt
import ipaddress
import json
import socket
import sys
from pathlib import Path

from cryptography import x509
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import ec
from cryptography.x509.oid import ExtendedKeyUsageOID, NameOID

REPO = Path(__file__).resolve().parents[2]


def local_ips() -> list[str]:
    ips: set[str] = {"127.0.0.1"}
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except socket.gaierror:
        pass
    for probe in ("10.255.255.255", "192.168.255.255"):
        try:
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
                s.connect((probe, 1))
                ips.add(s.getsockname()[0])
        except OSError:
            pass
    try:  # psutil-free interface enumeration on Linux/macOS
        import fcntl  # noqa: F401
        import subprocess
        out = subprocess.run(["ifconfig"], capture_output=True, text=True, timeout=3).stdout or \
            subprocess.run(["ip", "-4", "addr"], capture_output=True, text=True, timeout=3).stdout
        for tok in out.replace("/", " ").split():
            try:
                if isinstance(ipaddress.ip_address(tok.removeprefix("addr:")), ipaddress.IPv4Address):
                    ips.add(tok.removeprefix("addr:"))
            except ValueError:
                pass
    except Exception:  # noqa: BLE001
        pass
    return sorted(ip for ip in ips if not ip.startswith(("0.", "255.")) and not ip.endswith(".255"))


def _write_key(path: Path, key: ec.EllipticCurvePrivateKey) -> None:
    path.write_bytes(key.private_bytes(serialization.Encoding.PEM, serialization.PrivateFormat.PKCS8,
                                       serialization.NoEncryption()))
    try:
        path.chmod(0o600)
    except OSError:
        pass


def ensure_ca(certs: Path) -> tuple[x509.Certificate, ec.EllipticCurvePrivateKey]:
    ca_crt, ca_key = certs / "ca.crt", certs / "ca.key"
    if ca_crt.exists() and ca_key.exists():
        key = serialization.load_pem_private_key(ca_key.read_bytes(), None)
        return x509.load_pem_x509_certificate(ca_crt.read_bytes()), key  # type: ignore[return-value]
    key = ec.generate_private_key(ec.SECP256R1())
    name = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "Physical AirDrop Local CA"),
                      x509.NameAttribute(NameOID.ORGANIZATION_NAME, "Physical AirDrop (dev)")])
    now = dt.datetime.now(dt.timezone.utc)
    cert = (x509.CertificateBuilder().subject_name(name).issuer_name(name).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
            .not_valid_after(now + dt.timedelta(days=3650))
            .add_extension(x509.BasicConstraints(ca=True, path_length=0), critical=True)
            .add_extension(x509.KeyUsage(digital_signature=True, key_cert_sign=True, crl_sign=True,
                                         content_commitment=False, key_encipherment=False, data_encipherment=False,
                                         key_agreement=False, encipher_only=False, decipher_only=False), critical=True)
            .add_extension(x509.SubjectKeyIdentifier.from_public_key(key.public_key()), critical=False)
            .sign(key, hashes.SHA256()))
    ca_crt.write_bytes(cert.public_bytes(serialization.Encoding.PEM))
    _write_key(ca_key, key)
    print(f"  created local CA  -> {ca_crt}")
    return cert, key


def issue_server(certs: Path, ips: list[str], extra_hosts: list[str], force: bool) -> bool:
    meta_path = certs / "server.json"
    sans = {"ips": ips, "hosts": sorted({"localhost", socket.gethostname(), *extra_hosts})}
    if not force and meta_path.exists() and (certs / "server.crt").exists():
        old = json.loads(meta_path.read_text())
        if set(sans["ips"]) <= set(old.get("ips", [])) and set(sans["hosts"]) <= set(old.get("hosts", [])):
            return False
        sans = {"ips": sorted(set(sans["ips"]) | set(old.get("ips", []))),
                "hosts": sorted(set(sans["hosts"]) | set(old.get("hosts", [])))}
    ca_cert, ca_key = ensure_ca(certs)
    key = ec.generate_private_key(ec.SECP256R1())
    now = dt.datetime.now(dt.timezone.utc)
    alt = [x509.DNSName(h) for h in sans["hosts"] if h] + [x509.IPAddress(ipaddress.ip_address(i)) for i in sans["ips"]]
    cert = (x509.CertificateBuilder()
            .subject_name(x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "localhost")]))
            .issuer_name(ca_cert.subject).public_key(key.public_key())
            .serial_number(x509.random_serial_number()).not_valid_before(now - dt.timedelta(days=1))
            # Browsers reject TLS leaf certs valid for more than ~825 days.
            .not_valid_after(now + dt.timedelta(days=800))
            .add_extension(x509.SubjectAlternativeName(alt), critical=False)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([ExtendedKeyUsageOID.SERVER_AUTH]), critical=False)
            .add_extension(x509.AuthorityKeyIdentifier.from_issuer_public_key(ca_key.public_key()), critical=False)
            .sign(ca_key, hashes.SHA256()))
    (certs / "server.crt").write_bytes(cert.public_bytes(serialization.Encoding.PEM)
                                       + ca_cert.public_bytes(serialization.Encoding.PEM))
    _write_key(certs / "server.key", key)
    meta_path.write_text(json.dumps(sans, indent=2))
    print(f"  issued server cert for {', '.join(sans['hosts'] + sans['ips'])}")
    return True


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--certs-dir", type=Path, default=REPO / "certs")
    ap.add_argument("--host", action="append", default=[], help="extra DNS name or IP to include")
    ap.add_argument("--force", action="store_true", help="re-issue the server certificate")
    args = ap.parse_args()
    args.certs_dir.mkdir(parents=True, exist_ok=True)
    extra_ips, extra_hosts = [], []
    for h in args.host:
        try:
            ipaddress.ip_address(h)
            extra_ips.append(h)
        except ValueError:
            extra_hosts.append(h)
    ips = sorted(set(local_ips()) | set(extra_ips))
    if not issue_server(args.certs_dir, ips, extra_hosts, args.force):
        print("  certificates up to date")
    return 0


if __name__ == "__main__":
    sys.exit(main())
