"""Tamper-evident cryptographic provenance & Ed25519 receipt verification for PrompterBench v2.0.

Works with zero third-party Python packages by delegating Ed25519 signing/verification
to the system `openssl` CLI (`pkeyutl -sign / -verify -rawin`).
"""

from __future__ import annotations

import base64
import hashlib
import json
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any


def sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_run_provenance(run_dir: Path, scenario_dir: Path | None = None) -> dict[str, str | None]:
    """Compute canonical SHA-256 digests over every raw black-box input/output artifact of a run."""
    digests = {
        "audio_json_sha256": sha256_file(run_dir / "audio.json"),
        "ocr_jsonl_sha256": sha256_file(run_dir / "ocr.jsonl"),
        "telemetry_jsonl_sha256": sha256_file(run_dir / "telemetry.jsonl"),
        "trajectory_json_sha256": sha256_file(run_dir / "trajectory.json"),
        "wav_sha256": sha256_file(scenario_dir / "voice.wav") if scenario_dir else None,
        "script_sha256": sha256_file(scenario_dir / "text.txt") if scenario_dir else None,
    }
    leaf_payload = json.dumps(digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    digests["run_merkle_leaf_sha256"] = hashlib.sha256(leaf_payload).hexdigest()
    return digests


def compute_merkle_root(leaves: list[str]) -> str:
    """Compute deterministic binary SHA-256 Merkle root over sorted leaf hex digests."""
    cleaned = sorted(x for x in leaves if isinstance(x, str) and x)
    if not cleaned:
        return hashlib.sha256(b"prompterbench-empty-merkle").hexdigest()
    layer = [bytes.fromhex(h) if len(h) == 64 else hashlib.sha256(h.encode("utf-8")).digest() for h in cleaned]
    while len(layer) > 1:
        nxt: list[bytes] = []
        for i in range(0, len(layer), 2):
            left = layer[i]
            right = layer[i + 1] if i + 1 < len(layer) else left
            nxt.append(hashlib.sha256(left + right).digest())
        layer = nxt
    return layer[0].hex()


def canonical_receipt_payload(receipt: dict[str, Any]) -> bytes:
    """Return canonical UTF-8 JSON bytes excluding signature/digest envelope fields."""
    stripped = {
        k: v
        for k, v in receipt.items()
        if k not in ("receiptSha256", "signature")
    }
    return json.dumps(stripped, indent=2, ensure_ascii=False).encode("utf-8")


def compute_receipt_sha256(receipt: dict[str, Any]) -> str:
    return hashlib.sha256(canonical_receipt_payload(receipt)).hexdigest()


def generate_ed25519_keypair(priv_path: Path, pub_path: Path) -> None:
    """Generate an Ed25519 keypair via `openssl genpkey`."""
    if not shutil.which("openssl"):
        raise RuntimeError("openssl binary is required for Ed25519 key generation")
    priv_path.parent.mkdir(parents=True, exist_ok=True)
    pub_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        ["openssl", "genpkey", "-algorithm", "ED25519", "-out", str(priv_path)],
        check=True,
        capture_output=True,
    )
    priv_path.chmod(0o600)
    subprocess.run(
        ["openssl", "pkey", "-in", str(priv_path), "-pubout", "-out", str(pub_path)],
        check=True,
        capture_output=True,
    )


def sign_receipt_ed25519(receipt: dict[str, Any], priv_key_path: Path, pub_key_path: Path | None = None) -> dict[str, Any]:
    """Attach `receiptSha256` and an Ed25519 signature block to `receipt`."""
    if not shutil.which("openssl"):
        raise RuntimeError("openssl binary is required for Ed25519 signing")
    digest_hex = compute_receipt_sha256(receipt)
    receipt["receiptSha256"] = digest_hex

    with tempfile.TemporaryDirectory() as td:
        msg_file = Path(td) / "digest.txt"
        sig_file = Path(td) / "sig.bin"
        msg_file.write_text(digest_hex + "\n", encoding="utf-8")
        subprocess.run(
            [
                "openssl",
                "pkeyutl",
                "-sign",
                "-inkey",
                str(priv_key_path),
                "-rawin",
                "-in",
                str(msg_file),
                "-out",
                str(sig_file),
            ],
            check=True,
            capture_output=True,
        )
        sig_b64 = base64.b64encode(sig_file.read_bytes()).decode("ascii")

    pub_pem = pub_key_path.read_text(encoding="utf-8").strip() if pub_key_path and pub_key_path.is_file() else None
    receipt["signature"] = {
        "algorithm": "Ed25519",
        "signedField": "receiptSha256",
        "signatureBase64": sig_b64,
        "publicKeyPem": pub_pem,
    }
    return receipt


def verify_receipt_file(receipt_path: Path, pub_key_path: Path | None = None) -> dict[str, Any]:
    """Verify SHA-256 integrity, Merkle root consistency, and optional Ed25519 signature."""
    receipt = json.loads(receipt_path.read_text(encoding="utf-8-sig"))
    claimed_sha = receipt.get("receiptSha256")
    computed_sha = compute_receipt_sha256(receipt)
    sha_ok = bool(claimed_sha) and (claimed_sha == computed_sha)

    # Verify Merkle root if present
    merkle_ok = True
    claimed_merkle = receipt.get("evidenceMerkleRoot")
    computed_merkle = None
    if claimed_merkle is not None:
        leaves: list[str] = []
        for apps in (receipt.get("suites") or {}).values():
            for app in apps:
                for sc in app.get("scenarios") or []:
                    prov = sc.get("provenance") or {}
                    leaf = prov.get("run_merkle_leaf_sha256")
                    if leaf:
                        leaves.append(leaf)
        computed_merkle = compute_merkle_root(leaves)
        merkle_ok = computed_merkle == claimed_merkle

    sig_status = "unsigned"
    sig_ok = True
    sig_block = receipt.get("signature")
    if isinstance(sig_block, dict) and sig_block.get("signatureBase64"):
        if not shutil.which("openssl"):
            sig_status = "openssl_missing"
            sig_ok = False
        else:
            pub_pem = None
            if pub_key_path and pub_key_path.is_file():
                pub_pem = pub_key_path.read_text(encoding="utf-8")
            elif sig_block.get("publicKeyPem"):
                pub_pem = str(sig_block["publicKeyPem"])
            if not pub_pem:
                sig_status = "missing_public_key"
                sig_ok = False
            else:
                with tempfile.TemporaryDirectory() as td:
                    msg_file = Path(td) / "digest.txt"
                    sig_file = Path(td) / "sig.bin"
                    pk_file = Path(td) / "pub.pem"
                    msg_file.write_text(str(claimed_sha) + "\n", encoding="utf-8")
                    sig_file.write_bytes(base64.b64decode(sig_block["signatureBase64"]))
                    pk_file.write_text(pub_pem, encoding="utf-8")
                    res = subprocess.run(
                        [
                            "openssl",
                            "pkeyutl",
                            "-verify",
                            "-pubin",
                            "-inkey",
                            str(pk_file),
                            "-rawin",
                            "-in",
                            str(msg_file),
                            "-sigfile",
                            str(sig_file),
                        ],
                        capture_output=True,
                        text=True,
                    )
                    sig_ok = res.returncode == 0
                    sig_status = "verified_ed25519" if sig_ok else "invalid_signature"

    valid = sha_ok and merkle_ok and sig_ok
    return {
        "valid": valid,
        "receiptPath": str(receipt_path),
        "schema": receipt.get("schema"),
        "sha256Valid": sha_ok,
        "claimedSha256": claimed_sha,
        "computedSha256": computed_sha,
        "merkleValid": merkle_ok,
        "claimedMerkleRoot": claimed_merkle,
        "computedMerkleRoot": computed_merkle,
        "signatureStatus": sig_status,
        "signatureValid": sig_ok,
    }
