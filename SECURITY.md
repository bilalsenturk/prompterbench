# Security & Benchmark-Integrity Policy

## Supported Versions

| Version | Supported |
| --- | --- |
| `2.0.x` | Yes |

## Reporting a Vulnerability or Integrity Issue

If you discover a security vulnerability in the PrompterBench harness, a cryptographic receipt verification bug, or a scoring exploit (for example, a way for a frozen or non-tracking screen to game pause or ad-lib subscores):

- Open a private security advisory on GitHub at <https://github.com/bilalsenturk/prompterbench/security/advisories> with a minimal reproducible example or receipt artifact.
- Do not include proprietary commercial binaries, license keys, or private credentials in public issues.

## Cryptographic Provenance

Official live receipts published at `https://teleprompterbenchmark.org/api/v1/latest-receipt.json` are signed with an Ed25519 authority key (`receipts/authority-pubkey.pem`) and embed per-run SHA-256 leaves under an Evidence Merkle Root. Verify any receipt offline:

```bash
python3 -m prompterbench verify-receipt receipts/latest-receipt.json --pub-key receipts/authority-pubkey.pem
```
