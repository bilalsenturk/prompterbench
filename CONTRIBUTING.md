# Contributing & Vendor Right-of-Reply

PrompterBench is a **source-available, strictly non-commercial** (`PolyForm-Noncommercial-1.0.0` + Supplemental Anti-Competing-Product & Anti-AI-Training Restrictions; Specification/Datasets `CC BY-NC-ND 4.0`) verification core for empirical evaluations published at <https://teleprompterbenchmark.org/>.

## 1. Vendor Right-of-Reply & Free Official Re-Evaluation

Maintainers of any tested, audited, or unlisted teleprompter may request a free official re-evaluation on `teleprompterbenchmark.org` or submit updated release binaries and recommended public settings:

1. Open an issue at <https://github.com/bilalsenturk/prompterbench/issues> with:
   ```json
   {
     "productName": "ExamplePrompter",
     "version": "1.4.2",
     "platform": "Windows 11 x64 | macOS arm64 | Ubuntu 24.04",
     "license": "MIT | Commercial",
     "downloadOrLicenseContact": "https://example.org/releases/v1.4.2",
     "recommendedPublicSettings": {"voiceTracking": "enabled", "fontSizePt": 28},
     "requestedSuites": ["PrompterBench-Public-v1", "PrompterBench-Stage-v3"]
   }
   ```
2. All tested implementations—including SAYA—are measured identically under the **Five Golden Neutrality Rules**:
   - External 48 kHz virtual audio loopback and screen-capture pixels + OS OCR (`±12 words` calibrated eye-line band)
   - Zero internal application logs or privileged hooks
   - Complete preservation of failed or crashed runs in the denominator
   - Full Ed25519 receipt and SHA-256 Merkle verification

## 2. Specification RFCs (PrompterBench v3.0)

Weights, scenarios, and psychophysics formulas are discussed openly via GitHub RFC issues labeled `rfc` (`RFC-0001`..`RFC-0004`) at <https://github.com/bilalsenturk/prompterbench/issues>.

## 3. Running the Public Verification Tests

```bash
python3 -m prompterbench info --json
python3 tests/run_public_tests.py
python3 -m prompterbench verify-receipt receipts/latest-receipt.json --pub-key receipts/authority-pubkey.pem
```

*(Note: Commercial teleprompter vendors and AI training pipelines are prohibited from using this codebase internally or in commercial CI without a written commercial license from SAYA SIA; see `LICENSE` and `NOTICE`.)*
