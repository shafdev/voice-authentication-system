# Speaker Verification & Voice Authentication System

A neural speaker verification system built using Resemblyzer that enables
passwordless voice-based authentication. The system enrolls speakers from
audio samples, extracts speaker embeddings, and verifies identity using
cosine similarity. It supports incremental enrollment, multi-speaker
identification, and persistent embedding storage for real-world usage.

---

## Overview

Traditional authentication systems rely on passwords or PINs, which can be
forgotten, stolen, or reused. This project demonstrates a biometric
alternative using voice as an identity signal.

The system works by converting speech into fixed-length neural embeddings
that capture speaker-specific characteristics. During verification, a test
audio sample is compared against enrolled embeddings to determine whether
the speaker matches a known identity.

This project focuses on **clean system design, practical ML usage, and
production-aware engineering**, rather than experimental research code.

## Use Cases

- Voice-based user authentication
- Passwordless login systems
- Call-center or IVR speaker verification
- Voice identity matching for audio platforms
- Biometric identity verification research

## Key Features

- Neural speaker embeddings using Resemblyzer
- Speaker enrollment from one or more audio samples
- Incremental enrollment without overwriting existing data
- Cosine similarity–based verification with configurable thresholds
- Multi-speaker identification (best-match selection)
- Persistent embedding storage using JSON
- Defensive handling of corrupted or empty databases
- Clean, modular, and extensible Python design

---

## How It Works

1. **Enrollment**
   - One or more audio samples are provided for a speaker
   - Each sample is converted into a speaker embedding
   - Embeddings are stored persistently for future verification

2. **Verification**
   - A test audio sample is embedded
   - Cosine similarity is computed against enrolled embeddings
   - An average similarity score determines verification success

3. **Identification**
   - A test sample can be compared against all enrolled speakers
   - The best-matching speaker is returned based on similarity score

---

## Example Usage

```python
from voice_verifier import VoiceVerifier

verifier = VoiceVerifier()

# Enroll a speaker
verifier.enroll_speaker(
    db_path="data/embeddings.json",
    speaker_id="user_1",
    wav_paths=["samples/enroll/sample1.wav", "samples/enroll/sample2.wav"]
)

# Verify speaker identity
result = verifier.verify_speaker(
    db_path="data/embeddings.json",
    speaker_id="user_1",
    test_wav="samples/test/test.wav"
)

print(result)
