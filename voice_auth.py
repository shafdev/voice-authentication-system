"""
Core speaker verification logic using Resemblyzer.

This module provides functionality to:
- Enroll speakers from one or more audio samples
- Verify a speaker against enrolled samples
- Identify the best-matching speaker from a database

Note:
- This implementation focuses on speaker verification.
- Anti-spoofing (deepfake / replay detection) is not included
  and can be added as a future enhancement.
"""

import os
import json
import logging
from pathlib import Path
from typing import List, Dict, Optional
import numpy as np
from resemblyzer import VoiceEncoder, preprocess_wav


# -------------------------------------------------------------------
# Configuration
# -------------------------------------------------------------------

DEFAULT_THRESHOLD = 0.75

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)


# -------------------------------------------------------------------
# Voice Verifier
# -------------------------------------------------------------------

class VoiceVerifier:
    """
    Handles speaker enrollment and verification using Resemblyzer embeddings.
    """

    def __init__(self):
        """
        Initializes the VoiceVerifier with lazy-loaded VoiceEncoder.
        """
        self._encoder: Optional[VoiceEncoder] = None

    def _get_encoder(self) -> VoiceEncoder:
        """
        Lazily initializes and returns the VoiceEncoder.
        """
        if self._encoder is None:
            logger.info("Loading Resemblyzer VoiceEncoder into memory...")
            self._encoder = VoiceEncoder()
        return self._encoder

    # -------------------------------------------------------------------
    # Embedding & Similarity
    # -------------------------------------------------------------------

    def embed_audio_file(self, wav_path: str) -> np.ndarray:
        """
        Preprocesses an audio file and returns a single speaker embedding.

        Args:
            wav_path: Path to WAV/MP3 audio file.

        Returns:
            256-dim speaker embedding as numpy array.
        """
        encoder = self._get_encoder()
        wav = preprocess_wav(wav_path)
        return encoder.embed_utterance(wav)

    def cosine_similarity(self, a: np.ndarray, b: np.ndarray) -> float:
        """
        Computes cosine similarity between two vectors.
        """
        denom = np.linalg.norm(a) * np.linalg.norm(b)
        if denom == 0:
            return 0.0
        return float(np.dot(a, b) / denom)

    # -------------------------------------------------------------------
    # Database Utilities
    # -------------------------------------------------------------------

    def save_embeddings_db(self, db_path: str, db: Dict[str, List[List[float]]]) -> None:
        """
        Saves the embeddings database to disk.
        """
        Path(db_path).parent.mkdir(parents=True, exist_ok=True)
        with open(db_path, "w") as f:
            json.dump(db, f, indent=2)

    def load_embeddings_db(self, db_path: str) -> Dict[str, List[List[float]]]:
        """
        Loads the embeddings database from disk.
        Returns an empty dict if file does not exist or is invalid.
        """
        if not os.path.exists(db_path):
            return {}

        try:
            with open(db_path, "r") as f:
                content = f.read().strip()
                if not content:
                    logger.warning("Embeddings DB exists but is empty. Initializing new DB.")
                    return {}
                return json.loads(content)

        except Exception as e:
            logger.error(f"Embeddings DB is corrupted or invalid JSON. Reinitializing DB. {e}")
            return {}


    # -------------------------------------------------------------------
    # Enrollment
    # -------------------------------------------------------------------

    def enroll_speaker(self, db_path: str, speaker_id: str, wav_paths: List[str]) -> None:
        """
        Enrolls a speaker using one or more audio samples.

        Args:
            db_path: Path to embeddings database JSON.
            speaker_id: Unique identifier for the speaker.
            wav_paths: List of audio file paths.
        """
        if not wav_paths:
            raise ValueError("No audio files provided for enrollment.")

        db = self.load_embeddings_db(db_path)
        embeddings: List[List[float]] = []

        for path in wav_paths:
            logger.info(f"Processing enrollment audio: {path}")
            emb = self.embed_audio_file(path)
            embeddings.append(emb.tolist())

        # Append instead of overwrite (supports incremental enrollment)
        db.setdefault(speaker_id, []).extend(embeddings)
        self.save_embeddings_db(db_path, db)

        logger.info(
            f"Enrolled speaker '{speaker_id}' with {len(embeddings)} new sample(s). "
            f"Total samples: {len(db[speaker_id])}"
        )

    # -------------------------------------------------------------------
    # Verification
    # -------------------------------------------------------------------

    def verify_speaker(
        self,
        db_path: str,
        speaker_id: str,
        test_wav: str,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> Dict:
        """
        Verifies whether a test audio matches a specific enrolled speaker.
        """
        db = self.load_embeddings_db(db_path)
        if speaker_id not in db:
            raise ValueError(f"Speaker '{speaker_id}' not found in database.")

        test_emb = self.embed_audio_file(test_wav)
        enrolled_embs = [np.array(e) for e in db[speaker_id]]

        scores = [self.cosine_similarity(test_emb, e) for e in enrolled_embs]
        avg_score = float(np.mean(scores))

        return {
            "speaker_id": speaker_id,
            "scores": scores,
            "avg_score": avg_score,
            "threshold": threshold,
            "verified": avg_score >= threshold,
        }

    def verify_against_all(
        self,
        db_path: str,
        test_wav: str,
        threshold: float = DEFAULT_THRESHOLD,
    ) -> Dict:
        """
        Compares a test audio against all enrolled speakers
        and returns the best match.
        """
        db = self.load_embeddings_db(db_path)
        if not db:
            raise ValueError("No enrolled speakers in database.")

        test_emb = self.embed_audio_file(test_wav)
        results = {}

        for speaker_id, emb_list in db.items():
            emb_arrays = [np.array(e) for e in emb_list]
            scores = [self.cosine_similarity(test_emb, e) for e in emb_arrays]
            avg_score = float(np.mean(scores))

            results[speaker_id] = {
                "scores": scores,
                "avg_score": avg_score,
                "verified": avg_score >= threshold,
            }

        best_speaker, best_info = max(
            results.items(), key=lambda item: item[1]["avg_score"]
        )

        return {
            "best_speaker": best_speaker,
            "best_info": best_info,
            "all_results": results,
        }


# -------------------------------------------------------------------
# Example Usage
# -------------------------------------------------------------------

if __name__ == "__main__":
    verifier = VoiceVerifier()

    DB_PATH = "./data/embeddings.json"
    AUDIO_DIR = "./samples/enroll"

    wav_files = [
        os.path.join(AUDIO_DIR, f)
        for f in os.listdir(AUDIO_DIR)
        if f.endswith((".wav", ".mp3"))
    ]

    verifier.enroll_speaker(
        db_path=DB_PATH,
        speaker_id="demo_user",
        wav_paths=wav_files,
    )

    result = verifier.verify_speaker(
        db_path=DB_PATH,
        speaker_id="demo_user",
        test_wav="samples/test/test_3.mp3",
    )

    logger.info(f"Verification result: {result}")
