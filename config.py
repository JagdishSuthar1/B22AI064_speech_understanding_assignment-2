"""
Configuration for the Gujarati speech understanding pipeline.
"""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
DATA_DIR = PROJECT_ROOT / "data"
MODELS_DIR = PROJECT_ROOT / "models"
OUTPUTS_DIR = PROJECT_ROOT / "outputs"
MODULES_DIR = PROJECT_ROOT / "modules"

for directory in [DATA_DIR, MODELS_DIR, OUTPUTS_DIR]:
    directory.mkdir(parents=True, exist_ok=True)

TARGET_LANGUAGE = "Gujarati"
TARGET_LANGUAGE_CODE = "gu"
TARGET_SCRIPT = "Gujarati"

SAMPLE_RATE = 22050
INPUT_SAMPLE_RATE = 16000
AUDIO_DURATION_MINUTES = 10

ASSIGNMENT_SEGMENT = DATA_DIR / "assignment_segment.wav"
ORIGINAL_SEGMENT = DATA_DIR / "original_segment.wav"
STUDENT_VOICE_REF = DATA_DIR / "student_voice_ref.wav"
TECHNICAL_GLOSSARY = DATA_DIR / "technical_terms_glossary.json"
PARALLEL_CORPUS = DATA_DIR / "parallel_corpus_gujarati.txt"

OUTPUT_LRL_CLONED = OUTPUTS_DIR / "output_LRL_cloned.wav"
FINAL_METRICS = OUTPUTS_DIR / "final_metrics.json"
PIPELINE_REPORT = OUTPUTS_DIR / "pipeline_report.json"

LID_CONFIG = {
    "sample_rate": INPUT_SAMPLE_RATE,
    "frame_length": 0.025,
    "frame_shift": 0.010,
    "n_mels": 80,
    "hidden_dim": 256,
    "num_heads": 4,
    "target_f1_score": 0.85,
}

STT_CONFIG = {
    "model_name": "openai/whisper-small",
    "language": "hi",
    "beam_size": 5,
    "temperature": 0.0,
}

IPA_CONFIG = {
    "source_languages": ["English", "Hindi"],
    "target_language": TARGET_LANGUAGE,
    "script": TARGET_SCRIPT,
}

TTS_CONFIG = {
    "model": "reference-guided waveform synthesis",
    "speaker_embedding_dim": 256,
    "output_sample_rate": SAMPLE_RATE,
}

EVALUATION_METRICS = {
    "wer_english_threshold": 0.15,
    "wer_hindi_threshold": 0.25,
    "mcd_threshold": 8.0,
    "lid_switching_accuracy_ms": 200,
    "spoofing_eer_threshold": 0.10,
}
