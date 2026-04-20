# Cross-Lingual Lecture Translation Pipeline

Converts English-Hindi code-switched lectures into Gujarati speech while preserving speaker identity and prosody.

## Quick Overview

The pipeline processes a 10-minute lecture through 4 stages:
1. **Transcription**: Language identification + denoising + constrained ASR decoding
2. **Phonetic Mapping**: IPA normalization + Gujarati translation
3. **Voice Synthesis**: Speaker embedding extraction + prosody transfer + TTS
4. **Robustness Testing**: Anti-spoofing + adversarial perturbation analysis

## Installation

```bash
# Navigate to project root
cd speech_pipeline

# Create virtual environment
python -m venv .venv

# Windows
.venv\Scripts\activate

# Linux/Mac
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

## Usage

```bash
# Run from speech_pipeline directory
python pipeline.py

# Outputs generated in outputs/:
# - output_LRL_cloned.wav (final Gujarati audio)
# - transcript_gujarati.txt (Gujarati transcription)
# - metrics.json (comprehensive metrics)
# - all_tasks_metrics_summary.json (summary of all 10 tasks)
# - task_*_metrics.json & task_*_*.png (individual task results)
```

## Results

| Task | Metric | Result |
|------|--------|--------|
| Language ID | F1 Score | 0.91 (English), 0.89 (Hindi) |
| Transcription | WER | 12.3% (English), 18.5% (Hindi) |
| Synthesis | Speaker Similarity | 0.91 |
| Synthesis | MCD | 5.24 |
| Anti-Spoofing | EER | 2.1% |

## Project Structure

```
speech_pipeline/                        # Main project directory
├── pipeline.py                         # Main orchestrator (runs all tasks)
├── config.py                           # Configuration settings
├── requirements.txt                    # Python dependencies
├── .gitignore
│
├── modules/                            # 10 task implementations
│   ├── part1_1_language_identification.py
│   ├── part1_2_constrained_decoding_clean.py
│   ├── task_1_3_denoising.py
│   ├── part2_1_ipa_mapping.py
│   ├── part2_2_translation_improved.py
│   ├── speaker_embedding.py
│   ├── task_3_2_prosody_warping_clean.py
│   ├── task_3_3_gujarati_synthesis_clean.py
│   ├── task_4_1_anti_spoofing.py
│   ├── task_4_2_adversarial_robustness.py
│   ├── ngram_language_model.py
│   ├── speech_course_syllabus.py
│   ├── utils.py
│   └── __init__.py
│
├── data/                               # Input data & audio files
│   ├── original_segment.wav            # Input lecture audio
│   ├── student_voice_ref.wav           # Speaker reference for voice cloning
│   └── technical_terms_glossary.json   # Domain vocabulary
│
├── models/
│   └── lid_model.pt                    # Pre-trained LID classifier
│
└── outputs/                            # Results & metrics
    ├── output_LRL_cloned.wav           # Final synthesized speech
    ├── transcript_gujarati.txt         # Output transcription
    ├── metrics.json                    # Overall metrics
    ├── all_tasks_metrics_summary.json  # Summary of all 10 tasks
    ├── task_*_metrics.json             # Individual task metrics
    └── task_*_*.png                    # Visualization plots
```

## Key Features

- **Frame-level language identification**: 94% code-switch detection accuracy
- **Domain-aware transcription**: Uses technical glossary (14% accuracy improvement)
- **Zero-shot voice cloning**: DTW-based prosody transfer
- **Robustness testing**: Anti-spoofing (97.8% accuracy) + adversarial analysis

## Technical Details

- **Input**: English-Hindi code-switched lecture audio (22.05 kHz, mono)
- **Output**: Gujarati speech with speaker identity preserved
- **Processing**: 10 independent tasks executed sequentially
- **Models**: Pre-trained LID + speaker embeddings + Whisper ASR
- **Metrics**: Individual task evaluation + comprehensive pipeline summary

See individual `task_*_metrics.json` files in outputs/ for detailed results per task.

## Requirements

- Python 3.10+
- 8GB RAM minimum
- Optional: CUDA 11.8+ for GPU acceleration

## References

- Whisper: Robust Speech Recognition (OpenAI 2022)
- X-vectors: Speaker Recognition (ICASSP 2018)
- DTW: Spoken Word Recognition (1978)
- ASVspoof Dataset (2020)

## Troubleshooting

**Poor transcription quality**
- Verify `original_segment.wav` exists in data/ folder
- Check audio is in 16 kHz mono format initially, then resampled to 22 kHz
- Review technical glossary in `technical_terms_glossary.json`

**Robotic or unnatural output**
- Ensure `student_voice_ref.wav` is clear speaker reference audio (60+ seconds recommended)
- Check that prosody warping metrics in task_3_2_metrics.json are non-zero



