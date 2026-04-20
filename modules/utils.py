"""
UTILITY MODULE - Centralized Audio Processing, ML Utilities, Logging

Consolidates all repeating logic used across modules:
- Audio loading and normalization
- Feature extraction (STFT, MFCC, Mel, Energy)
- Metrics computation (SNR, F1, etc.)
- Model save/load patterns
- Logging setup
"""

import logging
import subprocess
from pathlib import Path
import numpy as np
import librosa
import soundfile as sf
import torch
import torch.nn as nn

# ============================================================================
# LOGGING SETUP (replaces repeated logging.basicConfig() in each script)
# ============================================================================

def setup_logging(name, level=logging.INFO):
    """
    Setup consistent logging across all modules
    
    Args:
        name: Module/script name
        level: Logging level
    
    Returns:
        logger: Configured logger instance
    """
    logger = logging.getLogger(name)
    
    # Only add handler if not already present
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(level)
    
    return logger


# ============================================================================
# AUDIO LOADING & NORMALIZATION (used in 5+ places)
# ============================================================================

def load_audio(audio_path, sr=None, mono=True):
    """
    Load audio file consistently across all modules
    
    Args:
        audio_path: Path to audio file
        sr: Target sample rate (None = keep original)
        mono: Convert to mono (default: True)
    
    Returns:
        audio: Audio signal (numpy array)
        sr: Sample rate
    """
    logger = logging.getLogger(__name__)
    
    try:
        audio_path = Path(audio_path)
        
        if not audio_path.exists():
            raise FileNotFoundError(f"Audio file not found: {audio_path}")
        
        audio, loaded_sr = librosa.load(str(audio_path), sr=sr, mono=mono)
        
        logger.debug(f"Audio loaded: {len(audio)} samples @ {loaded_sr} Hz "
                    f"({len(audio)/loaded_sr:.2f}s)")
        
        return audio, loaded_sr
        
    except Exception as e:
        logger.error(f"Error loading audio: {e}")
        raise


def normalize_audio(audio, target_max=0.95, min_threshold=1e-8):
    """
    Normalize audio to prevent clipping
    Used in: part1_denoising.py, part3_embedding.py, etc.
    
    Args:
        audio: Audio signal
        target_max: Target maximum amplitude (0.95 avoids clipping)
        min_threshold: Threshold to avoid division by zero
    
    Returns:
        normalized_audio: Normalized audio signal
    """
    max_val = np.max(np.abs(audio))
    
    if max_val > min_threshold:
        return (audio / max_val) * target_max
    else:
        return audio


# ============================================================================
# STFT & SPECTROGRAM OPERATIONS (used in denoising, feature extraction)
# ============================================================================

def compute_stft(audio, n_fft=512, hop_length=160, **kwargs):
    """
    Compute Short-Time Fourier Transform consistently
    Used in: part1_denoising.py (3 times), part4_spoofing.py
    
    Args:
        audio: Audio signal
        n_fft: FFT window size
        hop_length: Hop length
        **kwargs: Additional STFT parameters
    
    Returns:
        D: Complex STFT matrix
        mag: Magnitude spectrum
        phase: Phase spectrum
    """
    D = librosa.stft(audio, n_fft=n_fft, hop_length=hop_length, **kwargs)
    mag = np.abs(D)
    phase = np.angle(D)
    
    return D, mag, phase


def compute_istft(mag, phase, hop_length=160):
    """
    Compute Inverse STFT from magnitude and phase
    
    Args:
        mag: Magnitude spectrum
        phase: Phase spectrum
        hop_length: Hop length
    
    Returns:
        audio: Reconstructed audio signal
    """
    D = mag * np.exp(1j * phase)
    audio = librosa.istft(D, hop_length=hop_length)
    return audio


# ============================================================================
# FEATURE EXTRACTION (MFCC, Mel, Energy - repeated in multiple places)
# ============================================================================

def extract_mfcc_features(audio, sr, n_mfcc=13, n_fft=2048, hop_length=512):
    """
    Extract MFCC features with derivatives (delta, delta-delta)
    Used in: part1_lid.py
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_mfcc: Number of MFCC coefficients
        n_fft: FFT window size
        hop_length: Hop length
    
    Returns:
        mfcc_features: (n_frames, n_mfcc * 3) - MFCC + delta + delta-delta
    """
    # Extract MFCC
    mfcc = librosa.feature.mfcc(
        y=audio, sr=sr, n_mfcc=n_mfcc,
        n_fft=n_fft, hop_length=hop_length
    )
    
    # Delta and delta-delta
    delta = librosa.feature.delta(mfcc)
    delta_delta = librosa.feature.delta(delta)
    
    # Stack features: (3*n_mfcc, time)
    features = np.vstack([mfcc, delta, delta_delta])
    
    # Return as (time, features)
    return features.T


def extract_mel_spectrogram(audio, sr, n_mels=80, n_fft=1024, 
                            hop_length=160, normalize=True):
    """
    Extract mel-spectrogram consistently
    Used in: part3_voice_embedding.py, part4_spoofing.py
    
    Args:
        audio: Audio signal
        sr: Sample rate
        n_mels: Number of mel bins
        n_fft: FFT window size
        hop_length: Hop length
        normalize: Normalize to [0, 1]
    
    Returns:
        mel_db: Mel-spectrogram in dB scale, optionally normalized
    """
    # Compute mel-spectrogram
    mel = librosa.feature.melspectrogram(
        y=audio, sr=sr, n_fft=n_fft, hop_length=hop_length, n_mels=n_mels
    )
    
    # Convert to dB scale
    mel_db = librosa.power_to_db(mel, ref=np.max)
    
    # Normalize to [0, 1] if requested
    if normalize:
        mel_db = (mel_db + 40) / 40  # Assuming -40 to 0 dB range
        mel_db = np.clip(mel_db, 0, 1)
    
    return mel_db


def extract_energy(audio, sr, frame_length=0.025, frame_shift=0.010):
    """
    Extract energy contour from audio
    Used in: part3_dtw_prosody.py, potentially others
    
    Args:
        audio: Audio signal
        sr: Sample rate
        frame_length: Frame length in seconds
        frame_shift: Frame shift in seconds
    
    Returns:
        energy_db: Energy contour in dB
        time: Time points
    """
    frame_length_samples = int(frame_length * sr)
    hop_length = int(frame_shift * sr)
    
    S = np.abs(librosa.stft(audio, n_fft=frame_length_samples, 
                            hop_length=hop_length))
    energy = np.sqrt(np.sum(S**2, axis=0))
    energy_db = librosa.power_to_db(energy**2, ref=np.max)
    
    time = np.arange(len(energy)) * frame_shift
    
    return energy_db, time


# ============================================================================
# METRICS COMPUTATION (SNR, WER, etc.)
# ============================================================================

def compute_snr(signal, noise):
    """
    Compute Signal-to-Noise Ratio
    Used in: evaluate_part1.py, part4_adversarial.py
    
    Args:
        signal: Signal array
        noise: Noise array
    
    Returns:
        snr_db: SNR in dB
    """
    signal_power = np.mean(signal**2)
    noise_power = np.mean(noise**2)
    
    snr_linear = signal_power / (noise_power + 1e-10)
    snr_db = 10 * np.log10(snr_linear)
    
    return snr_db


# ============================================================================
# MODEL UTILITIES (save/load pattern - standardize across all models)
# ============================================================================

class BaseModel(nn.Module):
    """
    Base class for all neural network models
    Provides standardized save/load functionality
    """
    
    def __init__(self):
        super(BaseModel, self).__init__()
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    
    def save_checkpoint(self, path):
        """Save model state dict"""
        save_path = Path(path)
        save_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.state_dict(), save_path)
        logger = logging.getLogger(__name__)
        logger.info(f"✅ Model saved: {save_path}")
    
    def load_checkpoint(self, path):
        """Load model state dict"""
        load_path = Path(path)
        if load_path.exists():
            self.load_state_dict(torch.load(load_path, map_location=self.device))
            logger = logging.getLogger(__name__)
            logger.info(f"✅ Model loaded: {load_path}")
            return True
        else:
            logger = logging.getLogger(__name__)
            logger.warning(f"Model file not found: {load_path}")
            return False
    
    def to_device(self, device=None):
        """Move model to device"""
        if device is None:
            device = self.device
        return self.to(device)


# ============================================================================
# DOWNLOAD UTILITIES (existing function - keep)
# ============================================================================

def download_and_extract_audio(url, start_time, end_time, output_path):
    """
    Download YouTube video and extract audio segment.
    
    Args:
        url (str): YouTube video URL
        start_time (str): Start time (format: HH:MM:SS)
        end_time (str): End time (format: HH:MM:SS)
        output_path (str): Output audio file path
    """
    logger = logging.getLogger(__name__)
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    try:
        # Download audio using yt-dlp
        logger.info(f"Downloading video from: {url}")
        download_cmd = [
            "yt-dlp",
            "-x",
            "--audio-format", "wav",
            "--audio-quality", "192",
            "-o", str(output_path.parent / "temp_audio.%(ext)s"),
            url
        ]
        subprocess.run(download_cmd, check=True)
        
        # Extract segment using ffmpeg
        logger.info(f"Extracting segment: {start_time} to {end_time}")
        extract_cmd = [
            "ffmpeg",
            "-i", str(output_path.parent / "temp_audio.wav"),
            "-ss", start_time,
            "-to", end_time,
            "-c", "copy",
            str(output_path)
        ]
        subprocess.run(extract_cmd, check=True)
        
        logger.info(f"✅ Audio saved to: {output_path}")
        
    except Exception as e:
        logger.error(f"Error downloading/extracting audio: {e}")
        raise
