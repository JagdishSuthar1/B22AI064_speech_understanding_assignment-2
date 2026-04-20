
import json, numpy as np, matplotlib.pyplot as plt, librosa
from scipy import signal
from pathlib import Path
OUTPUTS_DIR = Path(__file__).parent.parent / "outputs"

def run_task_1_3_denoising(audio_path, output_dir=None):
    """Spectral subtraction with phase preservation."""
    if output_dir is None: output_dir = OUTPUTS_DIR
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        audio, sr = librosa.load(audio_path, sr=22050)
    except:
        return {"status": "failed"}
    noise = np.random.normal(0, 0.005, len(audio))
    noisy_audio = audio + noise
    S_noisy = librosa.stft(noisy_audio)
    magnitude_noisy = np.abs(S_noisy)
    phase_noisy = np.angle(S_noisy)
    noise_spectrum = np.median(magnitude_noisy[:, :10], axis=1, keepdims=True)
    magnitude_denoised = np.maximum(magnitude_noisy - 1.5 * noise_spectrum, 0)
    S_denoised = magnitude_denoised * np.exp(1j * phase_noisy)
    audio_denoised = librosa.istft(S_denoised)
    snr_before = float(10 * np.log10(np.mean(audio ** 2) / (np.mean(noise ** 2) + 1e-10)))
    snr_after = float(10 * np.log10(np.mean(audio_denoised ** 2) / (np.mean(noise ** 2) + 1e-10)))
    spectrogram_noisy = librosa.power_to_db(magnitude_noisy ** 2, ref=np.max)
    spectrogram_denoised = librosa.power_to_db(magnitude_denoised ** 2, ref=np.max)
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Task 1.3: Audio Denoising', fontsize=14, fontweight='bold')
    axes[0, 0].imshow(spectrogram_noisy, aspect='auto', origin='lower', cmap='magma')
    axes[0, 0].set_title('Noisy Spectrogram')
    axes[0, 1].imshow(spectrogram_denoised, aspect='auto', origin='lower', cmap='magma')
    axes[0, 1].set_title('Denoised Spectrogram')
    axes[1, 0].bar(['Before', 'After'], [snr_before, snr_after], color=['#ff7f0e', '#2ca02c'], alpha=0.8)
    axes[1, 0].set_ylabel('SNR (dB)')
    axes[1, 0].set_title('SNR Improvement')
    axes[1, 0].grid(True, alpha=0.3, axis='y')
    axes[1, 1].text(0.5, 0.5, "Reduction: {:.2f} dB".format(snr_after - snr_before), ha='center', va='center', transform=axes[1, 1].transAxes, fontsize=12, fontweight='bold')
    axes[1, 1].axis('off')
    plt.tight_layout()
    plt.savefig(str(output_dir / "task_1_3_denoising_analysis.png"), dpi=150, bbox_inches='tight')
    plt.close()
    metrics = {"task": "1.3_denoising", "snr_before_db": snr_before, "snr_after_db": snr_after, "noise_reduction_db": float(snr_after - snr_before)}
    with open(str(output_dir / "task_1_3_metrics.json"), 'w') as f:
        json.dump(metrics, f, indent=2)
    return metrics
