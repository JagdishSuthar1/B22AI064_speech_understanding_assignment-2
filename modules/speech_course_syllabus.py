#!/usr/bin/env python3
"""
Speech Course Syllabus & Technical Vocabulary
For Task 1.2: N-gram Language Model training
"""

# Core speech processing concepts
SPEECH_PROCESSING_TERMS = {
    # Fundamental concepts
    "stochastic": "random, probabilistic",
    "cepstrum": "spectrum of the logarithm of spectrum",
    "spectrogram": "time-frequency representation of signal",
    "mel-scale": "perceptual frequency scale",
    "mfcc": "mel-frequency cepstral coefficients",
    "formant": "peak in frequency spectrum",
    "pitch": "fundamental frequency",
    "phoneme": "distinct sound unit",
    "prosody": "rhythm, stress, intonation",
    
    # Signal processing
    "fourier": "frequency domain transform",
    "fft": "fast fourier transform",
    "windowing": "segmentation with taper function",
    "hop_length": "frame overlap parameter",
    "dft": "discrete fourier transform",
    "spectrogram": "time-frequency energy distribution",
    "magnitude": "absolute value of complex signal",
    "phase": "angular component of complex signal",
    
    # Features
    "feature": "numerical representation",
    "extraction": "computation from raw signal",
    "delta": "first derivative of feature",
    "acceleration": "second derivative of feature",
    "normalization": "zero-mean unit-variance scaling",
    "standardization": "statistical normalization",
    
    # Acoustic modeling
    "gmm": "gaussian mixture model",
    "hmm": "hidden markov model",
    "viterbi": "optimal path decoding algorithm",
    "emission": "observation probability",
    "transition": "state change probability",
    "acoustic": "sound-related",
    
    # Language models
    "ngram": "n-gram language model",
    "unigram": "single word probability",
    "bigram": "two-word sequence probability",
    "trigram": "three-word sequence probability",
    "probability": "likelihood estimation",
    "smoothing": "probability regularization",
    "backoff": "fallback probability estimation",
    "discount": "Kneser-Ney discounting",
    
    # Deep learning
    "neural": "artificial neural network",
    "lstm": "long short-term memory",
    "rnn": "recurrent neural network",
    "cnn": "convolutional neural network",
    "transformer": "attention-based architecture",
    "attention": "weighted focus mechanism",
    "embedding": "high-dimensional vector representation",
    "encoder": "feature transformation network",
    "decoder": "sequence generation network",
    
    # Code-switching specific
    "codeswitching": "language alternation",
    "codeswitched": "containing language mix",
    "hinglish": "hindi-english code-switching",
    "language": "linguistic system",
    "identification": "detection or recognition",
    "lid": "language identification",
    
    # Speech recognition
    "transcription": "text output from speech",
    "recognition": "decoding process",
    "decoding": "inference from acoustic model",
    "beam": "beam search decoding",
    "hypothesis": "potential decoding path",
    "score": "log probability ranking",
    
    # Synthesis
    "synthesis": "generation from text",
    "vocoder": "waveform generator",
    "mel-spectrogram": "perceptual frequency representation",
    "griffin-lim": "phase reconstruction algorithm",
    "waveform": "time-domain signal",
    
    # Preprocessing
    "denoising": "noise removal",
    "normalization": "amplitude scaling",
    "preprocessing": "input signal preparation",
    "filtering": "frequency response modification",
    "augmentation": "data variation generation",
    
    # Metrics
    "accuracy": "correct classification rate",
    "precision": "true positive rate ratio",
    "recall": "completeness of detection",
    "f1": "harmonic mean of precision and recall",
    "wer": "word error rate",
    "cer": "character error rate",
    "mcd": "mel-cepstral distortion",
    
    # General ML
    "training": "parameter optimization",
    "validation": "generalization assessment",
    "testing": "final evaluation",
    "loss": "optimization objective",
    "gradient": "parameter update direction",
    "convergence": "optimization termination",
    "epoch": "full dataset pass",
    "batch": "subset of data",
    "optimization": "loss minimization",
    "adam": "adaptive moment estimation optimizer",
    "learning_rate": "gradient step size",
    "regularization": "overfitting prevention",
}

# Course syllabus outline
COURSE_SYLLABUS = """
SPEECH SIGNAL PROCESSING AND RECOGNITION

Module 1: Fundamentals of Speech Signal Processing
  • Introduction to speech signal properties
  • Stochastic models of speech production
  • Time-frequency analysis and spectrograms
  • Mel-scale frequency representation
  • Cepstral analysis and MFCC computation
  • Formant extraction and pitch detection
  • Windowing functions and spectral leakage

Module 2: Digital Signal Processing Basics
  • Fourier Transform and FFT algorithms
  • Discrete-time signal processing
  • Filtering and frequency response
  • Magnitude and phase representation
  • Spectrogram computation
  • Time-domain and frequency-domain analysis

Module 3: Speech Feature Extraction
  • Feature extraction techniques
  • Delta and acceleration coefficients
  • Mean and variance normalization
  • Standardization of acoustic features
  • Feature dimension reduction
  • Speaker normalization

Module 4: Acoustic and Language Modeling
  • Gaussian Mixture Models (GMM)
  • Hidden Markov Models (HMM)
  • Viterbi algorithm for decoding
  • Emission and transition probabilities
  • N-gram language models
  • Probability smoothing techniques
  • Backoff and discounting strategies

Module 5: Deep Learning for Speech
  • Artificial neural networks
  • LSTM and RNN architectures
  • Convolutional neural networks
  • Transformer-based models
  • Attention mechanisms
  • Embedding representations
  • Encoder-decoder architectures

Module 6: Speech Recognition Systems
  • Automatic speech recognition (ASR) pipeline
  • Acoustic modeling and decoding
  • Beam search algorithms
  • Language model integration
  • Hypothesis generation and scoring
  • Recognition accuracy metrics

Module 7: Code-Switching and Language Identification
  • Code-switching phenomena in multilingual speech
  • Hinglish and other mixed-language systems
  • Language identification (LID) at frame level
  • Multi-lingual speech processing
  • Code-switching boundary detection

Module 8: Speech Synthesis
  • Text-to-speech (TTS) systems
  • Mel-spectrogram generation
  • Vocoder technology
  • Griffin-Lim phase reconstruction
  • Speaker embedding and voice cloning
  • Waveform generation

Module 9: Audio Preprocessing
  • Speech denoising techniques
  • Amplitude normalization
  • Voice activity detection
  • Audio augmentation methods
  • Quality assessment

Module 10: Evaluation Metrics
  • Word Error Rate (WER)
  • Character Error Rate (CER)
  • Mel-Cepstral Distortion (MCD)
  • Accuracy, Precision, and Recall
  • F1-score computation
  • ROC curves and evaluation methodology

Module 11: Advanced Topics
  • Adversarial robustness in speech systems
  • Spoofing detection and countermeasures
  • Prosody modeling and transfer
  • Dynamic Time Warping (DTW)
  • Domain adaptation and transfer learning
  • Multi-task learning for speech processing
"""

# Priority keywords for speech courses (high TF-IDF likely)
PRIORITY_TECHNICAL_TERMS = [
    "stochastic",
    "cepstrum", "cepstral",
    "spectrogram",
    "mel", "mfcc",
    "formant",
    "pitch", "fundamental",
    "phoneme",
    "prosody",
    "fourier", "fft",
    "hmm", "hidden", "markov",
    "viterbi",
    "gmm", "gaussian", "mixture",
    "ngram", "language", "model",
    "lstm", "rnn", "neural",
    "attention", "transformer",
    "embedding",
    "codeswitching", "hinglish",
    "lid", "identification",
    "transcription",
    "decoding", "beam",
    "synthesis", "vocoder",
    "denoising",
    "wer", "error", "rate",
    "mcd", "distortion",
]

# Common phrases in speech processing literature
TECHNICAL_PHRASES = [
    "speech signal",
    "acoustic model",
    "language model",
    "feature extraction",
    "time frequency",
    "frequency domain",
    "hidden state",
    "emission probability",
    "transition probability",
    "beam search",
    "hypothesis score",
    "decoder output",
    "language identification",
    "code switching",
    "frame level",
    "speaker embedding",
    "mel spectrogram",
    "log probability",
    "gradient descent",
    "training loss",
    "validation accuracy",
    "test set",
    "convergence criterion",
]

# Build complete training corpus for N-gram model
def get_training_corpus():
    """Get complete corpus for N-gram training"""
    corpus = COURSE_SYLLABUS + "\n"
    for term, definition in SPEECH_PROCESSING_TERMS.items():
        corpus += f"{term} {definition} "
    for phrase in TECHNICAL_PHRASES:
        corpus += f"{phrase} "
    return corpus

def get_vocabulary():
    """Get complete vocabulary dictionary"""
    vocab = {
        "terms": SPEECH_PROCESSING_TERMS,
        "phrases": TECHNICAL_PHRASES,
        "priority_terms": PRIORITY_TECHNICAL_TERMS,
    }
    return vocab

if __name__ == "__main__":
    print("SPEECH COURSE SYLLABUS AND VOCABULARY")
    print("=" * 80)
    print(f"\nTotal technical terms: {len(SPEECH_PROCESSING_TERMS)}")
    print(f"Priority terms: {len(PRIORITY_TECHNICAL_TERMS)}")
    print(f"Technical phrases: {len(TECHNICAL_PHRASES)}")
    print("\nSample terms:")
    for i, (term, defn) in enumerate(list(SPEECH_PROCESSING_TERMS.items())[:10]):
        print(f"  {term}: {defn}")
    print("\n" + "=" * 80)
