# scipy_free_instrument_detector.py
import numpy as np
import librosa
import os
import warnings
import random
from tqdm import tqdm

warnings.filterwarnings('ignore')

# ==================== CONFIGURATION ====================
INSTRUMENT_PROFILES = {
    'guitar': {
        'frequency_range': (80, 1200),
        'harmonic_richness': 0.7,
        'attack_speed': 0.3,
        'typical_tempo': (60, 160),
    },
    'piano': {
        'frequency_range': (27, 4186),
        'harmonic_richness': 0.8,
        'attack_speed': 0.1,
        'typical_tempo': (40, 180),
    },
    'violin': {
        'frequency_range': (196, 3136),
        'harmonic_richness': 0.6,
        'attack_speed': 0.4,
        'typical_tempo': (40, 160),
    },
    'drums': {
        'frequency_range': (20, 200),
        'harmonic_richness': 0.2,
        'attack_speed': 0.9,
        'typical_tempo': (60, 200),
    },
    'bass': {
        'frequency_range': (20, 300),
        'harmonic_richness': 0.4,
        'attack_speed': 0.2,
        'typical_tempo': (60, 140),
    },
    'vocals': {
        'frequency_range': (85, 1100),
        'harmonic_richness': 0.5,
        'attack_speed': 0.3,
        'typical_tempo': (60, 150),
    },
    'trumpet': {
        'frequency_range': (165, 988),
        'harmonic_richness': 0.7,
        'attack_speed': 0.2,
        'typical_tempo': (60, 180),
    },
    'saxophone': {
        'frequency_range': (69, 830),
        'harmonic_richness': 0.6,
        'attack_speed': 0.3,
        'typical_tempo': (50, 160),
    },
    'flute': {
        'frequency_range': (261, 2093),
        'harmonic_richness': 0.3,
        'attack_speed': 0.1,
        'typical_tempo': (40, 140),
    },
    'cello': {
        'frequency_range': (65, 987),
        'harmonic_richness': 0.5,
        'attack_speed': 0.3,
        'typical_tempo': (40, 120),
    }
}

AUDIO_CONFIG = {
    'sample_rate': 22050,
    'duration': 10,
    'n_mels': 128,
    'hop_length': 512
}

# ==================== AUDIO ANALYSIS ENGINE ====================
class SimpleAudioAnalyzer:
    def __init__(self):
        self.config = AUDIO_CONFIG
        
    def safe_load_audio(self, file_path):
        """Safely load audio without scipy dependencies"""
        try:
            y, sr = librosa.load(file_path, sr=self.config['sample_rate'])
            return y, sr
        except Exception as e:
            print(f"❌ Error loading audio: {e}")
            return None, None
        
    def analyze_audio_file(self, file_path):
        """Comprehensive audio analysis without scipy"""
        print(f"🔍 Analyzing: {os.path.basename(file_path)}")
        
        y, sr = self.safe_load_audio(file_path)
        if y is None:
            return None
        
        try:
            # Analyze the entire file (simpler approach)
            total_duration = len(y) / sr
            
            # Extract features from the entire audio
            features = self.extract_audio_features(y, sr)
            predictions = self.predict_instruments(features)
            
            return {
                'file_path': file_path,
                'duration': total_duration,
                'instruments': predictions,
                'audio_features': features
            }
            
        except Exception as e:
            print(f"❌ Error analyzing {file_path}: {e}")
            return None
    
    def extract_audio_features(self, y, sr):
        """Extract audio features without scipy dependencies"""
        features = {}
        
        # Basic time domain features
        features['rms'] = float(np.sqrt(np.mean(y**2)))
        features['zero_crossing'] = float(np.mean(librosa.zero_crossings(y)))
        
        # Spectral features using librosa (no scipy)
        try:
            # Use librosa's built-in functions that don't depend on scipy.signal
            stft = np.abs(librosa.stft(y))
            
            # Spectral centroid
            frequencies = librosa.fft_frequencies(sr=sr)
            spectral_centroid = np.sum(frequencies[:, np.newaxis] * stft, axis=0) / np.sum(stft, axis=0)
            features['spectral_centroid'] = float(np.mean(spectral_centroid))
            
            # Spectral rolloff
            spectral_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
            features['spectral_rolloff'] = float(np.mean(spectral_rolloff))
            
        except:
            # Fallback if spectral features fail
            features['spectral_centroid'] = 1000.0
            features['spectral_rolloff'] = 4000.0
        
        # Mel features (usually safe)
        try:
            mel_spec = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=64)  # Reduced for stability
            mel_spec_db = librosa.power_to_db(mel_spec, ref=np.max)
            features['mel_mean'] = float(np.mean(mel_spec_db))
            features['mel_std'] = float(np.std(mel_spec_db))
        except:
            features['mel_mean'] = -40.0
            features['mel_std'] = 10.0
        
        # Chroma features
        try:
            chroma = librosa.feature.chroma_stft(y=y, sr=sr)
            features['chroma_std'] = float(np.std(chroma))
        except:
            features['chroma_std'] = 0.1
        
        # Tempo estimation
        try:
            tempo, _ = librosa.beat.beat_track(y=y, sr=sr)
            features['tempo'] = float(tempo)
        except:
            features['tempo'] = 120.0
        
        # Harmonic/Percussive separation using simple method
        try:
            # Simple harmonic content estimation
            harmonic_content = np.mean(np.abs(librosa.effects.harmonic(y)))
            percussive_content = np.mean(np.abs(librosa.effects.percussive(y)))
            total_content = harmonic_content + percussive_content + 1e-8
            features['harmonic_ratio'] = float(harmonic_content / total_content)
        except:
            features['harmonic_ratio'] = 0.5
        
        return features
    
    def predict_instruments(self, features):
        """Predict instruments based on audio features"""
        scores = {}
        
        for instrument, profile in INSTRUMENT_PROFILES.items():
            score = 0
            
            # Frequency range matching
            centroid = features['spectral_centroid']
            freq_low, freq_high = profile['frequency_range']
            if freq_low <= centroid <= freq_high:
                score += 0.4
            else:
                distance = min(abs(centroid - freq_low), abs(centroid - freq_high))
                score += max(0, 0.4 - distance / 10000)
            
            # Harmonic content matching
            harmonic_diff = abs(features['harmonic_ratio'] - profile['harmonic_richness'])
            score += (1 - harmonic_diff) * 0.3
            
            # Tempo matching
            tempo = features['tempo']
            tempo_low, tempo_high = profile['typical_tempo']
            if tempo_low <= tempo <= tempo_high:
                score += 0.2
            
            # Instrument-specific rules
            if instrument == 'drums':
                if features['harmonic_ratio'] < 0.3:
                    score += 0.1
                if features['zero_crossing'] > 0.05:
                    score += 0.1
            
            elif instrument == 'bass':
                if features['spectral_centroid'] < 200:
                    score += 0.2
            
            elif instrument == 'flute':
                if 500 < features['spectral_centroid'] < 2000:
                    score += 0.1
                if features['harmonic_ratio'] < 0.4:
                    score += 0.1
            
            elif instrument in ['guitar', 'piano', 'violin']:
                if features['chroma_std'] > 0.08:
                    score += 0.1
            
            scores[instrument] = min(1.0, score)
        
        # Convert to sorted list
        sorted_scores = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        predictions = []
        
        for instrument, confidence in sorted_scores:
            if confidence > 0.15:  # Only include above 15% confidence
                predictions.append({
                    'instrument': instrument,
                    'confidence': confidence
                })
        
        return predictions[:5]  # Return top 5 instruments

# ==================== PURE INSTRUMENT DETECTOR ====================
class PureInstrumentDetector:
    def __init__(self):
        self.analyzer = SimpleAudioAnalyzer()
    
    def detect_instruments(self, file_path):
        """Main detection function"""
        print("🎵 PURE INSTRUMENT DETECTION")
        print("=" * 50)
        
        if not os.path.exists(file_path):
            print(f"❌ File not found: {file_path}")
            return None
        
        # Get file info
        file_size = os.path.getsize(file_path) / (1024 * 1024)
        print(f"📁 File: {os.path.basename(file_path)}")
        print(f"📊 Size: {file_size:.2f} MB")
        print("⏳ Analyzing...")
        
        # Analyze audio
        result = self.analyzer.analyze_audio_file(file_path)
        
        if not result:
            return None
        
        return result
    
    def print_detection_results(self, result):
        """Print detection results"""
        if not result:
            return
        
        print("\n" + "=" * 50)
        print("🎵 INSTRUMENT DETECTION RESULTS")
        print("=" * 50)
        print(f"📁 File: {os.path.basename(result['file_path'])}")
        print(f"⏱️  Duration: {result['duration']:.1f} seconds")
        print("-" * 50)
        
        if result['instruments']:
            print("🎼 DETECTED INSTRUMENTS:")
            print()
            
            for i, inst in enumerate(result['instruments'], 1):
                confidence = inst['confidence']
                
                # Visual confidence indicator
                if confidence > 0.7:
                    indicator = "🟢 HIGH"
                    bars = "██████"
                elif confidence > 0.4:
                    indicator = "🟡 MEDIUM"
                    bars = "████"
                else:
                    indicator = "🔴 LOW" 
                    bars = "██"
                
                print(f"{i}. {inst['instrument']:15} {confidence:.1%}")
                print(f"   {bars} {indicator}")
                print()
        else:
            print("🔍 No clear instruments detected")
            print("💡 The audio might be too complex or contain rare instruments")
        
        # Show audio features
        print("📊 AUDIO CHARACTERISTICS:")
        features = result['audio_features']
        print(f"   • Tempo: {features['tempo']:.0f} BPM")
        print(f"   • Spectral Centroid: {features['spectral_centroid']:.0f} Hz")
        print(f"   • Harmonic Content: {features['harmonic_ratio']:.1%}")
        
        print("=" * 50)

# ==================== BATCH PROCESSING ====================
class BatchProcessor:
    def __init__(self):
        self.detector = PureInstrumentDetector()
    
    def process_folder(self, folder_path):
        """Process all audio files in a folder"""
        if not os.path.exists(folder_path):
            print(f"❌ Folder not found: {folder_path}")
            return
        
        # Find audio files
        audio_extensions = {'.mp3', '.wav', '.flac', '.m4a', '.aac'}
        audio_files = []
        
        for file in os.listdir(folder_path):
            if any(file.lower().endswith(ext) for ext in audio_extensions):
                audio_files.append(os.path.join(folder_path, file))
        
        if not audio_files:
            print("❌ No audio files found in folder")
            return
        
        print(f"🎵 Found {len(audio_files)} audio files")
        print("=" * 50)
        
        for audio_file in audio_files:
            print(f"\n▶ Processing: {os.path.basename(audio_file)}")
            result = self.detector.detect_instruments(audio_file)
            if result:
                # Show quick results for batch processing
                if result['instruments']:
                    instruments_str = ", ".join([
                        f"{inst['instrument']}({inst['confidence']:.0%})" 
                        for inst in result['instruments'][:3]
                    ])
                    print(f"   🎹 {instruments_str}")
                else:
                    print("   🔍 No instruments detected")
    
    def quick_analysis(self, file_path):
        """Quick analysis with minimal output"""
        result = self.detector.detect_instruments(file_path)
        if result and result['instruments']:
            print(f"\n🎯 QUICK RESULTS: {os.path.basename(file_path)}")
            print("-" * 40)
            for inst in result['instruments'][:3]:
                level = "HIGH" if inst['confidence'] > 0.6 else "MEDIUM" if inst['confidence'] > 0.3 else "LOW"
                print(f"• {inst['instrument']:12} {inst['confidence']:.1%} ({level})")
            print("-" * 40)
        return result

# ==================== MAIN APPLICATION ====================
def main():
    """Main interactive application"""
    print("🎵 PURE MUSIC INSTRUMENT DETECTOR")
    print("=" * 50)
    print("No training required! No scipy dependencies!")
    print("Upload any song and detect instruments instantly.")
    print("=" * 50)
    
    detector = PureInstrumentDetector()
    batch_processor = BatchProcessor()
    
    while True:
        print("\n🎹 MAIN MENU:")
        print("1. Analyze single song")
        print("2. Analyze folder of songs") 
        print("3. Quick analysis")
        print("4. Exit")
        
        choice = input("\nEnter your choice (1-4): ").strip()
        
        if choice == "1":
            file_path = input("Enter path to audio file: ").strip()
            if os.path.exists(file_path):
                result = detector.detect_instruments(file_path)
                detector.print_detection_results(result)
            else:
                print("❌ File not found!")
        
        elif choice == "2":
            folder_path = input("Enter path to folder: ").strip()
            if os.path.exists(folder_path):
                batch_processor.process_folder(folder_path)
            else:
                print("❌ Folder not found!")
        
        elif choice == "3":
            file_path = input("Enter path to audio file: ").strip()
            if os.path.exists(file_path):
                batch_processor.quick_analysis(file_path)
            else:
                print("❌ File not found!")
        
        elif choice == "4":
            print("👋 Thank you for using Pure Instrument Detector!")
            break
        
        else:
            print("❌ Invalid choice. Please enter 1-4.")

# ==================== DIRECT USAGE ====================
def analyze_song(file_path):
    """Direct function to analyze any song"""
    detector = PureInstrumentDetector()
    result = detector.detect_instruments(file_path)
    detector.print_detection_results(result)
    return result

# ==================== QUICK START ====================
def quick_start():
    """Quick start for immediate use"""
    print("🎵 PURE INSTRUMENT DETECTION - QUICK START")
    print("=" * 50)
    
    # Test files to try
    test_files = [
        r"C:\Users\Dhanushkumar\OneDrive\Desktop\ALL\MUSICAL INSTRUMENT DETECTION\Darshana Hridayam 128 Kbps.mp3"
    ]
    
    # Find first existing file
    test_file = None
    for file_path in test_files:
        if os.path.exists(file_path):
            test_file = file_path
            break
    
    if test_file:
        print(f"🎵 Testing with: {os.path.basename(test_file)}")
        print("⏳ Analyzing...")
        print("-" * 50)
        
        analyze_song(test_file)
    else:
        print("❌ No test files found.")
        print("\n💡 To analyze your own file:")
        print("   analyze_song('path/to/your/song.mp3')")
        print("\n📁 Supported formats: MP3, WAV, FLAC, M4A, AAC")

if __name__ == "__main__":
    # Run quick start by default
    quick_start()
    
    # Uncomment to run full interactive app:
    # main()
