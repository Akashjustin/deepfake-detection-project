import librosa

def extract_audio_features(audio_file):
    y, sr = librosa.load(audio_file)

    mfcc = librosa.feature.mfcc(y=y, sr=sr)

    return mfcc