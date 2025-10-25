import json 
import pyaudio
from vosk import Model, KaldiRecognizer
import torch 
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
import numpy as np
import time


MODEL_PATH = "models/vosk-model-small-en-us-0.15"
FRAME_RATE = 16000  # Standard sample rate for speech recognition
CHANNELS = 1
CHUNK_SIZE = 4000  # Adjusted for 16kHz sample rate

# Silence detection parameters
SILENCE_THRESHOLD = 500  # RMS threshold for silence detection (adjust based on your microphone)
SILENCE_DURATION = 5.0  # Duration of silence in seconds before stopping recording (default: 2 seconds)
SAMPLE_WIDTH = 2  # 16-bit audio (2 bytes per sample)


def calculate_rms(audio_data):
    """Calculate Root Mean Square (RMS) of audio data for silence detection."""
    # Convert bytes to numpy array
    audio_array = np.frombuffer(audio_data, dtype=np.int16)
    # Calculate RMS
    rms = np.sqrt(np.mean(audio_array**2))
    return rms


def is_silence(audio_data, threshold=SILENCE_THRESHOLD):
    """Check if audio data represents silence based on RMS threshold."""
    rms = calculate_rms(audio_data)
    return rms < threshold


def calibrate_silence_threshold(duration=5):
    """Calibrate silence threshold by measuring background noise."""
    print(f"Calibrating silence threshold for {duration} seconds...")
    print("Please stay quiet during calibration.")
    
    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=CHANNELS, rate=FRAME_RATE, input=True, frames_per_buffer=CHUNK_SIZE)
    
    rms_values = []
    start_time = time.time()
    
    while time.time() - start_time < duration:
        data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
        rms = calculate_rms(data)
        rms_values.append(rms)
        print(f"RMS: {rms:.2f}", end='\r')
    
    stream.stop_stream()
    stream.close()
    p.terminate()

    avg_rms = np.mean(rms_values)
    max_rms = np.max(rms_values)
    recommended_threshold = avg_rms + (max_rms - avg_rms) * 0.5
    
    print(f"\nCalibration complete!")
    print(f"Average RMS: {avg_rms:.2f}")
    print(f"Maximum RMS: {max_rms:.2f}")
    print(f"Recommended threshold: {recommended_threshold:.2f}")
    print(f"Current threshold: {SILENCE_THRESHOLD}")
    
    return recommended_threshold



def transcribe_audio(silence_threshold=SILENCE_THRESHOLD, silence_duration=SILENCE_DURATION, calibrate=False, keywords=None):
    """
    Continuous transcription with keyword detection and silence detection loop.

    Flow:
    1. Listen for keyword
    2. Once keyword detected, start transcribing everything
    3. When silence detected, stop transcribing and go back to step 1
    4. Repeat forever (until Ctrl+C)

    Args:
        silence_threshold: RMS threshold for silence detection
        silence_duration: Duration of silence (seconds) before stopping
        calibrate: If True, calibrate silence threshold before recording
        keywords: List of keywords to trigger transcription (default: ['jarvis', 'alexa', 'reuter'])
    """
    if keywords is None:
        keywords = ['jarvis', 'alexa', 'reuter']

    # Calibrate if requested
    if calibrate:
        recommended = calibrate_silence_threshold()
        response = input(f"Use recommended threshold {recommended:.2f}? (y/n): ")
        if response.lower() == 'y':
            silence_threshold = recommended
            print(f"Using threshold: {silence_threshold:.2f}")

    try:
        print('Loading model...')
        model = Model(MODEL_PATH)
        recognizer = KaldiRecognizer(model, FRAME_RATE)
        print('Model loaded successfully!')
    except Exception as e:
        print('Error loading model: ', e)
        exit()

    p = pyaudio.PyAudio()
    stream = p.open(format=pyaudio.paInt16, channels=CHANNELS, rate=FRAME_RATE, input=True, frames_per_buffer=CHUNK_SIZE)

    print(f"\n{'='*60}")
    print(f"Continuous Speech Recognition Active")
    print(f"Keywords: {', '.join(keywords)}")
    print(f"Silence threshold: {silence_threshold:.2f} | Silence duration: {silence_duration}s")
    print(f"Press Ctrl+C to stop")
    print(f"{'='*60}\n")

    try:
        while True:  # Main loop - runs forever
            # STATE 1: Listening for keyword
            print("\n[WAITING FOR KEYWORD] Say one of the keywords to start transcription...")

            keyword_detected = False
            while not keyword_detected:
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)
                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get('text', '')
                    if text and text.lower() in keywords:
                        keyword_detected = True
                        print(f'\n✓ Keyword detected: "{text}"')
                        print('[TRANSCRIBING] Listening... (will stop after silence)\n')

            # STATE 2: Transcribing with silence detection
            silence_start_time = None
            transcription_active = True
            user_has_spoken = False  # Track if user has said anything yet

            while transcription_active:
                data = stream.read(CHUNK_SIZE, exception_on_overflow=False)

                # Process speech first to detect if user is speaking
                speech_detected_this_chunk = False

                if recognizer.AcceptWaveform(data):
                    result = json.loads(recognizer.Result())
                    text = result.get('text', '')
                    if text:
                        print(f'You said: {text}')
                        user_has_spoken = True
                        speech_detected_this_chunk = True
                else:
                    partial = json.loads(recognizer.PartialResult())
                    partial_text = partial.get('partial', '')
                    if partial_text:
                        print(f'Hearing: {partial_text}', end='\r')
                        speech_detected_this_chunk = True

                # Only check for silence AFTER user has spoken at least once
                if user_has_spoken:
                    if is_silence(data, threshold=silence_threshold) and not speech_detected_this_chunk:
                        if silence_start_time is None:
                            silence_start_time = time.time()
                        elif time.time() - silence_start_time > silence_duration:
                            print(f'\n\n[SILENCE DETECTED] No speech for {silence_duration}s - returning to keyword detection')
                            transcription_active = False
                            break
                    else:
                        # Speech detected, reset silence timer
                        silence_start_time = None

            # Loop continues - goes back to keyword detection

    except KeyboardInterrupt:
        print('\n\n[STOPPED] Interrupted by user')
    finally:
        # Clean up
        stream.stop_stream()
        stream.close()
        p.terminate()
        print('Audio stream closed. Goodbye!')

    return None

