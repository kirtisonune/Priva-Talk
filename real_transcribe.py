from faster_whisper import WhisperModel
import time

print("Loading Faster-Whisper AI Model...")
model = WhisperModel("base", device="cpu", compute_type="int8")

audio_file = "sample.wav"

print(f"Starting real transcription for {audio_file}...\n")
start_time = time.time()

segments, info = model.transcribe(audio_file, beam_size=5)

print(f"Detected language: {info.language} with probability {info.language_probability:.2f}\n")

for segment in segments:
    print(f"[{segment.start:.2f}s -> {segment.end:.2f}s] {segment.text}")

end_time = time.time()
print(f"\nFinished in {end_time - start_time:.2f} seconds.")
