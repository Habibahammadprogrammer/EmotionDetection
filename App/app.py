import flet as ft
from keras.saving import load_model
import numpy as np

import librosa
import numpy as np
import sounddevice as sd
from scipy.io.wavfile import write
TARGET_SR = 22050  
MAX_LENGTH = 65303 
HOP_LENGTH = 512
def record_audio(duration=3, sample_rate=22050, filename="audio/temp.wav"):
    import os
    os.makedirs("audio", exist_ok=True)

    print("Recording...")
    audio = sd.rec(int(duration * sample_rate), samplerate=sample_rate, channels=1)
    sd.wait()
    write(filename, sample_rate, audio)
    print("Recording finished.")
    return filename
def extract_features_for_prediction(file_path, sr=22050):
    y, sr = librosa.load(file_path, sr=sr)

    if len(y) < MAX_LENGTH:
        padded_data = librosa.util.pad_center(y, size=MAX_LENGTH)
    elif len(y) > MAX_LENGTH:
        padded_data = y[:MAX_LENGTH]
    else:
        padded_data = y

    if sr != TARGET_SR:
        padded_data = librosa.resample(y=padded_data, orig_sr=sr, target_sr=TARGET_SR)
        sr = TARGET_SR


    mfccs = librosa.feature.mfcc(y=padded_data, sr=sr, n_mfcc=40)
    chroma = librosa.feature.chroma_stft(y=padded_data, sr=sr)
    rms = librosa.feature.rms(y=padded_data)
    zcr = librosa.feature.zero_crossing_rate(y=padded_data)


    F0, _, _ = librosa.pyin(
        y=padded_data,
        sr=sr,
        fmin=librosa.note_to_hz('C2'),
        fmax=librosa.note_to_hz('C7'),
        hop_length=HOP_LENGTH
    )
    pitch = np.nan_to_num(F0)


    rms_reshaped = rms.reshape(1, -1)
    zcr_reshaped = zcr.reshape(1, -1)
    pitch_reshaped = pitch.reshape(1, -1)


    stacked_features = np.vstack([
        mfccs,
        chroma,
        rms_reshaped,
        zcr_reshaped,
        pitch_reshaped
    ])

    stacked_features_transposed = stacked_features.T


    final_input = np.expand_dims(stacked_features_transposed, axis=0)

    return final_input



EMOTIONS = ["angry", "disgust", "fear", "happy", "neutral", "sad", "surprise"]

model = load_model("model/emotion_detection.h5", safe_mode=False)


def main(page: ft.Page):
    page.title = "Speech Emotion Detector"
    page.window_width = 500
    page.window_height = 700
    page.bgcolor = "#1e1e2f"
    page.padding = 30

    title = ft.Text(
        "🎤 Speech Emotion Detector",
        size=28,
        weight=ft.FontWeight.BOLD,
        color="white",
    )

    status = ft.Text(
        "Press the button to begin",
        size=20,
        weight=ft.FontWeight.W_500,
        color="#cfcfe8"
    )

    result_card = ft.Container(
        content=ft.Text(
            "No emotion detected yet",
            size=22,
            weight=ft.FontWeight.W_600,
            color="white",
            text_align=ft.TextAlign.CENTER,
        ),
        bgcolor="#2d2d44",
        border_radius=20,
        padding=30,
        width=400,
        alignment=ft.alignment.center,
    )


    result_text = result_card.content

    def record_click(e):
   
        status.value = "Recording…"
        page.update()

        filepath = record_audio()

        # Extract features
        status.value = "Extracting features…"
        page.update()

        features = extract_features_for_prediction(filepath,sr=22050)

        # Predict
        status.value = "Predicting emotion…"
        page.update()

        prediction = model.predict(features)
        emotion = EMOTIONS[np.argmax(prediction)]

        # Display result
        result_text.value = f"Detected Emotion:\n{emotion.upper()}"
        status.value = "Done!"
        page.update()

    record_button = ft.ElevatedButton(
        "🎙️  Record",
        bgcolor="#6c63ff",
        color="white",
        height=60,
        width=200,
        style=ft.ButtonStyle(
            shape=ft.RoundedRectangleBorder(radius=15),
        ),
        on_click=record_click,
    )

    page.add(
        ft.Column(
            [
                title,
                ft.Divider(opacity=0),
                status,
                ft.Divider(opacity=0),
                result_card,
                ft.Divider(opacity=0),
                record_button,
            ],
            alignment=ft.MainAxisAlignment.CENTER,
            horizontal_alignment=ft.CrossAxisAlignment.CENTER,
            spacing=40,
        )
    )


ft.app(target=main)
