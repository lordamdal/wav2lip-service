FROM python:3.10-slim

RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg git libgl1 libglib2.0-0 wget && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Clone Wav2Lip
RUN git clone https://github.com/Rudrabha/Wav2Lip.git

# Install Python deps
RUN pip install --no-cache-dir \
    flask gunicorn \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu \
    opencv-python-headless numpy librosa scipy \
    face-alignment

# Download pretrained model
RUN mkdir -p Wav2Lip/checkpoints && \
    wget -q "https://github.com/Rudrabha/Wav2Lip/releases/download/v1.0/wav2lip_gan.pth" \
    -O Wav2Lip/checkpoints/wav2lip_gan.pth || \
    wget -q "https://iiitaphyd-my.sharepoint.com/:u:/g/personal/radrabha_m_research_iiit_ac_in/Eb3LEzbfuKlJiR600lQWRxgBIY27JZg80f7V9TE8kK0FXA?download=1" \
    -O Wav2Lip/checkpoints/wav2lip_gan.pth

# Download face detection model
RUN mkdir -p Wav2Lip/face_detection/detection/sfd && \
    wget -q "https://www.adrianbulat.com/downloads/python-fan/s3fd-619a316812.pth" \
    -O Wav2Lip/face_detection/detection/sfd/s3fd.pth

COPY app.py .

EXPOSE 10000

CMD ["gunicorn", "app:app", "--bind", "0.0.0.0:10000", "--timeout", "600", "--workers", "1"]
