"""Wav2Lip API service — takes video + audio, returns lip-synced video."""
import base64
import os
import subprocess
import tempfile
import uuid
from pathlib import Path

from flask import Flask, request, jsonify, send_file

app = Flask(__name__)
UPLOAD_DIR = Path("/tmp/wav2lip_jobs")
UPLOAD_DIR.mkdir(exist_ok=True)

WAV2LIP_DIR = Path("/app/Wav2Lip")
CHECKPOINT = WAV2LIP_DIR / "checkpoints" / "wav2lip_gan.pth"


@app.route("/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "checkpoint_exists": CHECKPOINT.exists(),
        "checkpoint_size": CHECKPOINT.stat().st_size if CHECKPOINT.exists() else 0,
    })


@app.route("/lipsync", methods=["POST"])
def lipsync():
    job_id = str(uuid.uuid4())[:8]
    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=True)

    video_path = job_dir / "input_video.mp4"
    audio_path = job_dir / "input_audio.wav"
    output_path = job_dir / "output.mp4"

    data = request.json or {}

    if "video_base64" in data and "audio_base64" in data:
        video_path.write_bytes(base64.b64decode(data["video_base64"]))
        audio_path.write_bytes(base64.b64decode(data["audio_base64"]))
    elif "video" in request.files and "audio" in request.files:
        request.files["video"].save(str(video_path))
        request.files["audio"].save(str(audio_path))
    else:
        return jsonify({"error": "Send video+audio as files or base64"}), 400

    pad = data.get("pad", "0 10 0 0")

    cmd = [
        "python3", str(WAV2LIP_DIR / "inference.py"),
        "--checkpoint_path", str(CHECKPOINT),
        "--face", str(video_path),
        "--audio", str(audio_path),
        "--outfile", str(output_path),
        "--pads", *pad.split(),
        "--resize_factor", "1",
        "--nosmooth",
    ]

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, timeout=300, cwd=str(WAV2LIP_DIR)
        )
        if result.returncode != 0:
            return jsonify({
                "error": "Wav2Lip failed",
                "stderr": result.stderr[-1000:],
                "stdout": result.stdout[-500:],
            }), 500

        if not output_path.exists():
            return jsonify({"error": "No output file produced"}), 500

        if data.get("return_base64"):
            b64 = base64.b64encode(output_path.read_bytes()).decode()
            return jsonify({"video_base64": b64, "job_id": job_id})

        return send_file(str(output_path), mimetype="video/mp4", as_attachment=True,
                         download_name=f"lipsync_{job_id}.mp4")

    except subprocess.TimeoutExpired:
        return jsonify({"error": "Processing timed out (5 min limit)"}), 504
    finally:
        for f in [video_path, audio_path]:
            f.unlink(missing_ok=True)


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 10000))
    app.run(host="0.0.0.0", port=port)
