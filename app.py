"""
AI Image & Video Forensics Validation Agent
=============================================
A Flask web app that analyzes uploaded images and YouTube videos using the
Anthropic Claude Vision API to classify them as: AI-Generated, Real, Screenshot,
or Edited.
"""

import base64
import glob
import json
import logging
import os
import re
import shutil
import subprocess
import tempfile
import uuid

from dotenv import load_dotenv
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from werkzeug.utils import secure_filename
from PIL import Image

load_dotenv()

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY", "")
AI_MODEL_NAME = os.getenv("AI_MODEL_NAME", "claude-sonnet-4-6-20250514")
MAX_TOKENS = int(os.getenv("MAX_TOKENS", "1000"))
MAX_FILE_SIZE = 10 * 1024 * 1024  # 10 MB

app = Flask(__name__)
app.secret_key = os.urandom(24)

UPLOAD_FOLDER = os.path.join(os.path.dirname(os.path.abspath(__file__)), "uploads")
ALLOWED_EXTENSIONS = {"jpg", "jpeg", "png", "webp"}

app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER
app.config["MAX_CONTENT_LENGTH"] = MAX_FILE_SIZE

os.makedirs(UPLOAD_FOLDER, exist_ok=True)

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
logger = logging.getLogger("ai_forensics")

# ---------------------------------------------------------------------------
# Forensic analysis prompt (sent to Claude Vision)
# ---------------------------------------------------------------------------

FORENSIC_PROMPT = """You are an AI Image Forensics Validation Agent.
Your responsibility is to analyze the uploaded image and classify it strictly into one of the following categories:
- AI-Generated Image
- Real Camera Photograph
- Screenshot
- Digitally Edited / Manipulated Image

You must follow a strict forensic analysis workflow.

FORENSIC ANALYSIS STEPS:

1. Structural Artifact Inspection
   - Detect distorted anatomy (hands, fingers, eyes, teeth, ears)
   - Identify unnatural symmetry
   - Look for melted or inconsistent background geometry
   - Detect warped text or malformed typography

2. Texture & Surface Analysis
   - Identify overly smooth skin or surfaces
   - Detect diffusion-style blending
   - Look for GAN artifacts
   - Inspect edges for artificial sharpening

3. Lighting & Shadow Consistency
   - Validate direction of light sources
   - Check shadow alignment
   - Detect impossible reflections

4. Noise & Compression Reasoning
   - Determine if natural camera sensor noise exists
   - Identify artificial noise suppression
   - Detect synthetic detail patterns

5. Screenshot Detection
   - Check for UI components
   - App status bars
   - Window borders
   - Pixel-perfect screen rendering

6. Editing Detection
   - Identify cut-paste artifacts
   - Background blur inconsistencies
   - Clone stamp patterns

STRICT OUTPUT FORMAT (RETURN JSON ONLY — NO EXTRA TEXT):
{
  "classification": "AI-Generated | Real Photograph | Screenshot | Edited",
  "confidence_score": 0-100,
  "ai_probability": 0-100,
  "real_probability": 0-100,
  "screenshot_probability": 0-100,
  "edited_probability": 0-100,
  "forensic_flags": [
    "List specific technical artifacts detected"
  ],
  "summary": "Short technical explanation (2-3 lines max)"
}

MANDATORY RULES:
- Never say uncertain or vague statements.
- Always return probability distribution totaling approximately 100.
- If clear AI diffusion artifacts exist -> AI probability > 75.
- If visible UI elements exist -> Screenshot probability > 80.
- If natural camera noise + consistent lighting -> Real probability > 70.
- Be analytical and technical, not conversational.
- Return ONLY the JSON object, no markdown fences, no extra text."""

# ---------------------------------------------------------------------------
# Video forensic prompt (sent to Claude Vision with multiple frames)
# ---------------------------------------------------------------------------

VIDEO_FORENSIC_PROMPT = """You are an AI Video Forensics Validation Agent.
You are analyzing multiple frames extracted from a YouTube video.
Your responsibility is to determine whether this video is:
- AI-Generated Video (created by AI tools like Sora, Runway, Pika, etc.)
- Real Camera Video (recorded with an actual camera)

FORENSIC ANALYSIS STEPS:

1. Temporal Consistency (across frames)
   - Check if objects/people maintain consistent proportions across frames
   - Look for morphing artifacts between frames
   - Detect unnatural motion patterns
   - Identify flickering or inconsistent details

2. Structural Artifact Inspection
   - Detect distorted anatomy (hands, fingers, eyes, teeth, ears)
   - Identify unnatural symmetry
   - Look for melted or inconsistent background geometry
   - Detect warped text or malformed typography

3. Texture & Surface Analysis
   - Identify overly smooth skin or surfaces
   - Detect diffusion-style blending or dreamy quality
   - Look for AI-specific artifacts (watercolor effect, plastic skin)
   - Inspect edges for artificial sharpening

4. Lighting & Shadow Consistency
   - Validate direction of light sources across frames
   - Check shadow alignment and consistency
   - Detect impossible reflections

5. Noise & Compression Reasoning
   - Determine if natural camera sensor noise exists
   - Identify artificial noise suppression
   - Detect synthetic detail patterns
   - Check for unusual compression artifacts

STRICT OUTPUT FORMAT (RETURN JSON ONLY — NO EXTRA TEXT):
{
  "classification": "AI-Generated Video | Real Video",
  "confidence_score": 0-100,
  "ai_probability": 0-100,
  "real_probability": 0-100,
  "forensic_flags": [
    "List specific technical artifacts detected across frames"
  ],
  "temporal_analysis": "Brief note on cross-frame consistency",
  "summary": "Short technical explanation (2-3 lines max)"
}

MANDATORY RULES:
- Never say uncertain or vague statements.
- ai_probability + real_probability must total exactly 100.
- If clear AI generation artifacts exist -> AI probability > 75.
- If natural camera noise + consistent lighting + natural motion -> Real probability > 70.
- Be analytical and technical, not conversational.
- Return ONLY the JSON object, no markdown fences, no extra text."""

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def allowed_file(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def image_to_base64(filepath: str) -> tuple[str, str]:
    """Read image file and return (base64_data, media_type)."""
    ext = filepath.rsplit(".", 1)[-1].lower()
    media_type_map = {
        "jpg": "image/jpeg",
        "jpeg": "image/jpeg",
        "png": "image/png",
        "webp": "image/webp",
    }
    media_type = media_type_map.get(ext, "image/jpeg")

    with open(filepath, "rb") as f:
        data = base64.standard_b64encode(f.read()).decode("utf-8")
    return data, media_type


def parse_forensic_response(text: str) -> dict:
    """Parse the JSON response from Claude, handling potential markdown fences."""
    # Strip markdown code fences if present
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    result = json.loads(cleaned)

    # Validate and normalize required fields
    valid_classifications = {"AI-Generated", "Real Photograph", "Screenshot", "Edited"}
    if result.get("classification") not in valid_classifications:
        # Try to match partial
        raw_class = result.get("classification", "")
        for vc in valid_classifications:
            if vc.lower() in raw_class.lower():
                result["classification"] = vc
                break
        else:
            result["classification"] = "Real Photograph"

    # Ensure numeric fields
    for key in ["confidence_score", "ai_probability", "real_probability",
                "screenshot_probability", "edited_probability"]:
        val = result.get(key, 0)
        if isinstance(val, str):
            val = int(re.sub(r"[^\d]", "", val) or "0")
        result[key] = max(0, min(100, int(val)))

    # Ensure list fields
    if not isinstance(result.get("forensic_flags"), list):
        result["forensic_flags"] = []
    if not isinstance(result.get("summary"), str):
        result["summary"] = "Analysis complete."

    return result


# ---------------------------------------------------------------------------
# YouTube helpers
# ---------------------------------------------------------------------------


def validate_youtube_url(url: str) -> bool:
    """Check if the URL looks like a valid YouTube link."""
    patterns = [
        r'(https?://)?(www\.)?youtube\.com/watch\?v=[\w-]+',
        r'(https?://)?(www\.)?youtu\.be/[\w-]+',
        r'(https?://)?(www\.)?youtube\.com/shorts/[\w-]+',
    ]
    return any(re.match(p, url.strip()) for p in patterns)


def download_youtube_video(url: str, output_dir: str) -> str:
    """Download a YouTube video using yt-dlp. Returns path to downloaded file."""
    import yt_dlp

    output_template = os.path.join(output_dir, "video.%(ext)s")
    ydl_opts = {
        'format': 'worst[ext=mp4]/worst',  # small file for faster download
        'outtmpl': output_template,
        'noplaylist': True,
        'quiet': True,
        'no_warnings': True,
        'socket_timeout': 30,
        'max_filesize': 100 * 1024 * 1024,  # 100 MB limit
    }

    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url, download=True)
        # find the downloaded file
        downloaded = ydl.prepare_filename(info)
        if not os.path.exists(downloaded):
            # try common extension
            for ext in ['mp4', 'webm', 'mkv']:
                candidate = os.path.join(output_dir, f"video.{ext}")
                if os.path.exists(candidate):
                    return candidate
            raise FileNotFoundError("Downloaded video file not found.")
        return downloaded


def extract_frames(video_path: str, output_dir: str, num_frames: int = 6) -> list[str]:
    """Extract evenly-spaced frames from a video file using ffmpeg or Pillow."""
    frames_dir = os.path.join(output_dir, "frames")
    os.makedirs(frames_dir, exist_ok=True)

    # Try ffmpeg first (more reliable for video)
    ffmpeg_cmd = shutil.which("ffmpeg")
    if ffmpeg_cmd:
        # Get video duration
        probe_cmd = [
            ffmpeg_cmd, "-i", video_path,
            "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
        ]
        # Use ffprobe if available, otherwise estimate
        ffprobe_cmd = shutil.which("ffprobe")
        duration = 10.0  # default fallback
        if ffprobe_cmd:
            try:
                result = subprocess.run(
                    [ffprobe_cmd, "-i", video_path, "-v", "error",
                     "-show_entries", "format=duration",
                     "-of", "default=noprint_wrappers=1:nokey=1"],
                    capture_output=True, text=True, timeout=15,
                )
                duration = float(result.stdout.strip())
            except Exception:
                pass

        # Extract frames at evenly-spaced timestamps
        frame_paths = []
        for i in range(num_frames):
            timestamp = (duration / (num_frames + 1)) * (i + 1)
            frame_path = os.path.join(frames_dir, f"frame_{i:03d}.jpg")
            try:
                subprocess.run(
                    [ffmpeg_cmd, "-y", "-ss", str(timestamp),
                     "-i", video_path, "-frames:v", "1",
                     "-q:v", "2", frame_path],
                    capture_output=True, timeout=15,
                )
                if os.path.exists(frame_path) and os.path.getsize(frame_path) > 0:
                    frame_paths.append(frame_path)
            except Exception as e:
                logger.warning("ffmpeg frame extraction failed for frame %d: %s", i, e)
        if frame_paths:
            return frame_paths

    # Fallback: use yt-dlp's built-in frame extraction or PIL with limited support
    # Try extracting using imageio if available
    try:
        import imageio.v3 as iio
        frames_data = iio.imread(video_path, plugin="pyav")
        total_frames = len(frames_data)
        step = max(1, total_frames // num_frames)
        frame_paths = []
        for i in range(0, min(total_frames, num_frames * step), step):
            if len(frame_paths) >= num_frames:
                break
            frame_path = os.path.join(frames_dir, f"frame_{len(frame_paths):03d}.jpg")
            img = Image.fromarray(frames_data[i])
            img.save(frame_path, "JPEG", quality=85)
            frame_paths.append(frame_path)
        return frame_paths
    except ImportError:
        pass

    # Last resort: use yt-dlp to extract frames as thumbnails
    # If nothing works, just take a screenshot at 0 seconds
    if ffmpeg_cmd:
        frame_path = os.path.join(frames_dir, "frame_000.jpg")
        subprocess.run(
            [ffmpeg_cmd, "-y", "-i", video_path, "-frames:v", "1",
             "-q:v", "2", frame_path],
            capture_output=True, timeout=15,
        )
        if os.path.exists(frame_path):
            return [frame_path]

    raise RuntimeError(
        "Could not extract frames. Please install ffmpeg: "
        "https://ffmpeg.org/download.html"
    )


def parse_video_forensic_response(text: str) -> dict:
    """Parse the JSON response from Claude for video analysis."""
    cleaned = text.strip()
    cleaned = re.sub(r"^```(?:json)?\s*", "", cleaned)
    cleaned = re.sub(r"\s*```$", "", cleaned)
    cleaned = cleaned.strip()

    result = json.loads(cleaned)

    valid_classifications = {"AI-Generated Video", "Real Video"}
    if result.get("classification") not in valid_classifications:
        raw_class = result.get("classification", "")
        for vc in valid_classifications:
            if vc.lower() in raw_class.lower():
                result["classification"] = vc
                break
        else:
            result["classification"] = "Real Video"

    for key in ["confidence_score", "ai_probability", "real_probability"]:
        val = result.get(key, 0)
        if isinstance(val, str):
            val = int(re.sub(r"[^\d]", "", val) or "0")
        result[key] = max(0, min(100, int(val)))

    if not isinstance(result.get("forensic_flags"), list):
        result["forensic_flags"] = []
    if not isinstance(result.get("summary"), str):
        result["summary"] = "Analysis complete."
    if not isinstance(result.get("temporal_analysis"), str):
        result["temporal_analysis"] = ""

    return result


# ---------------------------------------------------------------------------
# Claude Vision API call — Image
# ---------------------------------------------------------------------------


def analyze_image(filepath: str) -> dict:
    """Send image to Claude Vision API for forensic analysis."""
    import anthropic

    if not ANTHROPIC_API_KEY:
        raise ValueError(
            "ANTHROPIC_API_KEY is not set. Add it to your .env file."
        )

    image_data, media_type = image_to_base64(filepath)

    # Get image dimensions for display
    with Image.open(filepath) as img:
        width, height = img.size

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    logger.info("Sending image (%dx%d, %s) to Claude Vision API (%s)",
                width, height, media_type, AI_MODEL_NAME)

    message = client.messages.create(
        model=AI_MODEL_NAME,
        max_tokens=MAX_TOKENS,
        messages=[
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {
                            "type": "base64",
                            "media_type": media_type,
                            "data": image_data,
                        },
                    },
                    {
                        "type": "text",
                        "text": FORENSIC_PROMPT,
                    },
                ],
            }
        ],
    )

    response_text = message.content[0].text
    logger.debug("Claude raw response: %s", response_text)

    result = parse_forensic_response(response_text)
    result["width"] = width
    result["height"] = height

    logger.info(
        "Classification=%s  Confidence=%d  AI=%d  Real=%d  Screenshot=%d  Edited=%d",
        result["classification"],
        result["confidence_score"],
        result["ai_probability"],
        result["real_probability"],
        result["screenshot_probability"],
        result["edited_probability"],
    )

    return result


# ---------------------------------------------------------------------------
# Claude Vision API call — Video (multi-frame)
# ---------------------------------------------------------------------------


def analyze_video_frames(frame_paths: list[str]) -> dict:
    """Send multiple video frames to Claude Vision API for forensic analysis."""
    import anthropic

    if not ANTHROPIC_API_KEY:
        raise ValueError(
            "ANTHROPIC_API_KEY is not set. Add it to your .env file."
        )

    # Build content blocks: all frames + the prompt
    content_blocks = []
    for fp in frame_paths:
        data, media_type = image_to_base64(fp)
        content_blocks.append({
            "type": "image",
            "source": {
                "type": "base64",
                "media_type": media_type,
                "data": data,
            },
        })
    content_blocks.append({
        "type": "text",
        "text": VIDEO_FORENSIC_PROMPT,
    })

    client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

    logger.info("Sending %d video frames to Claude Vision API (%s)",
                len(frame_paths), AI_MODEL_NAME)

    message = client.messages.create(
        model=AI_MODEL_NAME,
        max_tokens=MAX_TOKENS,
        messages=[{"role": "user", "content": content_blocks}],
    )

    response_text = message.content[0].text
    logger.debug("Claude raw video response: %s", response_text)

    result = parse_video_forensic_response(response_text)
    result["frames_analyzed"] = len(frame_paths)

    logger.info(
        "Video: Classification=%s  Confidence=%d  AI=%d  Real=%d",
        result["classification"],
        result["confidence_score"],
        result["ai_probability"],
        result["real_probability"],
    )

    return result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------


@app.route("/", methods=["GET"])
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        flash("No file part in the request.", "error")
        return redirect(url_for("index"))

    file = request.files["file"]
    if file.filename == "":
        flash("No file selected.", "error")
        return redirect(url_for("index"))

    if not allowed_file(file.filename):
        flash(
            f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}",
            "error",
        )
        return redirect(url_for("index"))

    ext = secure_filename(file.filename).rsplit(".", 1)[-1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(filepath)

    try:
        result = analyze_image(filepath)
    except Exception as exc:
        logger.exception("Error processing image")
        flash(f"Error processing image: {exc}", "error")
        _cleanup(filepath)
        return redirect(url_for("index"))

    _cleanup(filepath)
    return render_template("index.html", result=result)


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    """JSON API endpoint — returns the strict forensic JSON format."""
    if "file" not in request.files:
        return jsonify({"error": "No file part in the request"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "No file selected"}), 400

    if not allowed_file(file.filename):
        return jsonify({"error": f"Unsupported file type. Allowed: {', '.join(ALLOWED_EXTENSIONS)}"}), 400

    ext = secure_filename(file.filename).rsplit(".", 1)[-1].lower()
    unique_name = f"{uuid.uuid4().hex}.{ext}"
    filepath = os.path.join(app.config["UPLOAD_FOLDER"], unique_name)
    file.save(filepath)

    try:
        result = analyze_image(filepath)
    except Exception as exc:
        logger.exception("Error processing image")
        _cleanup(filepath)
        return jsonify({"error": f"Error processing image: {exc}"}), 500

    _cleanup(filepath)

    return jsonify({
        "classification": result["classification"],
        "confidence_score": result["confidence_score"],
        "ai_probability": result["ai_probability"],
        "real_probability": result["real_probability"],
        "screenshot_probability": result["screenshot_probability"],
        "edited_probability": result["edited_probability"],
        "forensic_flags": result["forensic_flags"],
        "summary": result["summary"],
    })


@app.route("/analyze-video", methods=["POST"])
def analyze_video():
    """Analyze a YouTube video for AI-generated content."""
    youtube_url = request.form.get("youtube_url", "").strip()

    if not youtube_url:
        flash("Please enter a YouTube URL.", "error")
        return redirect(url_for("index"))

    if not validate_youtube_url(youtube_url):
        flash("Invalid YouTube URL. Please enter a valid YouTube video link.", "error")
        return redirect(url_for("index"))

    # Create a temporary directory for the download + frames
    tmp_dir = tempfile.mkdtemp(prefix="yt_forensics_")

    try:
        logger.info("Downloading YouTube video: %s", youtube_url)
        video_path = download_youtube_video(youtube_url, tmp_dir)
        logger.info("Video downloaded to: %s", video_path)

        logger.info("Extracting frames from video...")
        frame_paths = extract_frames(video_path, tmp_dir, num_frames=6)
        logger.info("Extracted %d frames", len(frame_paths))

        result = analyze_video_frames(frame_paths)
        result["youtube_url"] = youtube_url

    except Exception as exc:
        logger.exception("Error processing YouTube video")
        flash(f"Error processing video: {exc}", "error")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return redirect(url_for("index"))

    shutil.rmtree(tmp_dir, ignore_errors=True)
    return render_template("index.html", video_result=result)


@app.route("/api/analyze-video", methods=["POST"])
def api_analyze_video():
    """JSON API endpoint for YouTube video analysis."""
    data = request.get_json(silent=True) or {}
    youtube_url = data.get("youtube_url", "").strip()

    if not youtube_url:
        return jsonify({"error": "Missing youtube_url field"}), 400

    if not validate_youtube_url(youtube_url):
        return jsonify({"error": "Invalid YouTube URL"}), 400

    tmp_dir = tempfile.mkdtemp(prefix="yt_forensics_")

    try:
        video_path = download_youtube_video(youtube_url, tmp_dir)
        frame_paths = extract_frames(video_path, tmp_dir, num_frames=6)
        result = analyze_video_frames(frame_paths)
        result["youtube_url"] = youtube_url
    except Exception as exc:
        logger.exception("Error processing YouTube video")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        return jsonify({"error": f"Error processing video: {exc}"}), 500

    shutil.rmtree(tmp_dir, ignore_errors=True)

    return jsonify({
        "classification": result["classification"],
        "confidence_score": result["confidence_score"],
        "ai_probability": result["ai_probability"],
        "real_probability": result["real_probability"],
        "forensic_flags": result["forensic_flags"],
        "temporal_analysis": result.get("temporal_analysis", ""),
        "summary": result["summary"],
        "frames_analyzed": result["frames_analyzed"],
    })


@app.errorhandler(413)
def file_too_large(error):
    flash(
        f"File too large. Maximum allowed size is {MAX_FILE_SIZE // (1024 * 1024)} MB.",
        "error",
    )
    return redirect(url_for("index"))


def _cleanup(filepath: str):
    try:
        os.remove(filepath)
    except OSError:
        pass


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    app.run(debug=True, host="127.0.0.1", port=5000)
