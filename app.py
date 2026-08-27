import os
import uuid
import shutil
import threading
import time
from flask import Flask, render_template, request, jsonify, send_from_directory, url_for
from werkzeug.utils import secure_filename
from predictor import AnomalyPredictor


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, "uploads")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
ALLOWED_EXTENSIONS = {"mp4", "avi", "mov", "mkv", "webm"}
MAX_CONTENT_LENGTH = 2 * 1024 * 1024 * 1024

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(RESULTS_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH
app.config["UPLOAD_DIR"] = UPLOAD_DIR
app.config["RESULTS_DIR"] = RESULTS_DIR


jobs = {}
jobs_lock = threading.Lock()
predictor_instance = None
predictor_lock = threading.Lock()


def get_predictor():
    global predictor_instance
    if predictor_instance is None:
        with predictor_lock:
            if predictor_instance is None:
                predictor_instance = AnomalyPredictor()
    return predictor_instance


def allowed_file(filename):
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXTENSIONS


def progress_cb(job_id):
    def _cb(percent, message):
        with jobs_lock:
            if job_id in jobs:
                jobs[job_id]["progress"] = max(0, min(100, percent))
                jobs[job_id]["message"] = message
                jobs[job_id]["updated_at"] = time.time()
    return _cb


def run_prediction(job_id, video_path, video_name):
    out_frames_dir = os.path.join(RESULTS_DIR, job_id, "anomalous_frames")
    predictor = get_predictor()
    cb = progress_cb(job_id)

    try:
        with jobs_lock:
            jobs[job_id]["status"] = "loading"
            jobs[job_id]["message"] = "Loading ML models (first run may take a minute)..."
            jobs[job_id]["updated_at"] = time.time()

        if not predictor.loaded:
            predictor.load_models(progress_callback=cb)

        with jobs_lock:
            jobs[job_id]["status"] = "processing"
            jobs[job_id]["message"] = "Processing video frames..."
            jobs[job_id]["updated_at"] = time.time()

        result = predictor.predict_video(
            video_path,
            out_frames_dir=out_frames_dir,
            progress_callback=cb,
        )

        with jobs_lock:
            jobs[job_id]["status"] = "done"
            jobs[job_id]["progress"] = 100
            jobs[job_id]["message"] = "Prediction complete"
            jobs[job_id]["result"] = result
            jobs[job_id]["video_name"] = video_name
            jobs[job_id]["updated_at"] = time.time()

    except Exception as e:
        import traceback
        traceback.print_exc()
        with jobs_lock:
            jobs[job_id]["status"] = "error"
            jobs[job_id]["progress"] = 0
            jobs[job_id]["message"] = f"Error: {str(e)}"
            jobs[job_id]["updated_at"] = time.time()


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/upload", methods=["POST"])
def upload():
    if "video" not in request.files:
        return jsonify({"error": "No video file provided"}), 400

    file = request.files["video"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    if not allowed_file(file.filename):
        return jsonify({
            "error": f"Unsupported file type. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}"
        }), 400

    job_id = str(uuid.uuid4())[:12]
    safe_name = secure_filename(file.filename)
    video_ext = safe_name.rsplit(".", 1)[1].lower() if "." in safe_name else "mp4"
    job_dir = os.path.join(UPLOAD_DIR, job_id)
    os.makedirs(job_dir, exist_ok=True)
    video_path = os.path.join(job_dir, f"video.{video_ext}")
    file.save(video_path)

    res_dir = os.path.join(RESULTS_DIR, job_id)
    os.makedirs(res_dir, exist_ok=True)

    with jobs_lock:
        jobs[job_id] = {
            "job_id": job_id,
            "video_name": safe_name,
            "status": "queued",
            "progress": 0,
            "message": "Queued for processing...",
            "created_at": time.time(),
            "updated_at": time.time(),
            "result": None,
        }

    t = threading.Thread(
        target=run_prediction,
        args=(job_id, video_path, safe_name),
        daemon=True,
    )
    t.start()

    return jsonify({
        "job_id": job_id,
        "video_name": safe_name,
        "status_url": url_for("job_status", job_id=job_id),
    })


@app.route("/api/status/<job_id>")
def job_status(job_id):
    with jobs_lock:
        job = jobs.get(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    payload = {
        "job_id": job["job_id"],
        "video_name": job["video_name"],
        "status": job["status"],
        "progress": job["progress"],
        "message": job["message"],
    }
    if job["result"] is not None:
        payload["result"] = job["result"]
    return jsonify(payload)


@app.route("/api/jobs/cleanup", methods=["POST"])
def cleanup_old_jobs():
    now = time.time()
    removed = 0
    with jobs_lock:
        for jid in list(jobs.keys()):
            j = jobs[jid]
            if now - j["updated_at"] > 3600:
                for d in (os.path.join(UPLOAD_DIR, jid), os.path.join(RESULTS_DIR, jid)):
                    if os.path.isdir(d):
                        shutil.rmtree(d, ignore_errors=True)
                del jobs[jid]
                removed += 1
    return jsonify({"removed": removed})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", "5000"))
    host = os.environ.get("HOST", "127.0.0.1")
    print(f"Starting ATM Anomaly Detection UI on http://{host}:{port}")
    app.run(host=host, port=port, debug=False, threaded=True)
