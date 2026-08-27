import os
import gc
import numpy as np
import cv2
import torch
import torch.nn as nn
from PIL import Image
from transformers import CLIPModel, CLIPProcessor
import base64


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
OUTPUT_DIR = os.path.join(BASE_DIR, "output")
AUTOENCODER_FINAL_PATH = os.path.join(OUTPUT_DIR, "clip_autoencoder_final.pth")
CUSTOM_THRESHOLD = 0.00075
ANOMALY_RATIO_LIMIT = 0.50
EXTRACT_FPS = 1


class ClipAutoencoder(nn.Module):
    def __init__(self, input_dim=512):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 256),
            nn.ReLU(),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Linear(128, 64),
            nn.ReLU(),
        )
        self.decoder = nn.Sequential(
            nn.Linear(64, 128),
            nn.ReLU(),
            nn.Linear(128, 256),
            nn.ReLU(),
            nn.Linear(256, input_dim),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z)


class AnomalyPredictor:
    _instance = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialized = False
        return cls._instance

    def __init__(self):
        if self._initialized:
            return
        self._initialized = True
        self.device = None
        self.clip_model = None
        self.clip_processor = None
        self.ae_model = None
        self.threshold = CUSTOM_THRESHOLD
        self.loaded = False

    def _clip_project_image(self, pixel_values):
        with torch.no_grad():
            vis_out = self.clip_model.vision_model(pixel_values=pixel_values)
            if hasattr(vis_out, "pooler_output"):
                pooled = vis_out.pooler_output
            elif isinstance(vis_out, (tuple, list)):
                pooled = vis_out[1]
            else:
                pooled = getattr(vis_out, "last_hidden_state", None)
                if pooled is None:
                    raise ValueError(f"Unsupported vision output type: {type(vis_out)}")
                pooled = pooled[:, 0, :]
            emb = self.clip_model.visual_projection(pooled)
            return emb

    def _extract_clip_embedding(self, pil_images):
        inputs = self.clip_processor(images=pil_images, return_tensors="pt")
        clip_dev = next(self.clip_model.parameters()).device
        clip_dtype = next(self.clip_model.parameters()).dtype
        pixel_values = inputs["pixel_values"].to(device=clip_dev, dtype=clip_dtype)
        with torch.no_grad():
            emb = self._clip_project_image(pixel_values)
            if hasattr(emb, "last_hidden_state") or not isinstance(emb, torch.Tensor):
                if isinstance(emb, (tuple, list)):
                    emb = emb[0]
                else:
                    emb = getattr(emb, "image_embeds", getattr(emb, "pooler_output", emb))
            if isinstance(emb, torch.Tensor):
                emb = emb / emb.norm(p=2, dim=-1, keepdim=True)
            else:
                raise TypeError(f"Expected Tensor embedding, got {type(emb).__name__}")
        return emb

    def load_models(self, progress_callback=None):
        if self.loaded:
            return True

        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        if progress_callback:
            progress_callback(10, f"Using device: {self.device}")

        try:
            if progress_callback:
                progress_callback(20, "Loading CLIP model (openai/clip-vit-base-patch32)...")
            torch_dtype = torch.float16 if self.device.startswith("cuda") else torch.float32
            self.clip_model = CLIPModel.from_pretrained(
                "openai/clip-vit-base-patch32",
                torch_dtype=torch_dtype,
                use_safetensors=True,
            )
            self.clip_model.to(self.device)
            self.clip_model.eval()
            self.clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")

            if progress_callback:
                progress_callback(60, "Loading trained autoencoder...")
            self.ae_model = ClipAutoencoder(input_dim=512).to(self.device)
            state = torch.load(AUTOENCODER_FINAL_PATH, map_location=self.device, weights_only=False)
            self.ae_model.load_state_dict(state)
            self.ae_model.eval()

            self.threshold = CUSTOM_THRESHOLD
            if progress_callback:
                progress_callback(100, f"Models loaded. Threshold={self.threshold:.6f}")

            self.loaded = True
            return True
        except Exception as e:
            if progress_callback:
                progress_callback(-1, f"Error loading models: {e}")
            raise

    def detect_on_video(self, video_path, out_frames_dir=None, fps_extract=EXTRACT_FPS,
                        progress_callback=None):
        if not self.loaded:
            self.load_models(progress_callback=progress_callback)

        if out_frames_dir:
            os.makedirs(out_frames_dir, exist_ok=True)

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise ValueError(f"Cannot open video: {video_path}")

        frame_rate = cap.get(cv2.CAP_PROP_FPS) or fps_extract
        step = max(1, int(round(frame_rate / fps_extract)))
        total_frames_est = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        results = []
        frame_idx = 0
        processed = 0

        ae_device = next(self.ae_model.parameters()).device
        ae_dtype = next(self.ae_model.parameters()).dtype

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            if frame_idx % step == 0:
                pil_img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)).resize((224, 224))
                with torch.no_grad():
                    emb = self._extract_clip_embedding(pil_img)
                    emb = emb.to(device=ae_device, dtype=ae_dtype)
                    recon = self.ae_model(emb)
                    loss = torch.mean((recon - emb) ** 2, dim=1).item()

                is_anom = loss > self.threshold
                results.append((frame_idx, loss, is_anom))
                processed += 1

                if is_anom and out_frames_dir:
                    fname = os.path.join(
                        out_frames_dir, f"frame_{frame_idx:06d}_loss_{loss:.6f}.jpg"
                    )
                    cv2.imwrite(fname, frame)

                del emb, recon
                if self.device.startswith("cuda"):
                    torch.cuda.empty_cache()

                if progress_callback and total_frames_est > 0:
                    pct = 10 + int(85 * processed / max(1, (total_frames_est // step)))
                    progress_callback(pct, f"Processed {processed} frames...")

            frame_idx += 1

        cap.release()
        gc.collect()
        return results

    def predict_video(self, video_path, out_frames_dir=None, progress_callback=None):
        results = self.detect_on_video(
            video_path,
            out_frames_dir=out_frames_dir,
            fps_extract=EXTRACT_FPS,
            progress_callback=progress_callback,
        )

        losses = [r[1] for r in results]
        total_frames = len(losses)
        total_anom = sum(1 for r in results if r[2])
        anomaly_ratio = total_anom / total_frames if total_frames > 0 else 0
        video_label = "Anomalous" if anomaly_ratio > ANOMALY_RATIO_LIMIT else "Normal"

        avg_loss = float(np.mean(losses)) if losses else 0.0
        max_loss = float(np.max(losses)) if losses else 0.0
        min_loss = float(np.min(losses)) if losses else 0.0

        anomalous_frames_preview = []
        if out_frames_dir and os.path.exists(out_frames_dir):
            files = sorted(os.listdir(out_frames_dir))[:8]
            for f in files:
                fpath = os.path.join(out_frames_dir, f)
                try:
                    with open(fpath, "rb") as fp:
                        b64 = base64.b64encode(fp.read()).decode("utf-8")
                        anomalous_frames_preview.append({"name": f, "data": b64})
                except Exception:
                    pass

        histogram_bins = 50
        if losses:
            hist, edges = np.histogram(losses, bins=histogram_bins)
            histogram = {
                "counts": hist.tolist(),
                "edges": edges.tolist(),
                "threshold": float(self.threshold),
            }
        else:
            histogram = {"counts": [], "edges": [], "threshold": float(self.threshold)}

        return {
            "video_label": video_label,
            "is_anomalous": anomaly_ratio > ANOMALY_RATIO_LIMIT,
            "total_frames": total_frames,
            "anomalous_frames": total_anom,
            "anomaly_ratio": round(anomaly_ratio * 100, 2),
            "anomaly_ratio_limit": round(ANOMALY_RATIO_LIMIT * 100, 2),
            "threshold": float(self.threshold),
            "avg_loss": round(avg_loss, 8),
            "max_loss": round(max_loss, 8),
            "min_loss": round(min_loss, 8),
            "frame_results": [
                {"frame_idx": int(r[0]), "loss": round(float(r[1]), 8), "is_anomalous": bool(r[2])}
                for r in results[:200]
            ],
            "anomalous_frames_preview": anomalous_frames_preview,
            "loss_histogram": histogram,
        }
