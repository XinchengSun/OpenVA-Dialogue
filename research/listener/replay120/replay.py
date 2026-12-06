#!/usr/bin/env python3
"""Replay Listener step 1500 and HD LIA step 121600 using a prepared runtime."""

import argparse
import hashlib
import json
import os
import re
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import wave

from super_resolution import super_resolve


HERE = Path(__file__).resolve().parent
REPO = HERE.parents[2]
START_BLEND_FRAMES = 21
BASELINE = json.loads((HERE / "reference-20261206.json").read_text())
FPS = 25
RATE = 16000
SAMPLES_PER_FRAME = RATE // FPS
HOP_SAMPLES = 3200
WARMUP = 50
TAIL = 10
SEED = 44
ASSETS = {
    "motion_base": "checkpoints/last.ckpt",
    "lia_base": "tools/pretrained_model/epoch=0-step=312000.ckpt",
    "wav2vec": "tools/hf_models/wav2vec2-base-960h/pytorch_model.bin",
    "landmarker": "tools/visualization_0416/utils/face_landmarker.task",
}


def digest(path):
    with Path(path).open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def validate_file(path, expected, name):
    if not path.is_file():
        raise ValueError(f"Missing {name}: {path}")
    actual = digest(path)
    if actual != expected:
        raise ValueError(f"{name} SHA-256 mismatch: {actual}; expected {expected}")
    return actual


def validate(settings):
    runtime = Path(settings["runtime"])
    asset_paths = {name: runtime / filename for name, filename in ASSETS.items()}
    asset_paths["vgg"] = Path(settings["torch_home"]) / "hub/checkpoints/vgg16-397923af.pth"
    for key in ("listener", "lia", "sr"):
        asset_paths[key] = Path(settings[key])
    weights = {
        name: validate_file(path, BASELINE["weights_sha256"][name], name)
        for name, path in asset_paths.items()
    }
    wav_dir = asset_paths["wav2vec"].parent
    for filename in ("config.json", "preprocessor_config.json", "special_tokens_map.json",
                     "tokenizer_config.json", "vocab.json"):
        if not (wav_dir / filename).is_file():
            raise ValueError(f"Missing Wav2Vec asset: {wav_dir / filename}")
    sources = {}
    for name in BASELINE["runtime_sha256"]:
        path = runtime / name
        if path.is_file():
            sources[name] = digest(path)
    if not (runtime / "app.py").is_file() or not (runtime / "dual_gpu_mic_realtime_ui_v8_playbuffer.py").is_file():
        raise ValueError("--runtime must contain OpenVA app.py and its streaming worker")
    matches_runtime = sources == BASELINE["runtime_sha256"]
    if settings["reference"] and not matches_runtime:
        differences = sorted(name for name, sha in BASELINE["runtime_sha256"].items()
                             if sources.get(name) != sha)
        raise ValueError("Reference mode needs the verified runtime files: " + ", ".join(differences))
    input_paths = {key: Path(settings[key]) for key in ("portrait", "audio")}
    inputs = {key: digest(path) for key, path in input_paths.items()}
    if settings["reference"]:
        if inputs["portrait"] != BASELINE["inputs_sha256"]["portrait"]:
            raise ValueError("The portrait does not match the reference input")
        if inputs["audio"] not in (BASELINE["inputs_sha256"]["source_audio"],
                                   BASELINE["inputs_sha256"]["prepared_audio"]):
            raise ValueError("The audio does not match the source or prepared reference WAV")
    return {"weights_sha256": weights, "inputs_sha256": inputs,
            "runtime_sha256": sources, "matches_reference_runtime": matches_runtime}


def prepare_audio(path, destination, frames):
    """Keep matching PCM bytes verbatim. Decode/resample other audio with FFmpeg."""
    count = frames * SAMPLES_PER_FRAME
    pcm = None
    try:
        with wave.open(str(path), "rb") as source:
            if (source.getnchannels(), source.getframerate(), source.getsampwidth(),
                    source.getcomptype()) == (1, RATE, 2, "NONE"):
                pcm = source.readframes(count)
    except (wave.Error, EOFError):
        pass
    if pcm is None:
        pcm = subprocess.check_output([
            "ffmpeg", "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
            "-t", f"{frames / FPS:.2f}", "-vn", "-ac", "1", "-ar", str(RATE),
            "-c:a", "pcm_s16le", "-f", "s16le", "pipe:1",
        ])
        pcm = pcm[:count * 2]
    if len(pcm) != count * 2:
        raise ValueError(f"Audio is too short for {frames / FPS:.2f}s: got {len(pcm)//2} samples")
    with wave.open(str(destination), "wb") as target:
        target.setparams((1, 2, RATE, count, "NONE", "not compressed"))
        target.writeframes(pcm)


def prepare(settings, work):
    import app
    import numpy as np
    from PIL import Image
    import torch

    app.DEVICE = "cuda:0"
    app.load_visualization_model()
    context = app._vis_ctx
    with Image.open(work / "portrait-x2.png") as image, torch.inference_mode():
        crop, masked, anchor = app.process_image(image)
        tensor = context["transform"](crop.convert("RGB")).unsqueeze(0).to(app.DEVICE)
        appearance = context["face_encoder"](tensor).detach().cpu().numpy()
    crop.save(work / "reference-crop.png")
    masked.save(work / "reference-mask.png")
    np.save(work / "anchor.npy", anchor.detach().cpu().numpy())
    np.save(work / "appearance.npy", appearance)


def worker_with_frame_roles(engine, call):
    """Bind the adapter to an output frame, including on the public worker."""
    import inspect

    source = inspect.getsource(engine.motion_worker)
    marker = "out1 = model.one_clip_only_inference_cuda_graph("
    if source.count(marker) != 1:
        raise ValueError("Unsupported streaming worker: expected one motion call site")
    if 'output_metadata[generated_idx - produced_start]' in source or "output_metadata.extend(" in source:
        mode = 'output_metadata[generated_idx - produced_start]["mode"]'
    elif "current_mode" in source and "generated_idx" in source:
        # The old worker exposes the current hop rather than the output role.
        # This replay has one known transition and a zero-valued listening tail.
        mode = '"IDLE_NO_USER" if generated_idx < warmup else "USER_SPEAKING"'
    else:
        raise ValueError("Unsupported streaming worker: no recognized role metadata")
    source = source.replace(marker, f"out1 = call(model, {mode}, ")
    scope = dict(vars(engine), call=call, warmup=WARMUP)
    exec(compile(source, "<listener-replay-motion-worker>", "exec"), scope)
    return scope["motion_worker"]


def generate_motion(settings, work):
    from argparse import Namespace
    import queue
    import random
    from unittest.mock import patch

    import app
    import dual_gpu_mic_realtime_ui_v8_playbuffer as engine
    import numpy as np
    from openva1500.inference import install_loaded_app
    import torch

    app.DEVICE = "cuda:0"
    app.load_dystream_model()
    adapter = install_loaded_app(app, settings["listener"]).cuda()
    with wave.open(str(work / "listener-input.wav"), "rb") as source:
        sound = np.frombuffer(source.readframes(source.getnframes()), "<i2").astype("float32") / 32768
    audio = np.pad(sound, (WARMUP * SAMPLES_PER_FRAME, TAIL * SAMPLES_PER_FRAME))
    inputs = queue.Queue()
    anchors = queue.Queue()
    anchors.put(np.load(work / "anchor.npy"))
    for start in range(0, len(audio), HOP_SAMPLES):
        other = audio[start:start + HOP_SAMPLES]
        mode = "IDLE_NO_USER" if start < WARMUP * SAMPLES_PER_FRAME else "USER_SPEAKING"
        inputs.put({"samples": np.zeros_like(other), "samples_other": other, "mode": mode,
                    "visible": True, "generation": 0, "turn_id": 1})
    inputs.put(None)

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    noise_generator = torch.Generator(device="cuda").manual_seed(SEED)
    modes, chunks = [], []
    noise = hashlib.sha256()
    original_randn_like = torch.randn_like

    class MotionSink:
        def put(self, packet):
            if "motion_np" in packet:
                chunks.append(packet["motion_np"][0].copy())

    def call(model, mode, **kwargs):
        modes.append(mode)
        chosen = None

        def replay_noise(tensor, *args, **options):
            nonlocal chosen
            if tensor.shape == (1, 1, 512) and not torch.cuda.is_current_stream_capturing():
                if chosen is None:
                    chosen = torch.randn(tensor.shape, device=tensor.device, dtype=tensor.dtype,
                                         generator=noise_generator)
                    noise.update(chosen.detach().cpu().numpy().tobytes())
                return chosen.clone()
            return original_randn_like(tensor, *args, **options)

        with adapter.listening(mode == "USER_SPEAKING"), patch.object(torch, "randn_like", replay_noise):
            return model.one_clip_only_inference_cuda_graph(**kwargs)

    args = Namespace(sample=1, hop_ms=200, denoising_steps=1, motion_gpu=0,
                     render_gpu=0, feature_lag_frames=3)
    worker_with_frame_roles(engine, call)(args, anchors, inputs, MotionSink())
    if not chunks:
        raise RuntimeError("The streaming worker emitted no motion")
    motion = np.concatenate(chunks)
    display_frames = settings["frames"]
    if motion.shape[0] < WARMUP + display_frames or motion.shape[1:] != (512,) or not np.isfinite(motion).all():
        raise RuntimeError(f"Unexpected motion array: {motion.shape}")
    if len(modes) < WARMUP + display_frames or modes[:WARMUP] != ["IDLE_NO_USER"] * WARMUP or set(modes[WARMUP:]) != {"USER_SPEAKING"}:
        raise RuntimeError("The streaming worker did not preserve the idle/listening transition")
    np.save(work / "motion.npy", motion)
    (work / "motion.json").write_text(json.dumps(
        {"generated_frames": len(motion), "sampler_calls": len(modes), "mode_counts": {
            mode: modes.count(mode) for mode in dict.fromkeys(modes)
        }, "noise_sha256": noise.hexdigest(),
         "gpu_peak_allocated_bytes": torch.cuda.max_memory_allocated()}, indent=2) + "\n")


def smooth_start(motion, anchor, frames):
    """Blend on the render path only; do not feed mixed latents back into the model."""
    import numpy as np

    count = min(frames, len(motion))
    if count < 2:
        return motion
    position = np.linspace(0, 1, count, dtype=motion.dtype)[:, None]
    weight = position * position * (3 - 2 * position)
    motion = motion.copy()
    motion[:count] = (1 - weight) * anchor.reshape(1, -1) + weight * motion[:count]
    return motion


def render(settings, work):
    import app
    import dual_gpu_mic_realtime_ui_v8_playbuffer as engine
    import numpy as np
    import torch

    app.DEVICE = "cuda:0"
    app.load_visualization_model()
    context = app._vis_ctx
    face = context["face_generator"]
    checkpoint = torch.load(settings["lia"], map_location="cpu", weights_only=False)
    provenance = checkpoint["provenance"]
    if (checkpoint["step"], provenance["arm"], provenance["checkpoint_sha256"],
            len(checkpoint["generator"])) != (121600, "enhanced", BASELINE["weights_sha256"]["lia_base"], 227):
        raise ValueError("Unexpected HD LIA generator contract")
    face.load_state_dict(checkpoint["generator"], strict=True)
    if (Path(settings["runtime"]) / "inference_memory.py").is_file():
        from inference_memory import cache_renderer_spectral_norm
        cache_renderer_spectral_norm(torch, face)

    n = settings["frames"]
    motions = np.load(work / "motion.npy")[WARMUP:WARMUP + n]
    anchor = torch.from_numpy(np.load(work / "anchor.npy")).reshape(1, 1, 512)
    if settings["start"] == "anchor":
        motions = smooth_start(motions, anchor.numpy(), START_BLEND_FRAMES)
    appearance = torch.from_numpy(np.load(work / "appearance.npy")).cuda()
    partial = work / "listener.partial.mp4"
    cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
           "-s", "512x512", "-r", str(FPS), "-i", "pipe:0", "-i", str(work / "listener-input.wav"),
           "-map", "0:v", "-map", "1:a", "-c:v", "libx264", "-pix_fmt", "yuv420p",
           "-threads", "2", "-c:a", "aac", "-movflags", "+faststart", str(partial)]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE) as writer, torch.inference_mode():
        for start in range(0, n, 5):
            chunk = torch.from_numpy(motions[start:start + 5]).reshape(1, -1, 512)
            frames = engine.render_chunk_fp32_loop(torch, np, chunk, anchor, appearance,
                                                   context["flow_estimator"], face, app.DEVICE)
            if frames.shape != (chunk.shape[1], 512, 512, 3):
                raise RuntimeError(f"Unexpected renderer frame shape: {frames.shape}")
            writer.stdin.write(np.asarray(frames, dtype=np.uint8).tobytes())
            if start % 250 == 0:
                print(f"Rendered {start + len(frames)}/{n} frames", flush=True)
        writer.stdin.close()
        if writer.wait():
            raise RuntimeError("FFmpeg could not encode the video")
    video = verify_video(partial, n)
    partial.replace(work / "listener.mp4")
    (work / "video.json").write_text(json.dumps(video, indent=2) + "\n")


def verify_video(path, expected_frames):
    result = subprocess.run([
        "ffmpeg", "-nostdin", "-hide_banner", "-xerror", "-nostats", "-progress", "pipe:1",
        "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-",
    ], capture_output=True, text=True)
    if result.returncode:
        raise RuntimeError("Encoded video failed full decode:\n" + result.stderr)
    frame_counts = re.findall(r"^frame=(\d+)$", result.stdout, flags=re.MULTILINE)
    header = result.stderr.split("Stream mapping:", 1)[0]
    video = re.search(r"Video: h264[^\n]*\b512x512\b[^\n]*\b25 fps\b", header)
    audio = re.search(r"Audio: aac[^\n]*\b16000 Hz, mono\b", header)
    duration = re.search(r"Duration: (\d+):(\d+):(\d+(?:\.\d+)?),", header)
    if duration:
        hours, minutes, seconds = map(float, duration.groups())
        duration = 3600 * hours + 60 * minutes + seconds
    if (not frame_counts or int(frame_counts[-1]) != expected_frames or not video or not audio
            or duration is None or abs(duration - expected_frames / FPS) > 0.02):
        raise RuntimeError("Unexpected video format, frame count or runtime:\n" + header)
    return {"width": 512, "height": 512, "fps": FPS, "frames": expected_frames,
            "duration_seconds": expected_frames / FPS, "video_codec": "h264", "audio_codec": "aac"}


def run_stage(name, settings, work):
    if name == "sr":
        super_resolve(settings["portrait"], settings["sr"], work / "portrait-x2.png")
    else:
        sys.path.insert(0, settings["runtime"])
        sys.path.insert(0, str(HERE.parent / "step1500"))
        {"prepare": prepare, "motion": generate_motion, "render": render}[name](settings, work)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("portrait", "audio", "lia-checkpoint", "sr-checkpoint", "out"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--runtime", type=Path, default=REPO,
                        help="OpenVA runtime containing code and official weights (default: this checkout)")
    default_torch_home = Path(os.getenv("XDG_CACHE_HOME", Path.home() / ".cache")) / "torch"
    parser.add_argument("--torch-home", type=Path, default=Path(os.getenv("TORCH_HOME", default_torch_home)),
                        help="torch cache root with hub/checkpoints/vgg16-397923af.pth")
    parser.add_argument("--listener", type=Path, default=HERE.parent / "step1500/weights/step_001500.pt")
    parser.add_argument("--seconds", type=int, default=120)
    parser.add_argument("--check", action="store_true", help="check files without running CUDA")
    parser.add_argument("--reference", action="store_true", help="require the original 120s inputs and runtime")
    parser.add_argument("--start", choices=("original", "anchor"), default="original",
                        help="anchor: begin at the reference pose and blend over the first 0.8s")
    args = parser.parse_args()
    if args.seconds <= 0 or (args.reference and args.seconds != 120):
        parser.error("--seconds must be positive; --reference requires 120")
    if args.reference and args.start != "original":
        parser.error("--reference requires --start original")
    settings = {key: str(getattr(args, key).resolve()) for key in ("portrait", "audio", "runtime", "listener", "torch_home")}
    settings.update(lia=str(args.lia_checkpoint.resolve()), sr=str(args.sr_checkpoint.resolve()),
                    frames=args.seconds * FPS, reference=args.reference, start=args.start)
    if not args.check and not shutil.which("ffmpeg"):
        parser.error("ffmpeg is not on PATH")
    receipt = validate(settings)
    if args.check:
        print(json.dumps(receipt, indent=2))
        return

    output = args.out.resolve()
    if output.exists():
        parser.error("Choose a new --out directory")
    output.parent.mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix=f".{output.name}-", dir=output.parent))
    print(f"Working directory: {work}", flush=True)
    prepare_audio(settings["audio"], work / "listener-input.wav", settings["frames"])
    (work / "settings.json").write_text(json.dumps(settings))
    env = dict(os.environ)
    for key in ("DYSTREAM_SINGLE_GPU", "DYSTREAM_REF_IMAGE", "TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD"):
        env.pop(key, None)
    env.update({
        "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1", "HF_DATASETS_OFFLINE": "1",
        "DYSTREAM_FOLD_EMA": "1", "DYSTREAM_LISTENING_CONTROLLER": "0",
        "DYSTREAM_LISTENING_FACE_CONTROL": "0", "DYSTREAM_AUDIO_HISTORY_MAX_SEC": "0",
        "DYSTREAM_AUDIO_HISTORY_KEEP_SEC": "4", "DYSTREAM_PRUNE_CFG": "0",
        "DYSTREAM_PRECOMPUTE_DIFFUSION_CONDITION": "0", "DYSTREAM_CACHE_SPECTRAL_NORM": "1",
        "DYSTREAM_RELEASE_RENDER_INTERMEDIATES": "1",
        "DYSTREAM_WAV2VEC_DIR": str(Path(settings["runtime"]) / ASSETS["wav2vec"].rsplit("/", 1)[0]),
        "PYTHONDONTWRITEBYTECODE": "1", "TMPDIR": str(work), "TORCH_HOME": settings["torch_home"],
    })
    for stage in ("sr", "prepare", "motion", "render"):
        subprocess.run([sys.executable, "-B", "-u", str(HERE / "replay.py"), "_stage", stage, str(work)],
                       cwd=settings["runtime"], env=env, check=True)
    receipt.update(json.loads((work / "motion.json").read_text()))
    receipt.update(json.loads((work / "video.json").read_text()))
    receipt.update(seed=SEED, frame_slice=[WARMUP, WARMUP + settings["frames"]], hop_ms=200,
                   feature_lag_frames=3, denoising_steps=1, listener_step=1500, lia_step=121600,
                   start=args.start, anchor_blend_frames=START_BLEND_FRAMES if args.start == "anchor" else 0)
    receipt["output_sha256"] = {
        name: digest(work / path) for name, path in {
            "sr_portrait": "portrait-x2.png", "reference_crop": "reference-crop.png",
            "prepared_audio": "listener-input.wav", "motion": "motion.npy", "video": "listener.mp4",
        }.items()
    }
    if args.reference:
        receipt["matches_reference_outputs"] = {
            name: sha == BASELINE["outputs_sha256"][name] for name, sha in receipt["output_sha256"].items()
        }
        receipt["matches_reference_noise"] = receipt["noise_sha256"] == BASELINE["noise_sha256"]
    (work / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    (work / "settings.json").unlink()
    work.rename(output)
    print(output / "listener.mp4", flush=True)


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "_stage":
        stage_dir = Path(sys.argv[3])
        run_stage(sys.argv[2], json.loads((stage_dir / "settings.json").read_text()), stage_dir)
    else:
        try:
            main()
        except (ValueError, FileNotFoundError) as error:
            sys.exit(str(error))
