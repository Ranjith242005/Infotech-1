
import asyncio
from pathlib import Path
import sys
import time

import av
import cv2
import numpy as np
import torch
from aiohttp import web
from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dit.model import ActionConditionedDiT
from video_tokenizer import VideoTokenizer


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DIT_PATH = ROOT / "checkpoints/worldforge_dit_context4.pth"
TOKENIZER_PATH = ROOT / "checkpoints/video_tokenizer.pth"
LATENT_PATH = ROOT / "data/processed/bair_train_500_latents.npz"

FPS = 10
DIFFUSION_STEPS = 1000
INFERENCE_STEPS = 20

# Provisional action mapping.
# These values are within the observed training ranges.
ACTIONS = {
    "IDLE": [0.0, 0.0, 0.0, 0.0],
    "MOVE_FORWARD": [0.05, 0.0, 0.0, 0.0],
    "MOVE_BACKWARD": [-0.05, 0.0, 0.0, 0.0],
    "TURN_LEFT": [0.0, -0.05, 0.0, 0.0],
    "TURN_RIGHT": [0.0, 0.05, 0.0, 0.0],
}

current_action = "IDLE"
peer_connections = set()

print("Loading WorldForge DiT and VideoTokenizer...")
print("Device:", DEVICE)


# --------------------------------------------------
# LOAD TRAINED MODELS ONCE
# --------------------------------------------------

dit_checkpoint = torch.load(
    DIT_PATH,
    map_location=DEVICE,
    weights_only=False
)

dit_model = ActionConditionedDiT(
    latent_channels=dit_checkpoint["latent_channels"],
    context_frames=dit_checkpoint["context_frames"],
    action_dim=dit_checkpoint["action_dim"]
).to(DEVICE)

dit_model.load_state_dict(dit_checkpoint["model_state_dict"])
dit_model.eval()

tokenizer = VideoTokenizer(
    latent_channels=dit_checkpoint["latent_channels"]
).to(DEVICE)

tokenizer.load_state_dict(
    torch.load(
        TOKENIZER_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)

tokenizer.eval()

print("DiT checkpoint loaded.")
print("Tokenizer checkpoint loaded.")


# --------------------------------------------------
# LOAD INITIAL FOUR-FRAME LATENT CONTEXT
# --------------------------------------------------

latent_data = np.load(LATENT_PATH)
initial_latents = latent_data["latents"]

if initial_latents.ndim != 5 or initial_latents.shape[1] < 4:
    raise ValueError(
        f"Unexpected latent shape: {initial_latents.shape}"
    )

INITIAL_CONTEXT = torch.from_numpy(
    initial_latents[0, :4].astype(np.float32)
).unsqueeze(0).to(DEVICE)

print("Initial context:", tuple(INITIAL_CONTEXT.shape))


# --------------------------------------------------
# DIFFUSION SCHEDULER
# --------------------------------------------------

betas = torch.linspace(
    1e-4,
    0.02,
    DIFFUSION_STEPS,
    device=DEVICE
)

alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

sampling_timesteps = torch.linspace(
    DIFFUSION_STEPS - 1,
    0,
    INFERENCE_STEPS,
    device=DEVICE
).long()


# --------------------------------------------------
# GENERATE NEXT LATENT
# --------------------------------------------------

@torch.inference_mode()
def generate_next_latent(context, action_name):

    action = torch.tensor(
        ACTIONS[action_name],
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    noisy = torch.randn(
        1, 64, 16, 16,
        device=DEVICE
    )

    for index, timestep in enumerate(sampling_timesteps):

        t = timestep.expand(1)

        predicted_noise = dit_model(
            context,
            noisy,
            t,
            action
        )

        alpha_bar = alpha_bars[timestep]

        if index + 1 < len(sampling_timesteps):
            previous_timestep = sampling_timesteps[index + 1]
            previous_alpha_bar = alpha_bars[previous_timestep]
        else:
            previous_alpha_bar = torch.tensor(
                1.0, device=DEVICE
            )

        predicted_clean = (
            noisy - torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha_bar)

        noisy = (
            torch.sqrt(previous_alpha_bar) * predicted_clean
            + torch.sqrt(1.0 - previous_alpha_bar) * predicted_noise
        )

    return noisy


# --------------------------------------------------
# DECODE LATENT TO VIDEO FRAME
# --------------------------------------------------

@torch.inference_mode()
def decode_frame(latent):

    image = tokenizer.decode(latent).clamp(0, 1)

    image = (
        image[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255
    )

    rgb = image.astype(np.uint8)

    return cv2.resize(
        rgb,
        (640, 480),
        interpolation=cv2.INTER_LINEAR
    )


# --------------------------------------------------
# WEBRTC VIDEO TRACK
# --------------------------------------------------

class WorldForgeGeneratedTrack(VideoStreamTrack):

    def __init__(self):
        super().__init__()

        self.context = INITIAL_CONTEXT.clone()
        self.last_frame = None
        self.last_generation_time = 0.0
        self.generation_lock = asyncio.Lock()

    async def recv(self):

        pts, time_base = await self.next_timestamp()

        async with self.generation_lock:

            start_time = time.perf_counter()

            try:
                latent = await asyncio.to_thread(
                    generate_next_latent,
                    self.context,
                    current_action
                )

                frame = await asyncio.to_thread(
                    decode_frame,
                    latent
                )

                self.context = torch.cat(
                    [
                        self.context[:, 1:],
                        latent.unsqueeze(1)
                    ],
                    dim=1
                )

                self.last_frame = frame
                self.last_generation_time = (
                    time.perf_counter() - start_time
                )

                print(
                    f"Generated frame | Action: {current_action} | "
                    f"Time: {self.last_generation_time:.2f}s"
                )

            except Exception as error:
                print("Generation error:", error)

        if self.last_frame is None:
            image = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            image = self.last_frame

        video_frame = av.VideoFrame.from_ndarray(
            image,
            format="rgb24"
        )

        video_frame.pts = pts
        video_frame.time_base = time_base

        return video_frame


# --------------------------------------------------
# API ROUTES
# --------------------------------------------------

@web.middleware
async def cors_middleware(request, handler):

    if request.method == "OPTIONS":
        response = web.Response(status=204)
    else:
        response = await handler(request)

    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"

    return response


async def home(request):

    return web.json_response({
        "project": "WorldForge",
        "status": "running",
        "mode": "DiT-generated video",
        "device": str(DEVICE),
        "webrtc_endpoint": "/offer",
        "action_endpoint": "/action",
        "current_action": current_action
    })


async def set_action(request):

    global current_action

    try:
        data = await request.json()
        action = data.get("action", "IDLE")

    except Exception:
        return web.json_response(
            {"error": "Expected JSON containing action"},
            status=400
        )

    if action not in ACTIONS:
        return web.json_response(
            {"error": "Invalid action"},
            status=400
        )

    current_action = action

    print("Received action:", current_action)

    return web.json_response({
        "status": "success",
        "current_action": current_action
    })


async def offer(request):

    params = await request.json()

    if not params.get("sdp") or params.get("type") != "offer":
        return web.json_response(
            {"error": "Valid WebRTC offer required"},
            status=400
        )

    pc = RTCPeerConnection()
    peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def connection_changed():

        print("WebRTC connection:", pc.connectionState)

        if pc.connectionState in (
            "failed", "closed", "disconnected"
        ):
            await pc.close()
            peer_connections.discard(pc)

    try:

        pc.addTrack(WorldForgeGeneratedTrack())

        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=params["sdp"],
                type=params["type"]
            )
        )

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return web.json_response({
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type
        })

    except Exception as error:

        await pc.close()
        peer_connections.discard(pc)

        print("WebRTC error:", error)

        return web.json_response(
            {"error": str(error)},
            status=500
        )


# --------------------------------------------------
# CLEANUP
# --------------------------------------------------

async def cleanup(app):

    for pc in list(peer_connections):
        await pc.close()

    peer_connections.clear()


app = web.Application(middlewares=[cors_middleware])

app.router.add_get("/", home)
app.router.add_post("/action", set_action)
app.router.add_post("/offer", offer)

app.on_shutdown.append(cleanup)


if __name__ == "__main__":

    print("\nWorldForge DiT WebRTC server starting...")
    web.run_app(app, host="0.0.0.0", port=8080)

import asyncio
import time
from pathlib import Path
import sys

import av
import cv2
import numpy as np
import torch
from aiohttp import web
from aiortc import RTCPeerConnection, RTCSessionDescription, VideoStreamTrack

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from dit.model import ActionConditionedDiT
from video_tokenizer import VideoTokenizer

# Configuration
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DIT_PATH = ROOT / "checkpoints/worldforge_dit_normalized.pth"
TOKENIZER_PATH = ROOT / "checkpoints/video_tokenizer.pth"
LATENT_PATH = ROOT / "data/processed/bair_train_500_latents.npz"

FPS = 10
DIFFUSION_STEPS = 1000
INFERENCE_STEPS = 50

ACTIONS = {
    "IDLE": [0.0, 0.0, 0.0, 0.0],
    "MOVE_FORWARD": [0.05, 0.0, 0.0, 0.0],
    "MOVE_BACKWARD": [-0.05, 0.0, 0.0, 0.0],
    "TURN_LEFT": [0.0, -0.05, 0.0, 0.0],
    "TURN_RIGHT": [0.0, 0.05, 0.0, 0.0],
}

current_action = "IDLE"
peer_connections = set()

print("Loading normalized WorldForge DiT...")
print("Device:", DEVICE)

# Load normalized DiT checkpoint
checkpoint = torch.load(
    DIT_PATH,
    map_location=DEVICE,
    weights_only=False
)

if not checkpoint.get("normalized", False):
    raise ValueError("Expected a normalized DiT checkpoint.")

LATENT_MEAN = float(checkpoint["latent_mean"])
LATENT_STD = float(checkpoint["latent_std"])

if LATENT_STD <= 0:
    raise ValueError("Invalid latent standard deviation.")

dit_model = ActionConditionedDiT(
    latent_channels=checkpoint["latent_channels"],
    context_frames=checkpoint["context_frames"],
    action_dim=checkpoint["action_dim"]
).to(DEVICE)

dit_model.load_state_dict(checkpoint["model_state_dict"])
dit_model.eval()

# Load tokenizer
tokenizer = VideoTokenizer(
    latent_channels=checkpoint["latent_channels"]
).to(DEVICE)

tokenizer.load_state_dict(
    torch.load(
        TOKENIZER_PATH,
        map_location=DEVICE,
        weights_only=True
    )
)
tokenizer.eval()

print("Normalized DiT loaded.")
print("Tokenizer loaded.")
print("Latent mean:", LATENT_MEAN)
print("Latent std:", LATENT_STD)

# Load initial real context
latent_data = np.load(LATENT_PATH)
initial_latents = latent_data["latents"]

if initial_latents.ndim != 5 or initial_latents.shape[1] < 4:
    raise ValueError(f"Unexpected latent shape: {initial_latents.shape}")

raw_initial_context = torch.from_numpy(
    initial_latents[0, :4].astype(np.float32)
).unsqueeze(0).to(DEVICE)

INITIAL_CONTEXT = (
    raw_initial_context - LATENT_MEAN
) / LATENT_STD

print("Initial normalized context:", tuple(INITIAL_CONTEXT.shape))

# Diffusion schedule
betas = torch.linspace(
    1e-4, 0.02, DIFFUSION_STEPS, device=DEVICE
)
alphas = 1.0 - betas
alpha_bars = torch.cumprod(alphas, dim=0)

sampling_timesteps = torch.linspace(
    DIFFUSION_STEPS - 1,
    0,
    INFERENCE_STEPS,
    device=DEVICE
).long()


@torch.inference_mode()
def generate_next_latent(context, action_name):
    action = torch.tensor(
        ACTIONS[action_name],
        dtype=torch.float32,
        device=DEVICE
    ).unsqueeze(0)

    noisy = torch.randn(
        1, checkpoint["latent_channels"], 16, 16,
        device=DEVICE
    )

    for index, timestep in enumerate(sampling_timesteps):
        t = timestep.expand(1)

        predicted_noise = dit_model(
            context,
            noisy,
            t,
            action
        )

        alpha_bar = alpha_bars[timestep]

        if index + 1 < len(sampling_timesteps):
            previous_timestep = sampling_timesteps[index + 1]
            previous_alpha_bar = alpha_bars[previous_timestep]
        else:
            previous_alpha_bar = torch.ones(
                (), device=DEVICE
            )

        predicted_clean = (
            noisy - torch.sqrt(1.0 - alpha_bar) * predicted_noise
        ) / torch.sqrt(alpha_bar)

        # Conservative sampling stabilization.
        predicted_clean = predicted_clean.clamp(-4.0, 4.0)

        noisy = (
            torch.sqrt(previous_alpha_bar) * predicted_clean
            + torch.sqrt(1.0 - previous_alpha_bar) * predicted_noise
        )

    # Convert normalized latent to tokenizer's original scale.
    return noisy * LATENT_STD + LATENT_MEAN


@torch.inference_mode()
def decode_frame(raw_latent):
    image = tokenizer.decode(raw_latent).clamp(0, 1)

    image = (
        image[0]
        .permute(1, 2, 0)
        .cpu()
        .numpy() * 255
    )

    rgb = image.astype(np.uint8)

    return cv2.resize(
        rgb,
        (640, 480),
        interpolation=cv2.INTER_LINEAR
    )


class WorldForgeGeneratedTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.context = INITIAL_CONTEXT.clone()
        self.last_frame = None
        self.last_action = "IDLE"
        self.generation_lock = asyncio.Lock()

    async def recv(self):
        pts, time_base = await self.next_timestamp()

        async with self.generation_lock:
            start_time = time.perf_counter()

            try:
                action_snapshot = current_action

                # Generate using normalized context.
                normalized_latent = await asyncio.to_thread(
                    generate_next_latent,
                    self.context,
                    action_snapshot
                )

                # Convert to normalized space for autoregressive context.
                next_normalized = (
                    normalized_latent - LATENT_MEAN
                ) / LATENT_STD

                frame = await asyncio.to_thread(
                    decode_frame,
                    normalized_latent
                )

                self.context = torch.cat(
                    [
                        self.context[:, 1:],
                        next_normalized.unsqueeze(1)
                    ],
                    dim=1
                )

                self.last_frame = frame
                self.last_action = action_snapshot

                elapsed = time.perf_counter() - start_time

                print(
                    f"Generated frame | Action: {action_snapshot} | "
                    f"Time: {elapsed:.2f}s"
                )

            except Exception as error:
                print("Generation error:", error)

        if self.last_frame is None:
            image = np.zeros((480, 640, 3), dtype=np.uint8)
        else:
            image = self.last_frame

        video_frame = av.VideoFrame.from_ndarray(
            image,
            format="rgb24"
        )
        video_frame.pts = pts
        video_frame.time_base = time_base

        return video_frame


@web.middleware
async def cors_middleware(request, handler):
    if request.method == "OPTIONS":
        response = web.Response(status=204)
    else:
        response = await handler(request)

    response.headers["Access-Control-Allow-Origin"] = "*"
    response.headers["Access-Control-Allow-Methods"] = "GET, POST, OPTIONS"
    response.headers["Access-Control-Allow-Headers"] = "Content-Type"

    return response


async def home(request):
    return web.json_response({
        "project": "WorldForge",
        "status": "running",
        "mode": "Normalized DiT-generated video",
        "device": str(DEVICE),
        "webrtc_endpoint": "/offer",
        "action_endpoint": "/action",
        "current_action": current_action
    })


async def set_action(request):
    global current_action

    try:
        data = await request.json()
        action = data.get("action", "IDLE")
    except Exception:
        return web.json_response(
            {"error": "Expected JSON containing action"},
            status=400
        )

    if action not in ACTIONS:
        return web.json_response(
            {"error": "Invalid action"},
            status=400
        )

    current_action = action

    print("Received action:", current_action)

    return web.json_response({
        "status": "success",
        "current_action": current_action
    })


async def offer(request):
    params = await request.json()

    if not params.get("sdp") or params.get("type") != "offer":
        return web.json_response(
            {"error": "Valid WebRTC offer required"},
            status=400
        )

    pc = RTCPeerConnection()
    peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def connection_changed():
        print("WebRTC connection:", pc.connectionState)

        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            peer_connections.discard(pc)

    try:
        pc.addTrack(WorldForgeGeneratedTrack())

        await pc.setRemoteDescription(
            RTCSessionDescription(
                sdp=params["sdp"],
                type=params["type"]
            )
        )

        answer = await pc.createAnswer()
        await pc.setLocalDescription(answer)

        return web.json_response({
            "sdp": pc.localDescription.sdp,
            "type": pc.localDescription.type
        })

    except Exception as error:
        await pc.close()
        peer_connections.discard(pc)

        print("WebRTC error:", error)

        return web.json_response(
            {"error": str(error)},
            status=500
        )


async def cleanup(app):
    for pc in list(peer_connections):
        await pc.close()

    peer_connections.clear()


app = web.Application(middlewares=[cors_middleware])
app.router.add_get("/", home)
app.router.add_post("/action", set_action)
app.router.add_post("/offer", offer)
app.on_shutdown.append(cleanup)


if __name__ == "__main__":
    print("\nWorldForge Normalized DiT WebRTC server starting...")
    web.run_app(app, host="0.0.0.0", port=8080)
