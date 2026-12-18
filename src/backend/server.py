import asyncio
from pathlib import Path

import cv2
import av
from aiohttp import web
from aiortc import (
    RTCPeerConnection,
    RTCSessionDescription,
    VideoStreamTrack,
)

BASE_DIR = Path(__file__).resolve().parents[2]
FRAME_DIR = BASE_DIR / "data" / "processed" / "worldforge_frames"

FPS = 10
current_action = "IDLE"
peer_connections = set()

ALLOWED_ACTIONS = {
    "IDLE",
    "MOVE_FORWARD",
    "MOVE_BACKWARD",
    "TURN_LEFT",
    "TURN_RIGHT",
}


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


def apply_action(frame, action):
    height, width = frame.shape[:2]

    if action == "MOVE_FORWARD":
        scale, angle = 1.12, 0
    elif action == "MOVE_BACKWARD":
        scale, angle = 0.90, 0
    elif action == "TURN_LEFT":
        scale, angle = 1.0, 8
    elif action == "TURN_RIGHT":
        scale, angle = 1.0, -8
    else:
        return frame

    matrix = cv2.getRotationMatrix2D(
        (width / 2, height / 2), angle, scale
    )
    return cv2.warpAffine(frame, matrix, (width, height))


class WorldForgeVideoTrack(VideoStreamTrack):
    def __init__(self):
        super().__init__()
        self.frame_files = sorted(FRAME_DIR.glob("*.jpg"))
        self.index = 0

        if not self.frame_files:
            raise RuntimeError(f"No JPG frames found in {FRAME_DIR}")

    async def recv(self):
        pts, time_base = await self.next_timestamp()

        path = self.frame_files[self.index]
        self.index = (self.index + 1) % len(self.frame_files)

        image = await asyncio.to_thread(cv2.imread, str(path))

        if image is None:
            raise RuntimeError(f"Could not read frame: {path}")

        image = apply_action(image, current_action)

        frame = av.VideoFrame.from_ndarray(image, format="bgr24")
        frame.pts = pts
        frame.time_base = time_base
        return frame


async def home(request):
    return web.json_response({
        "project": "WorldForge",
        "status": "running",
        "webrtc_endpoint": "/offer",
        "video_endpoint": "/video_feed",
        "action_endpoint": "/action",
        "current_action": current_action,
    })


async def set_action(request):
    global current_action

    try:
        data = await request.json()
        action = data.get("action", "IDLE")
    except Exception:
        return web.json_response(
            {"error": "Expected JSON containing an action"},
            status=400
        )

    if action not in ALLOWED_ACTIONS:
        return web.json_response(
            {"error": "Invalid action", "received": action},
            status=400
        )

    current_action = action
    print(f"Received action: {current_action}")

    return web.json_response({
        "status": "success",
        "current_action": current_action
    })


async def offer(request):
    params = await request.json()

    if not params.get("sdp") or params.get("type") != "offer":
        return web.json_response(
            {"error": "A valid WebRTC offer is required"},
            status=400
        )

    pc = RTCPeerConnection()
    peer_connections.add(pc)

    @pc.on("connectionstatechange")
    async def on_connectionstatechange():
        print("WebRTC connection:", pc.connectionState)
        if pc.connectionState in ("failed", "closed", "disconnected"):
            await pc.close()
            peer_connections.discard(pc)

    try:
        pc.addTrack(WorldForgeVideoTrack())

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
        print("WebRTC offer error:", error)

        return web.json_response(
            {"error": str(error)},
            status=500
        )


async def video_feed(request):
    response = web.StreamResponse(
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
        }
    )

    await response.prepare(request)
    frame_files = sorted(FRAME_DIR.glob("*.jpg"))

    if not frame_files:
        await response.write_eof()
        return response

    try:
        while True:
            for path in frame_files:
                image = await asyncio.to_thread(cv2.imread, str(path))

                if image is None:
                    continue

                image = apply_action(image, current_action)
                success, encoded = cv2.imencode(".jpg", image)

                if success:
                    await response.write(
                        b"--frame\r\n"
                        b"Content-Type: image/jpeg\r\n\r\n"
                        + encoded.tobytes()
                        + b"\r\n"
                    )

                await asyncio.sleep(1 / FPS)

    except (ConnectionResetError, asyncio.CancelledError):
        pass

    return response


async def cleanup(app):
    for pc in list(peer_connections):
        await pc.close()
    peer_connections.clear()


app = web.Application(middlewares=[cors_middleware])

app.router.add_get("/", home)
app.router.add_get("/video_feed", video_feed)
app.router.add_post("/action", set_action)
app.router.add_post("/offer", offer)

app.on_shutdown.append(cleanup)


if __name__ == "__main__":
    print("WorldForge WebRTC server starting...")
    web.run_app(app, host="0.0.0.0", port=8080)