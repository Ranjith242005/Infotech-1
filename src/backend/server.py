
import asyncio
from pathlib import Path

import cv2
from aiohttp import web

BASE_DIR = Path(__file__).resolve().parents[2]
FRAME_DIR = BASE_DIR / "data" / "processed" / "worldforge_frames"

FPS = 10
current_action = "IDLE"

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


async def home(request):
    return web.json_response({
        "project": "WorldForge",
        "status": "running",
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


def apply_action(frame, action):
    height, width = frame.shape[:2]

    if action == "MOVE_FORWARD":
        matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2), 0, 1.12
        )
        frame = cv2.warpAffine(frame, matrix, (width, height))

    elif action == "MOVE_BACKWARD":
        matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2), 0, 0.90
        )
        frame = cv2.warpAffine(frame, matrix, (width, height))

    elif action == "TURN_LEFT":
        matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2), 8, 1.0
        )
        frame = cv2.warpAffine(frame, matrix, (width, height))

    elif action == "TURN_RIGHT":
        matrix = cv2.getRotationMatrix2D(
            (width / 2, height / 2), -8, 1.0
        )
        frame = cv2.warpAffine(frame, matrix, (width, height))

    return frame


async def video_feed(request):
    response = web.StreamResponse(
        headers={
            "Content-Type": "multipart/x-mixed-replace; boundary=frame",
            "Cache-Control": "no-cache",
            "Access-Control-Allow-Origin": "*",
        }
    )

    # CORS header is now set BEFORE the stream starts.
    await response.prepare(request)

    frame_files = sorted(FRAME_DIR.glob("*.jpg"))

    if not frame_files:
        await response.write_eof()
        return response

    try:
        while True:
            for path in frame_files:
                image = cv2.imread(str(path))

                if image is None:
                    continue

                image = apply_action(image.copy(), current_action)

                success, encoded = cv2.imencode(".jpg", image)

                if not success:
                    continue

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


app = web.Application(middlewares=[cors_middleware])

app.router.add_get("/", home)
app.router.add_get("/video_feed", video_feed)
app.router.add_post("/action", set_action)


if __name__ == "__main__":
    print("WorldForge video server starting...")
    web.run_app(app, host="0.0.0.0", port=8080)
