
import { useEffect, useRef, useState } from "react";

export default function WorldCanvas() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const [status, setStatus] = useState("Connecting");
  const [action, setAction] = useState("IDLE");

  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const video = new Image();
    video.crossOrigin = "anonymous";

    let running = true;
    let animationId = 0;

    video.onload = () => setStatus("Connected");
    video.onerror = () => setStatus("Disconnected");

    // Connect to the Python video stream with a fresh URL
    video.src = `http://localhost:8080/video_feed?t=${Date.now()}`;

    const draw = () => {
      if (!running) return;

      if (video.complete && video.naturalWidth > 0) {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      }

      animationId = requestAnimationFrame(draw);
    };

    draw();

    const handleKeyDown = (event: KeyboardEvent) => {
      const keys: Record<string, string> = {
        w: "MOVE_FORWARD",
        a: "TURN_LEFT",
        d: "TURN_RIGHT",
        s: "MOVE_BACKWARD"
      };

      const selected = keys[event.key.toLowerCase()];

      if (selected) {
        event.preventDefault();
        setAction(selected);
      }
    };

    const handleKeyUp = () => setAction("IDLE");

    window.addEventListener("keydown", handleKeyDown);
    window.addEventListener("keyup", handleKeyUp);

    return () => {
      running = false;
      cancelAnimationFrame(animationId);
      video.src = "";

      window.removeEventListener("keydown", handleKeyDown);
      window.removeEventListener("keyup", handleKeyUp);
    };
  }, []);

  return (
    <main
      style={{
        padding: 24,
        fontFamily: "Arial",
        color: "#fff",
        background: "#181818",
        minHeight: "100vh"
      }}
    >
      <h1>WorldForge Live Sandbox</h1>

      <p>
        Connection status: <strong>{status}</strong>
      </p>

      <p>
        Current action: <strong>{action}</strong>
      </p>

      <p>Controls: W = Forward | A = Left | S = Backward | D = Right</p>

      <canvas
        ref={canvasRef}
        width={640}
        height={480}
        style={{
          width: "100%",
          maxWidth: 800,
          background: "#111",
          border: "2px solid #555"
        }}
      />
    </main>
  );
}
