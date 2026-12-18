import { useEffect, useRef, useState } from "react";

const SERVER = "http://localhost:8080";

const KEY_ACTIONS: Record<string, string> = {
  w: "MOVE_FORWARD",
  a: "TURN_LEFT",
  s: "MOVE_BACKWARD",
  d: "TURN_RIGHT",
};

export default function WorldCanvas() {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const videoRef = useRef<HTMLVideoElement>(null);
  const [status, setStatus] = useState("Connecting...");
  const [action, setAction] = useState("IDLE");

  useEffect(() => {
    let active = true;
    let animationId = 0;
    let lastAction = "IDLE";

    const canvas = canvasRef.current;
    const video = videoRef.current;
    if (!canvas || !video) return;

    const ctx = canvas.getContext("2d");
    if (!ctx) return;

    const sendAction = async (nextAction: string) => {
      if (lastAction === nextAction) return;
      lastAction = nextAction;
      setAction(nextAction);

      try {
        await fetch(`${SERVER}/action`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ action: nextAction }),
        });
      } catch (error) {
        console.error("Action error:", error);
      }
    };

    const pc = new RTCPeerConnection();

    pc.addTransceiver("video", { direction: "recvonly" });

    pc.ontrack = (event) => {
      video.srcObject = event.streams[0];
      video.play().catch(console.error);
    };

    pc.onconnectionstatechange = () => {
      if (!active) return;
      setStatus(pc.connectionState);
    };

    const connect = async () => {
      try {
        const offer = await pc.createOffer();
        await pc.setLocalDescription(offer);

        // Wait for ICE candidates before sending the offer.
        await new Promise<void>((resolve) => {
          if (pc.iceGatheringState === "complete") {
            resolve();
            return;
          }

          const check = () => {
            if (pc.iceGatheringState === "complete") {
              pc.removeEventListener("icegatheringstatechange", check);
              resolve();
            }
          };

          pc.addEventListener("icegatheringstatechange", check);
        });

        const response = await fetch(`${SERVER}/offer`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            sdp: pc.localDescription?.sdp,
            type: pc.localDescription?.type,
          }),
        });

        if (!response.ok) {
          throw new Error(await response.text());
        }

        await pc.setRemoteDescription(await response.json());
      } catch (error) {
        console.error("WebRTC error:", error);
        if (active) setStatus("Connection failed");
      }
    };

    const draw = () => {
      if (!active) return;

      if (video.readyState >= 2) {
        ctx.drawImage(video, 0, 0, canvas.width, canvas.height);
      }

      animationId = requestAnimationFrame(draw);
    };

    const keyDown = (event: KeyboardEvent) => {
      const selected = KEY_ACTIONS[event.key.toLowerCase()];
      if (selected) {
        event.preventDefault();
        void sendAction(selected);
      }
    };

    const keyUp = (event: KeyboardEvent) => {
      if (KEY_ACTIONS[event.key.toLowerCase()]) {
        void sendAction("IDLE");
      }
    };

    const resetAction = () => void sendAction("IDLE");

    window.addEventListener("keydown", keyDown);
    window.addEventListener("keyup", keyUp);
    window.addEventListener("blur", resetAction);

    void connect();
    draw();

    return () => {
      active = false;
      cancelAnimationFrame(animationId);
      window.removeEventListener("keydown", keyDown);
      window.removeEventListener("keyup", keyUp);
      window.removeEventListener("blur", resetAction);
      video.srcObject = null;
      pc.close();
    };
  }, []);

  return (
    <main style={{ padding: 24, fontFamily: "Arial", color: "white", background: "#181818", minHeight: "100vh" }}>
      <h1>WorldForge Live Sandbox</h1>
      <p>Connection status: <strong>{status}</strong></p>
      <p>Current action: <strong>{action}</strong></p>
      <p>Controls: W = Forward | A = Left | S = Backward | D = Right</p>

      <video ref={videoRef} autoPlay playsInline muted style={{ display: "none" }} />

      <canvas
        ref={canvasRef}
        width={640}
        height={480}
        style={{ width: "100%", maxWidth: 800, background: "#111", border: "2px solid #555" }}
      />
    </main>
  );
}