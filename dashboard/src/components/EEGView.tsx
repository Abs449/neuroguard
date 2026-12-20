import { useEffect, useRef } from "react";

export interface EEGBuffer {
  data: Float32Array[]; // one ring buffer per channel
  write: number; // next write index
  fs: number;
  t: number; // stream time of the newest sample (s)
}

interface Props {
  buffer: React.MutableRefObject<EEGBuffer | null>;
  channels: string[];
  highlight: string[];
  alarm: boolean;
  seconds: number;
}

/** Scrolling multi-channel EEG trace, drawn on a canvas every animation frame. */
export default function EEGView({ buffer, channels, highlight, alarm, seconds }: Props) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const propsRef = useRef({ channels, highlight, alarm });
  propsRef.current = { channels, highlight, alarm };

  useEffect(() => {
    let frame = 0;
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const canvas = canvasRef.current;
      const buf = buffer.current;
      if (!canvas) return;
      const dpr = window.devicePixelRatio || 1;
      const { clientWidth: w, clientHeight: h } = canvas;
      if (canvas.width !== w * dpr || canvas.height !== h * dpr) {
        canvas.width = w * dpr;
        canvas.height = h * dpr;
      }
      const ctx = canvas.getContext("2d")!;
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
      ctx.clearRect(0, 0, w, h);
      const { channels: chans, highlight: hl, alarm: on } = propsRef.current;
      const labelW = 64;
      const rowH = h / Math.max(chans.length, 1);
      // grid: one line per second
      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      for (let s = 0; s <= seconds; s++) {
        const x = labelW + ((w - labelW) * s) / seconds;
        ctx.beginPath();
        ctx.moveTo(x, 0);
        ctx.lineTo(x, h);
        ctx.stroke();
      }
      ctx.font = "11px ui-monospace, Consolas, monospace";
      chans.forEach((ch, i) => {
        const y0 = rowH * (i + 0.5);
        const hot = hl.includes(ch);
        ctx.fillStyle = hot ? "#ff8a80" : "#8b9bb4";
        ctx.fillText(ch, 6, y0 + 4);
        if (!buf) return;
        const arr = buf.data[i];
        const n = arr.length;
        ctx.strokeStyle = hot && on ? "#ff6b6b" : hot ? "#ffb3ab" : "#4fd1c5";
        ctx.lineWidth = hot ? 1.3 : 1;
        ctx.beginPath();
        for (let k = 0; k < n; k++) {
          const v = arr[(buf.write + k) % n];
          const x = labelW + ((w - labelW) * k) / (n - 1);
          const y = y0 - Math.max(-3, Math.min(3, v)) * rowH * 0.16;
          if (k === 0) ctx.moveTo(x, y);
          else ctx.lineTo(x, y);
        }
        ctx.stroke();
      });
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [buffer, seconds]);

  return <canvas ref={canvasRef} className={`eeg ${alarm ? "eeg-alarm" : ""}`} />;
}
