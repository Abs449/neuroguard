import { useEffect, useRef } from "react";

export interface Score {
  t: number;
  prob: number;
  smoothed: number;
  alarm: boolean;
}

interface Props {
  scores: React.MutableRefObject<Score[]>;
  threshold: number;
  seizures: [number, number][];
  loopS: number | null;
  windowS: number;
}

/** Seizure probability over the last `windowS` seconds, with threshold, alarms and annotated seizures. */
export default function RiskChart({ scores, threshold, seizures, loopS, windowS }: Props) {
  const ref = useRef<HTMLCanvasElement>(null);
  const propsRef = useRef({ threshold, seizures, loopS });
  propsRef.current = { threshold, seizures, loopS };

  useEffect(() => {
    let frame = 0;
    const draw = () => {
      frame = requestAnimationFrame(draw);
      const canvas = ref.current;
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
      const { threshold: thr, seizures: sz, loopS: loop } = propsRef.current;
      const data = scores.current;
      const tEnd = data.length ? data[data.length - 1].t : windowS;
      const tStart = Math.max(0, tEnd - windowS);
      const padL = 34, padB = 18, padT = 8;
      const pw = w - padL - 8, ph = h - padB - padT;
      const X = (t: number) => padL + ((t - tStart) / windowS) * pw;
      const Y = (p: number) => padT + (1 - p) * ph;

      // annotated seizures (ground truth from the recording, if any)
      ctx.fillStyle = "rgba(242, 201, 76, 0.18)";
      const reps = loop ? Math.ceil(tEnd / loop) + 1 : 1;
      for (let r = 0; r < reps; r++) {
        for (const [s, e] of sz) {
          const a = s + (loop ?? 0) * r, b = e + (loop ?? 0) * r;
          if (b < tStart || a > tEnd) continue;
          ctx.fillRect(X(Math.max(a, tStart)), padT, X(Math.min(b, tEnd)) - X(Math.max(a, tStart)), ph);
        }
      }
      // axes and gridlines
      ctx.strokeStyle = "rgba(255,255,255,0.08)";
      ctx.fillStyle = "#8b9bb4";
      ctx.font = "11px system-ui, sans-serif";
      for (const p of [0, 0.5, 1]) {
        ctx.beginPath();
        ctx.moveTo(padL, Y(p));
        ctx.lineTo(padL + pw, Y(p));
        ctx.stroke();
        ctx.fillText(p.toFixed(1), 6, Y(p) + 4);
      }
      for (let t = Math.ceil(tStart / 30) * 30; t <= tEnd; t += 30) {
        const m = Math.floor(t / 60), s = Math.round(t % 60);
        ctx.fillText(`${m}:${String(s).padStart(2, "0")}`, X(t) - 12, h - 4);
      }
      // threshold
      ctx.setLineDash([5, 5]);
      ctx.strokeStyle = "#c0c8d8";
      ctx.beginPath();
      ctx.moveTo(padL, Y(thr));
      ctx.lineTo(padL + pw, Y(thr));
      ctx.stroke();
      ctx.setLineDash([]);
      // raw probability (faint) and smoothed (bold)
      const visible = data.filter((d) => d.t >= tStart);
      const line = (key: "prob" | "smoothed", color: string, width: number) => {
        ctx.strokeStyle = color;
        ctx.lineWidth = width;
        ctx.beginPath();
        visible.forEach((d, i) => (i ? ctx.lineTo(X(d.t), Y(d[key])) : ctx.moveTo(X(d.t), Y(d[key]))));
        ctx.stroke();
      };
      line("prob", "rgba(79, 209, 197, 0.35)", 1);
      line("smoothed", "#4fd1c5", 2);
      ctx.lineWidth = 1;
      // alarms
      ctx.fillStyle = "#ff6b6b";
      for (const d of visible) {
        if (!d.alarm) continue;
        ctx.beginPath();
        ctx.moveTo(X(d.t), padT);
        ctx.lineTo(X(d.t) - 5, padT - 2 + 10);
        ctx.lineTo(X(d.t) + 5, padT - 2 + 10);
        ctx.fill();
        ctx.fillRect(X(d.t) - 0.75, padT, 1.5, ph);
      }
    };
    draw();
    return () => cancelAnimationFrame(frame);
  }, [scores, windowS]);

  return <canvas ref={ref} className="risk" />;
}
