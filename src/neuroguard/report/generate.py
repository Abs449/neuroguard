"""Doctor-style session summary report (HTML; use the browser's Print -> Save as PDF)."""

from __future__ import annotations

import datetime as dt

from jinja2 import Environment, PackageLoader, select_autoescape

_env = Environment(loader=PackageLoader("neuroguard.report", "templates"), autoescape=select_autoescape())


def _fmt_t(s: float | None) -> str:
    if s is None:
        return "-"
    s = int(round(s))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def _timeline_svg(scores, events, annotated, threshold, duration, width=900, height=180) -> str:
    if not scores or not duration:
        return ""
    pad_l, pad_b, pad_t = 40, 24, 10
    w, h = width - pad_l - 10, height - pad_b - pad_t

    def x(t):
        return pad_l + w * t / duration

    def y(p):
        return pad_t + h * (1 - p)

    step = max(1, len(scores) // 1500)
    pts = " ".join(f"{x(t):.1f},{y(p):.1f}" for t, p in scores[::step])
    parts = [f'<svg viewBox="0 0 {width} {height}" xmlns="http://www.w3.org/2000/svg" class="timeline">']
    for s, e in annotated:
        if s < duration:
            parts.append(f'<rect x="{x(s):.1f}" y="{pad_t}" width="{max(x(min(e, duration)) - x(s), 2):.1f}" '
                         f'height="{h}" fill="#f2c94c" opacity="0.35"/>')
    for ev in events:
        parts.append(f'<line x1="{x(ev["alarm_t"]):.1f}" x2="{x(ev["alarm_t"]):.1f}" y1="{pad_t}" '
                     f'y2="{pad_t + h}" stroke="#d64545" stroke-width="2"/>')
    parts.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{y(threshold):.1f}" y2="{y(threshold):.1f}" '
                 f'stroke="#888" stroke-dasharray="4 4"/>')
    parts.append(f'<polyline points="{pts}" fill="none" stroke="#2f6fde" stroke-width="1.2"/>')
    parts.append(f'<line x1="{pad_l}" x2="{pad_l + w}" y1="{pad_t + h}" y2="{pad_t + h}" stroke="#333"/>')
    for frac in (0, 0.25, 0.5, 0.75, 1):
        parts.append(f'<text x="{x(duration * frac):.1f}" y="{height - 6}" font-size="11" text-anchor="middle">'
                     f'{_fmt_t(duration * frac)}</text>')
    for p in (0, 0.5, 1):
        parts.append(f'<text x="{pad_l - 6}" y="{y(p) + 4:.1f}" font-size="11" text-anchor="end">{p:.1f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def render_report(session: dict, model_info: dict) -> str:
    events = session["events"]
    annotated = [tuple(a) for a in session["annotated"]]
    duration = session.get("duration_s") or (session["scores"][-1][0] if session["scores"] else 0)
    rows = []
    matched = set()
    for ev in events:
        hit = next((i for i, (s, e) in enumerate(annotated) if s - 10 <= ev["alarm_t"] <= e + 30), None)
        if hit is not None:
            matched.add(hit)
        rows.append({
            "alarm": _fmt_t(ev["alarm_t"]),
            "start": _fmt_t(ev["start_t"]),
            "duration": f'{(ev["end_t"] or ev["alarm_t"]) - ev["start_t"]:.0f} s',
            "peak": f'{ev["peak_prob"]:.2f}',
            "channels": ", ".join(ev["top_channels"]),
            "match": ("annotated seizure, latency "
                      f'{ev["alarm_t"] - annotated[hit][0]:.0f} s') if hit is not None else
                     ("no annotation" if not annotated else "possible false alarm"),
        })
    in_range = [a for a in annotated if a[0] < duration]
    return _env.get_template("report.html").render(
        session=session,
        model=model_info,
        generated=dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        started=dt.datetime.fromtimestamp(session["started_at"]).strftime("%Y-%m-%d %H:%M"),
        duration=_fmt_t(duration),
        rows=rows,
        n_annotated=len(in_range),
        n_matched=len(matched),
        timeline=_timeline_svg(session["scores"], events, in_range, session["threshold"], duration),
    )
