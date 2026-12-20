"""Publish a recording as a live Lab Streaming Layer (LSL) EEG stream, as a headset would.

    neuroguard-replay --patient chb01 --recording chb01_03 --start 2900 --speed 1
    neuroguard-replay --synthetic                      # no data needed

Then start a session in the dashboard with source "LSL" (or POST /api/session/start {"source": "lsl"}).
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import numpy as np

from neuroguard.config import add_config_arg, config_from_args


def publish(x: np.ndarray, fs: float, channels: list[str], name: str, speed: float, loop: bool,
            chunk_s: float = 0.0625) -> None:
    from pylsl import StreamInfo, StreamOutlet

    info = StreamInfo(name, "EEG", len(channels), fs, "float32", f"neuroguard-{name}")
    chans = info.desc().append_child("channels")
    for ch in channels:
        c = chans.append_child("channel")
        c.append_child_value("label", ch)
        c.append_child_value("unit", "z-score")
        c.append_child_value("type", "EEG")
    outlet = StreamOutlet(info, chunk_size=int(fs * chunk_s))
    step = int(fs * chunk_s)
    print(f"Streaming '{name}': {len(channels)} ch @ {fs} Hz, {x.shape[1] / fs / 60:.1f} min, speed {speed}x. Ctrl+C to stop.")
    t_next = time.perf_counter()
    pos = 0
    try:
        while True:
            if pos >= x.shape[1]:
                if not loop:
                    break
                pos = 0
            outlet.push_chunk(np.ascontiguousarray(x[:, pos : pos + step].T, dtype=np.float32).tolist())
            pos += step
            t_next += chunk_s / speed
            time.sleep(max(0.0, t_next - time.perf_counter()))
    except KeyboardInterrupt:
        pass
    print("Stream closed.")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_config_arg(parser)
    parser.add_argument("--patient")
    parser.add_argument("--recording")
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--start", type=float, default=0.0, help="Start offset in seconds")
    parser.add_argument("--speed", type=float, default=1.0)
    parser.add_argument("--name", default="NeuroGuardEEG")
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--loop", action="store_true")
    args = parser.parse_args(argv)
    cfg = config_from_args(args)
    if args.synthetic:
        from neuroguard.serving.sources import synthetic_source

        src = synthetic_source(cfg["signal"]["channels"], float(cfg["signal"]["target_fs"]))
        print(f"Synthetic seizures at (s): {src.seizures}")
        publish(src.x, src.fs, src.channels, args.name, args.speed, loop=True)
        return
    if not (args.patient and args.recording):
        parser.error("--patient and --recording are required (or use --synthetic)")
    from neuroguard.data.store import load_meta, load_signal

    pdir = Path(args.data_dir or cfg["paths"]["processed_dir"]) / args.patient
    meta = load_meta(pdir)
    rec = next(r for r in meta.recordings if r.name == args.recording)
    print(f"Annotated seizures in this recording (s): {rec.seizures}")
    x = load_signal(pdir, args.recording)[:, int(args.start * meta.fs):]
    publish(x, meta.fs, meta.channels, args.name, args.speed, args.loop)


if __name__ == "__main__":
    main()
