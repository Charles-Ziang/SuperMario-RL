"""Compare V5 and V6 through real Tab events, including two controller ablations."""
import argparse
import csv
import os
from collections import Counter
from pathlib import Path
from time import perf_counter

if __name__ == "__main__":
    os.environ.update(SDL_VIDEODRIVER="dummy", SDL_AUDIODRIVER="dummy",
                      KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="1")

import pygame as pg
import torch

from data.ai_controller import InGameAIController
from .takeover import INPUTS, ROOT, V5, V6, checkpoint, disturbed, environment, reference_states

VARIANTS = {"v5": (V5, False), "v6_weights": (V6, False),
            "v5_controller6": (V5, True), "v6": (V6, True)}


def trial(env, group, frame=-1, key="idle", duration=0, snapshot=None):
    env.reset(snapshot=snapshot)
    ctl = env.control
    ai = ctl.ai_controller
    ai.reset_macro()
    ai.enabled = False
    ai.interventions = 0
    ctl.handle_hotkey(pg.K_TAB)
    if not ai.enabled:
        raise RuntimeError("Missing model")
    switch = frame + duration if snapshot is None and frame >= 0 else 0
    status = "timeout"
    start_x = env.level.mario.rect.x
    worst_ms = 0.
    for i in range(3600):
        if group == "right24" and i == frame:
            ctl.handle_hotkey(pg.K_TAB)
        if group == "toggle" and i == switch:
            ctl.handle_hotkey(pg.K_TAB)
        if group in ("right24", "toggle") and i == switch:
            ctl.handle_hotkey(pg.K_TAB)
            start_x = env.level.mario.rect.x
        before = perf_counter()
        ctl.step_frame(INPUTS[key])
        worst_ms = max(worst_ms, (perf_counter() - before) * 1000)
        if env._is_cleared() or env._is_dead() or env.level.done:
            status = "clear" if env._is_cleared() else "dead"
            if i < switch:
                status = "before_handoff"
            break
    return dict(group=group, frame=frame, key=key, duration=duration, start_x=start_x,
                end_x=env.level.mario.rect.x, status=status, frames=i+1,
                survived_3s=int(status == "clear" or i-switch+1 >= 180),
                interventions=ai.interventions, worst_step_ms=round(worst_ms, 2))


def benchmark(level, variant, count, out):
    env = environment(level)
    states = reference_states(env)
    random_cases = disturbed(env, states[::5], count, 20261217)
    weights, enhanced = VARIANTS[variant]
    ai = InGameAIController(checkpoint(level, weights), device="cpu")
    if variant not in ("v5", "v6"):
        ai.controller_override = enhanced
    env.control.ai_controller = ai
    cases = [("clean",)]
    cases.extend(("toggle", t+24) for t in range(0, 600, 60))
    cases.extend(("right24", t, "right", 24) for t in range(0, 600, 60))
    cases.extend(("snapshot", *case) for case in random_cases)
    out.mkdir(parents=True, exist_ok=True)
    totals = Counter()
    with (out / f"{level}_{variant}.csv").open("w", newline="", encoding="utf8") as stream:
        for index, case in enumerate(cases):
            result = trial(env, *case)
            if not index:
                log = csv.DictWriter(stream, fieldnames=list(result))
                log.writeheader()
            log.writerow(result)
            stream.flush()
            totals[(result["group"], result["status"])] += 1
    print(level, variant, totals, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--level", choices=V5)
    parser.add_argument("--variant", choices=VARIANTS)
    parser.add_argument("--count", type=int, default=32)
    parser.add_argument("--out", type=Path, default=ROOT / "rl_runs" / "recheck",
                        help="Directory for new results (default: rl_runs/recheck)")
    args = parser.parse_args()
    torch.set_num_threads(1)
    for name in [args.level] if args.level else V5:
        for version in [args.variant] if args.variant else VARIANTS:
            benchmark(name, version, args.count, args.out)
