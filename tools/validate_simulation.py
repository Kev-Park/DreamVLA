"""Bounded, weight-free simulator startup check in the installed runtime.

Run with the simulation interpreter, --headless --device cuda:0 --info.
The caller must review GPU/account capacity and apply an external timeout.
"""
import argparse
import faulthandler
import json
import sys


def main():
    faulthandler.enable()
    print("VALIDATION_STAGE interpreter " + sys.executable, flush=True)
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=3)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if not 1 <= args.steps <= 100:
        parser.error("--steps must be between 1 and 100")
    print("VALIDATION_STAGE app_imported", flush=True)
    launcher = AppLauncher(args, multi_gpu=False)
    app = launcher.app
    print("VALIDATION_STAGE app_constructed", flush=True)
    sim = None
    try:
        import carb.tokens
        import isaaclab
        import isaaclab.sim as sim_utils
        import isaacsim
        import torch

        sim = sim_utils.SimulationContext(
            sim_utils.SimulationCfg(dt=0.01, device=args.device)
        )
        sim.reset()
        for _ in range(args.steps):
            sim.step(render=False)
        tokens = carb.tokens.get_tokens_interface()
        report = {
            "steps": args.steps,
            "python": sys.executable,
            "isaaclab": isaaclab.__file__,
            "isaacsim": isaacsim.__file__,
            "torch": torch.__version__,
            "kit_cache": tokens.resolve("${cache}"),
            "kit_data": tokens.resolve("${data}"),
            "scope": "Empty-stage physics startup only; no task, model or success evaluation",
        }
        print("FRESH_KIT_EMPTY_STAGE_PASS " + json.dumps(report), flush=True)
    finally:
        if sim is not None:
            # Release the context's timeline subscription before app shutdown.
            # A stopped timeline is otherwise handled as an interactive pause.
            sim.clear_all_callbacks()
            sim.clear_instance()
        app.close(wait_for_replicator=False)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
