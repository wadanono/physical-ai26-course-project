"""Run scripts/rollout.py unchanged and also save camera pictures for the report.

    source scripts/sim_env.sh
    FRAMES_DIR=results/frames_<name> python my_scripts/rollout_frames.py <the options of scripts/rollout.py>

rollout.py is read and run as it is, with one extra line after the policy call that saves the front and wrist
cameras side by side every FRAMES_EVERY steps (default 240 = 4 s). Actions and results are not touched.
"""

import os
import sys
from pathlib import Path

_SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "rollout.py"
_ANCHOR = "actions = policy.get_action(policy_obs_dict).to(env.device)\n"


class _FrameSaver:
    def __init__(self):
        self.out = Path(os.environ.get("FRAMES_DIR", "results/frames"))
        self.every = int(os.environ.get("FRAMES_EVERY", "240"))
        self.out.mkdir(parents=True, exist_ok=True)
        self.episode, self.step = None, 0

    def __call__(self, obs, episode):
        from PIL import Image

        if episode != self.episode:
            self.episode, self.step = episode, 0
        if self.step % self.every == 0:
            views = []
            for name in ("front", "wrist"):
                image = obs[name][0].detach().cpu()
                if image.is_floating_point():
                    image = image * 255 if float(image.max()) <= 1.0 else image
                views.append(Image.fromarray(image.clamp(0, 255).byte().numpy()[..., :3]))
            sheet = Image.new("RGB", (sum(v.width for v in views), views[0].height))
            x = 0
            for view in views:
                sheet.paste(view, (x, 0))
                x += view.width
            sheet.save(self.out / f"ep{episode + 1:02d}_step{self.step:04d}.jpg", quality=92)
        self.step += 1


def instrumented_source() -> str:
    source = _SCRIPT.read_text()
    if source.count(_ANCHOR) != 1:
        raise SystemExit("scripts/rollout.py changed: the line to hook was not found exactly once")
    indent = source[: source.index(_ANCHOR)].rsplit("\n", 1)[1]
    return source.replace(_ANCHOR, _ANCHOR + indent + '_save_frame(obs_dict["policy"], episodes_done)\n')


if __name__ == "__main__":
    sys.argv[0] = str(_SCRIPT)
    sys.path[0] = str(_SCRIPT.parent)
    __file__ = str(_SCRIPT)
    _save_frame = _FrameSaver()
    exec(compile(instrumented_source(), str(_SCRIPT), "exec"), globals())
