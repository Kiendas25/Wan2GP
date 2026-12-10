#!/usr/bin/env python3
"""2D short-form (YouTube Shorts) generation agent for WanGP.

This agent wraps the WanGP Python API (`shared.api`) to produce vertical
9:16 2D-styled short videos suitable for YouTube Shorts / Reels / TikTok.

It exposes only the settings that actually matter for text-to-video
generation and fills every other WanGP setting from the model defaults.

Example
-------
    python youtube_shorts_agent.py \
        --topic "a cheerful robot learning to paint" \
        --style cartoon \
        --duration 5 \
        --quality fast

    # or from Python
    from youtube_shorts_agent import ShortsAgent
    agent = ShortsAgent(quality="fast")
    result = agent.generate("a cheerful robot learning to paint", style="cartoon")
    print(result.generated_files)
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

# --------------------------------------------------------------------------- #
# Essential generation keys
#
# WanGP accepts ~100 settings (see models/_settings.json), but only a small
# subset drives a plain text-to-video generation. Everything below is inherited
# from the selected model's defaults; we override just what matters for Shorts.
# --------------------------------------------------------------------------- #
ESSENTIAL_KEYS = (
    "model_type",          # required: WanGP model id (e.g. "t2v_1.3B")
    "prompt",              # required: what to generate
    "negative_prompt",     # what to avoid
    "image_mode",          # 0 = video/audio, 1 = image, 2 = inpainting
    "resolution",          # "WIDTHxHEIGHT", vertical for Shorts (9:16)
    "video_length",        # number of frames
    "force_fps",           # output FPS ("" = model default, or "24"/"30")
    "num_inference_steps", # denoising steps (quality vs speed)
    "guidance_scale",      # prompt adherence (CFG)
    "flow_shift",          # flow-matching shift scale
    "seed",                # -1 = random
    "sliding_window_size",    # frames per window (for longer clips)
    "sliding_window_overlap", # overlap between windows
    "activated_loras",     # optional style LoRAs
    "loras_multipliers",   # LoRA strengths
)

# Vertical 9:16 resolutions available in WanGP (see shared/resolutions.py).
VERTICAL_RESOLUTIONS = {
    "1080p": "1088x1920",
    "720p": "720x1280",
    "540p": "544x960",
    "480p": "480x832",
    "384p": "384x672",
}

# 2D style presets: prompt prefix/suffix + matching negative prompt.
STYLE_PRESETS = {
    "cartoon": {
        "prefix": "2D cartoon animation, flat colors, bold clean outlines,",
        "suffix": "vibrant playful colors, smooth 2D motion, high quality",
    },
    "anime": {
        "prefix": "2D anime style, cel shading, detailed line art,",
        "suffix": "expressive characters, dynamic 2D animation, studio quality",
    },
    "flat": {
        "prefix": "flat vector illustration, minimal 2D motion graphics,",
        "suffix": "clean geometric shapes, pastel palette, modern flat design",
    },
    "comic": {
        "prefix": "2D comic book style, ink outlines, halftone shading,",
        "suffix": "dramatic panels, saturated colors, graphic novel aesthetic",
    },
}

DEFAULT_NEGATIVE = (
    "photorealistic, 3d render, live action, blurry, low quality, distorted, "
    "extra limbs, watermark, text artifacts, jpeg artifacts, flickering"
)

# Quality presets map to model choice + step count. Fast presets rely on
# distilled/light models; "hq" uses the full 14B model.
QUALITY_PRESETS = {
    "fast": {"model_type": "t2v_1.3B", "num_inference_steps": 20, "guidance_scale": 5.0},
    "balanced": {"model_type": "ltxv_distilled", "num_inference_steps": 6, "guidance_scale": 3.0},
    "hq": {"model_type": "t2v", "num_inference_steps": 30, "guidance_scale": 5.0},
}


@dataclass
class ShortsConfig:
    """Resolved configuration for a Shorts generation."""

    quality: str = "fast"
    resolution_tier: str = "720p"
    duration_seconds: float = 5.0
    fps: int = 24
    seed: int = -1
    loras: list[str] = field(default_factory=list)
    loras_multipliers: str = ""

    def resolution(self) -> str:
        if self.resolution_tier not in VERTICAL_RESOLUTIONS:
            raise ValueError(
                f"Unknown resolution tier {self.resolution_tier!r}; "
                f"choose from {sorted(VERTICAL_RESOLUTIONS)}"
            )
        return VERTICAL_RESOLUTIONS[self.resolution_tier]

    def video_length(self) -> int:
        # WanGP video models expect (4*k + 1) frames; round to nearest valid count.
        raw = int(round(self.duration_seconds * self.fps))
        return max(5, ((raw - 1) // 4) * 4 + 1)


class ShortsAgent:
    """Generate 2D vertical short-form videos with WanGP."""

    def __init__(
        self,
        quality: str = "fast",
        root: Optional[Path] = None,
        output_dir: Optional[Path] = None,
        attention: str = "sdpa",
        profile: int = 4,
    ):
        if quality not in QUALITY_PRESETS:
            raise ValueError(
                f"Unknown quality {quality!r}; choose from {sorted(QUALITY_PRESETS)}"
            )
        self.quality = quality
        self.root = Path(root) if root else Path(__file__).resolve().parent
        self.output_dir = Path(output_dir) if output_dir else None
        self._attention = attention
        self._profile = profile
        self._session = None

    def _get_session(self):
        if self._session is None:
            from shared.api import init  # imported lazily; needs the WanGP runtime

            self._session = init(
                root=self.root,
                output_dir=self.output_dir,
                cli_args=["--attention", self._attention, "--profile", str(self._profile)],
                console_output=True,
            )
        return self._session

    def build_prompt(self, topic: str, style: str) -> str:
        if style not in STYLE_PRESETS:
            raise ValueError(
                f"Unknown style {style!r}; choose from {sorted(STYLE_PRESETS)}"
            )
        preset = STYLE_PRESETS[style]
        return f"{preset['prefix']} {topic.strip()}, {preset['suffix']}"

    def build_settings(
        self,
        topic: str,
        style: str = "cartoon",
        config: Optional[ShortsConfig] = None,
    ) -> dict:
        cfg = config or ShortsConfig(quality=self.quality)
        preset = QUALITY_PRESETS[self.quality]
        settings = {
            "model_type": preset["model_type"],
            "prompt": self.build_prompt(topic, style),
            "negative_prompt": DEFAULT_NEGATIVE,
            "image_mode": 0,
            "resolution": cfg.resolution(),
            "video_length": cfg.video_length(),
            "force_fps": str(cfg.fps),
            "num_inference_steps": preset["num_inference_steps"],
            "guidance_scale": preset["guidance_scale"],
            "seed": cfg.seed,
            "sliding_window_size": 81,
            "sliding_window_overlap": 5,
        }
        if cfg.loras:
            settings["activated_loras"] = cfg.loras
            settings["loras_multipliers"] = cfg.loras_multipliers
        return settings

    def generate(
        self,
        topic: str,
        style: str = "cartoon",
        config: Optional[ShortsConfig] = None,
        show_progress: bool = True,
    ):
        settings = self.build_settings(topic, style, config)
        session = self._get_session()
        job = session.submit_task(settings)

        if show_progress:
            for event in job.events.iter(timeout=0.2):
                if event.kind == "progress":
                    p = event.data
                    print(f"  {p.phase} {p.progress}% step {p.current_step}/{p.total_steps}")
                elif event.kind == "stream":
                    print(f"  [{event.data.stream}] {event.data.text}")

        result = job.result()
        if not result.success:
            for error in result.errors:
                print(f"ERROR: {error.message}")
        return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Generate 2D vertical short-form videos (YouTube Shorts) with WanGP."
    )
    parser.add_argument("--topic", required=True, help="What the short should be about.")
    parser.add_argument(
        "--style", default="cartoon", choices=sorted(STYLE_PRESETS),
        help="2D visual style preset.",
    )
    parser.add_argument(
        "--quality", default="fast", choices=sorted(QUALITY_PRESETS),
        help="Speed/quality tradeoff (selects model + steps).",
    )
    parser.add_argument(
        "--resolution", default="720p", choices=sorted(VERTICAL_RESOLUTIONS),
        help="Vertical 9:16 resolution tier.",
    )
    parser.add_argument("--duration", type=float, default=5.0, help="Duration in seconds.")
    parser.add_argument("--fps", type=int, default=24, help="Output frames per second.")
    parser.add_argument("--seed", type=int, default=-1, help="Seed (-1 = random).")
    parser.add_argument("--root", default=None, help="Path to the WanGP install (defaults to this repo).")
    parser.add_argument("--output-dir", default=None, help="Where to write generated videos.")
    parser.add_argument(
        "--dry-run", action="store_true",
        help="Print the resolved settings without loading the model or generating.",
    )
    args = parser.parse_args()

    config = ShortsConfig(
        quality=args.quality,
        resolution_tier=args.resolution,
        duration_seconds=args.duration,
        fps=args.fps,
        seed=args.seed,
    )
    agent = ShortsAgent(
        quality=args.quality,
        root=Path(args.root) if args.root else None,
        output_dir=Path(args.output_dir) if args.output_dir else None,
    )
    settings = agent.build_settings(args.topic, args.style, config)

    print("Resolved WanGP settings:")
    for key in ESSENTIAL_KEYS:
        if key in settings:
            print(f"  {key}: {settings[key]!r}")

    if args.dry_run:
        return 0

    result = agent.generate(args.topic, args.style, config)
    if result.success:
        print("\nGenerated files:")
        for path in result.generated_files:
            print(f"  {path}")
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
