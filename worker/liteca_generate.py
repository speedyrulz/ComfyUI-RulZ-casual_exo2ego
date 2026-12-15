#!/usr/bin/env python
"""Upstream's `generate()` with LiteCa feature caching (arXiv 2612.06318), as its own process.

`run.py generate --liteca paper` starts this script in place of `casual_exo2ego.inference`, with the same
interpreter, folder, environment and arguments (and inside the same locks). It imports upstream's
`casual_exo2ego.inference`, installs the LiteCa wrappers (see liteca_ego.py) in this process only, and calls
`generate()` unchanged. Upstream's files are never edited, so the prepared guides and their cache keys are not
affected. The `Denoising i/N` progress lines come from upstream's own loop.

The run folder gets `liteca.json` next to `result.json`.
"""
import argparse
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exo2ego_shared as shared  # noqa: E402


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--output-root', required=True, type=Path)
    parser.add_argument('--steps', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--cpu-offload', action=argparse.BooleanOptionalAction, default=None,
                        help="Stream Qwen and H3 blocks from RAM (default: upstream's setting, off).")
    parser.add_argument('--liteca', required=True, choices=shared.LITECA_PRESETS)
    parser.add_argument('--liteca-cache', choices=shared.LITECA_CACHES, default='gpu',
                        help='Where the anchor history lives: gpu, or cpu (streamed in chunks on skip steps).')
    parser.add_argument('--liteca-anchor-steps', default=None,
                        help="Testing and tuning only: 'all', or an explicit comma list such as 0,1,2,5,8 "
                             "instead of the preset's schedule. Give each list its own --output-root: only the "
                             "node derives folder names, and a second run in the same folder overwrites the first.")
    return parser


def setup_upstream():
    root = Path.cwd()
    if not (root / 'src' / 'casual_exo2ego').is_dir():
        raise SystemExit(f'Run this from the upstream clone (src/casual_exo2ego not found in {root}).')
    if str(root / 'src') not in sys.path:
        sys.path.insert(0, str(root / 'src'))


def main(argv=None):
    args = build_parser().parse_args(argv)
    try:
        sys.stdout.reconfigure(line_buffering=True)
    except (AttributeError, ValueError):
        pass
    setup_upstream()
    import liteca_ego
    from casual_exo2ego import inference
    from casual_exo2ego.common import read, video_output_directory
    try:
        settings = liteca_ego.Settings.from_preset(args.liteca, args.liteca_cache, args.liteca_anchor_steps)
    except ValueError as error:
        raise SystemExit(str(error))
    controller = liteca_ego.Controller(settings)
    manifest = args.manifest.resolve()
    output = video_output_directory(args.output_root, read(manifest)['name'])
    print(f'{liteca_ego.LOG} on: {settings.preset} preset, history on {settings.cache_device}'
          + (f', anchors {settings.anchor_steps}' if settings.anchor_steps is not None else ''), flush=True)
    liteca_ego.install(controller)
    try:
        inference.generate(manifest, args.output_root, args.steps, args.seed, cpu_offload=args.cpu_offload)
    except liteca_ego.LiteCaError as error:
        traceback.print_exc()
        print(f'LiteCa stopped the run: {error}', flush=True)
        return 3
    finally:
        liteca_ego.uninstall()  # puts the functions back and frees every cache
    print(controller.summary(), flush=True)
    # A run that found its result already there ("Reused") never called the transformer: keep the old report.
    if controller.anchors or controller.noop:
        if (output / 'result.json').is_file():
            outputs = read(output / 'result.json').get('outputs') or {}
            liteca_ego.write_report(output, controller, outputs.get('generated.mp4'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
