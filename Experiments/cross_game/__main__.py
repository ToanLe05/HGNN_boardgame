"""Command line for protocol validation, HEX transfer and research runs."""

import argparse
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path
import json
import platform

from .artifacts import write_json
from .protocol import ROOT, arms_for, checksum, game_specs, read_protocol, settings_for
from .reporting import export_report


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=ROOT)
    cli.add_argument("--jvm", type=Path, help="Path to the Java 21 JVM shared library")
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--device", default="cpu")
    commands = cli.add_subparsers(dest="command", required=True)
    verify = commands.add_parser("verify", help="Check the encoder, Ludii rules and Hex baseline wiring")
    verify.add_argument("--output", type=Path)
    transfer = commands.add_parser("hex-transfer", help="Fit a small Hex 7 model and verify it on Hex 9")
    transfer.add_argument("--output", type=Path)
    transfer.add_argument("--steps", type=int, default=128)
    report = commands.add_parser("report", help="Export the saved experiment metrics without loading models")
    report.add_argument("--run", required=True, type=Path, help="Directory containing plan.json and run artifacts")
    report.add_argument("--output", type=Path, help="Report destination; defaults to --run")
    for name in ("plan", "run"):
        cmd = commands.add_parser(name, help="Expand the experiment grid" if name == "plan" else "Adapt and score the grid")
        cmd.add_argument("--profile", choices=["v1", "table"], default="v1")
        cmd.add_argument("--phase", choices=["p1", "p2", "p3", "factorial", "all"], default="all")
        cmd.add_argument("--size", choices=["smoke", "pilot", "final"], default="smoke")
        cmd.add_argument("--target", action="append", help="Limit to a listed game ID; repeat for several games")
        cmd.add_argument("--seed", type=int, action="append", help="Repeat to choose from the preset seed list")
        cmd.add_argument("--validation", type=Path, help="summary.json from v1 P2 development")
        cmd.add_argument("--output", type=Path)
        cmd.add_argument("--source-steps", type=int, help="Override the engineering source budget")
        cmd.add_argument("--target-steps", type=int, help="Override the engineering target budget")
        cmd.add_argument("--width", type=int, default=64, help="Hidden width; can be reduced in smoke runs")
    return cli


def checked_validation(path, protocol, digest):
    report = json.loads(path.read_text(encoding="utf-8"))
    selection = report.get("p2_selection")
    if (report.get("profile"), report.get("size"), report.get("protocol_sha256")) != ("v1", "pilot", digest):
        raise ValueError("Use P2 development results with the same v1 protocol hash")
    if not selection or not report.get("experiments", {}).get("p2"):
        raise ValueError("The validation summary has no completed P2 selection")
    expected = protocol["experiments"]["rq2"]["pilot_targets"]
    if (set(selection["validation_targets"]) != set(expected)
            or set(selection["validation_seeds"]) != set(protocol["seeds"]["development"])):
        raise ValueError("The representation selection requires the complete v1 P2 development grid")
    return dict(selection, report_sha256=checksum(path))


def directory(args, suffix):
    stamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S_%f")
    output = (args.output or args.root / "outputs" / "cross_game" / (suffix + "_" + stamp)).resolve()
    output.mkdir(exist_ok=False, parents=True)
    return output


def main(argv=None):
    argparser = parser()
    args = argparser.parse_args(argv)
    if args.command == "report":
        for path in export_report(args.run, args.output):
            print(path)
        return

    import torch

    from .runner import Experiment, phase_targets
    from .verification import hex_transfer, preflight

    if args.threads < 1:
        argparser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    root = args.root.resolve()
    args.root = root
    if args.command == "hex-transfer":
        output = directory(args, "hex_transfer")
        result = hex_transfer(root, output, steps=args.steps, device=args.device, jvm=args.jvm)
        path = output / "hex_transfer.json"
        write_json(path, result)
        for encoder, row in result["representations"].items():
            print(f"{encoder}: {row['source_nodes']} → {row['positions'][0]['nodes']} nodes, "
                  f"{row['target_legal_decisions_scored']} decisions, reverse delta {row['max_reverse_error']:.3g}")
        print(path)
        return
    if args.command == "verify":
        output = directory(args, "preflight")
        result = preflight(root, output, device=args.device, jvm=args.jvm)
        path = output / "preflight.json"
        write_json(path, result)
        print(f"{len(result['games'])} rule configurations | {result['actor_parameters']} parameters")
        print(path)
        return

    protocol, digest = read_protocol(root)
    settings = settings_for(protocol, root, args.size)
    if args.size != "smoke" and (args.source_steps is not None or args.target_steps is not None or args.width != 64):
        argparser.error("Engineering budget and width overrides require --size smoke")
    if args.width < 1 or any(value is not None and value < 20 for value in (args.source_steps, args.target_steps)):
        argparser.error("Use positive width and at least 20 decisions for an engineering override")
    settings = replace(settings, source_steps=args.source_steps or settings.source_steps,
                       target_steps=args.target_steps or settings.target_steps)
    allowed_seeds = protocol["seeds"]["final" if args.size == "final" else "development"]
    default_seeds = allowed_seeds[:1] if args.size == "smoke" else allowed_seeds
    seeds = list(dict.fromkeys(args.seed)) if args.seed else default_seeds
    if args.size != "smoke" and not set(seeds) <= set(allowed_seeds):
        argparser.error("Select seeds from the specified protocol split")
    if args.validation and args.profile != "v1":
        argparser.error("P2 validation selection applies to --profile v1")
    validation = checked_validation(args.validation, protocol, digest) if args.validation else None
    # Planning can show both possible P3 representations before the selection.
    planning_pending = args.command == "plan" and args.size == "final" and validation is None
    phases, targets = phase_targets(protocol, args.profile, args.phase, args.size, args.target,
                                    validation or ({"pending": True} if planning_pending else None))
    chosen = validation["chosen"] if validation else None
    sizes = game_specs(protocol, args.profile == "table")
    commands = {}
    for phase in phases:
        commands[phase] = {}
        for target in targets[phase]:
            alternatives = ("gnn", "hgnn") if phase == "p3" and args.profile == "v1" and chosen is None else (chosen,)
            commands[phase][target] = {str(encoder or "fixed"): [
                arm.key for arm in arms_for(args.profile, phase, target, encoder)] for encoder in alternatives}
    plan = {"profile": args.profile, "size": args.size, "protocol_sha256": digest, "settings": asdict(settings),
            "width": args.width, "seeds": seeds, "phases": commands, "game_variants": {
                target: sizes[target] for group in targets.values() for target in group
            }, "source_game_families": {game: spec["family"] for game, spec in sizes.items()
                                        if spec["role"] == "source"},
            "validation": validation, "system": platform.platform(),
            "implementation_sha256": {file.name: checksum(file) for file in sorted(Path(__file__).parent.glob("*.py"))}}
    if args.command == "plan":
        if args.output:
            write_json(args.output, plan)
        else:
            print(json.dumps(plan, ensure_ascii=True, indent=2))
        return

    output = directory(args, f"{args.profile}_{args.size}")
    write_json(output / "plan.json", plan)
    engine = Experiment(root, output, args.profile, settings, device=args.device, jvm=args.jvm, width=args.width)
    engine.execute(phases, targets, seeds, validation)
    print(output / "summary.json")
    for path in export_report(output):
        print(path)


if __name__ == "__main__":
    main()
