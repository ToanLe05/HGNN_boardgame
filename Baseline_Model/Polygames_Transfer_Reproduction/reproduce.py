"""Orchestrate the original Polygames/Ludii AlphaZero and transfer experiment."""

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import time
from urllib.request import urlopen
from zipfile import ZipFile

from Baseline_Model.paper_reproduction_support import git, pinned_store, run, write_json


URL = "https://github.com/facebookarchive/Polygames.git"
COMMIT = "eb5390e57cc38e5287bf6dcfb420308a5995d194"
RECIPES = "https://github.com/DennisSoemers/Transfer-DNNs-Ludii-Polygames/tree/62f0705d119904172d5e5dcf801072f61edca7f8"
LUDII = "https://ludii.games/downloads/Ludii-1.1.6.jar"
LUDII_SHA256 = "94930d38a0c01f36f66cae25ff5f81b09c427be373b9f026062f37828d34d9e2"
THIS = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Game:
    name: str
    options: tuple[str, ...] = ()

    def __post_init__(self):
        if not self.name.startswith("Ludii") or not self.name.endswith(".lud"):
            raise ValueError("Use the original Polygames name Ludii<game>.lud")

    def args(self):
        return ["--game_name", self.name, "--game_options", *self.options]


@dataclass(frozen=True)
class Budget:
    seconds: int = 72000
    epoch_len: int = 256
    batchsize: int = 128
    games_per_client: int = 2
    rollouts: int = 400
    replay_capacity: int = 100000
    warmup: int = 9000
    saving_period: int = 6
    sync: int = 32
    max_batch: int = 800
    evaluation_games: int = 300
    evaluation_rollouts: int = 800
    devices: tuple[str, ...] = tuple(f"cuda:{index}" for index in range(8))
    seed: int = 1729

    def __post_init__(self):
        fields = (self.seconds, self.epoch_len, self.batchsize, self.games_per_client, self.rollouts,
                  self.replay_capacity, self.warmup, self.saving_period, self.sync, self.max_batch,
                  self.evaluation_games, self.evaluation_rollouts)
        if any(type(value) is not int or value < 1 for value in fields):
            raise ValueError("All run budgets must be positive integers")
        if self.evaluation_games % 2 or self.warmup > self.replay_capacity:
            raise ValueError("Use an even evaluation budget and warmup <= replay capacity")
        if not self.devices or len(set(self.devices)) != len(self.devices):
            raise ValueError("Select at least one distinct training device")
        if len(self.devices) > 1 and any(not re.fullmatch(r"cuda:\d+", name) for name in self.devices):
            raise ValueError("Distributed training requires distinct CUDA devices")


def smoke_budget(device="cpu"):
    return Budget(seconds=180, epoch_len=2, batchsize=8, games_per_client=2, rollouts=8,
                  replay_capacity=512, warmup=32, saving_period=1, sync=1, max_batch=8,
                  evaluation_games=2, evaluation_rollouts=8, devices=(device,))


def prepare(root, *, ludii_jar=None):
    """Pin Polygames and place the paper's Ludii release in its JNI lookup path."""
    root = Path(root).resolve()
    root.mkdir(parents=True, exist_ok=True)
    repo = pinned_store(root / "Polygames", URL, COMMIT)
    git(repo, "checkout", "--quiet", "--detach", COMMIT)
    dest = repo / "ludii" / "Ludii.jar"
    dest.parent.mkdir(exist_ok=True)
    record = root / "sources.json"
    if record.exists():
        known = json.loads(record.read_text(encoding="utf-8"))
        if known["commit"] != COMMIT or sha256(dest.read_bytes()).hexdigest() != known["ludii_sha256"]:
            raise ValueError("Polygames or Ludii changed since preparation")
        if ludii_jar and sha256(Path(ludii_jar).read_bytes()).hexdigest() != known["ludii_sha256"]:
            raise ValueError("The supplied Ludii JAR differs from the prepared copy")
        return repo
    if ludii_jar is not None:
        data = Path(ludii_jar).read_bytes()
    else:
        with urlopen(LUDII, timeout=120) as stream:
            data = stream.read()
    if sha256(data).hexdigest() != LUDII_SHA256:
        raise ValueError("Expected the official Ludii 1.1.6 JAR")
    # Confirm expected classes before making the JAR visible to JNI.
    temporary = dest.with_name("Ludii.download")
    temporary.write_bytes(data)
    with ZipFile(temporary) as archive:
        missing = {"utils/LudiiGameWrapper.class"} - set(archive.namelist())
        if missing:
            raise ValueError(f"Incompatible Ludii JAR: {missing}")
    temporary.replace(dest)
    write_json(record, dict(commit=COMMIT, polygames=URL, recipes=RECIPES,
                            ludii=str(ludii_jar or LUDII), ludii_sha256=sha256(data).hexdigest()))
    return repo


def check_checkout(repo):
    repo = Path(repo).resolve()
    if git(repo, "rev-parse", "HEAD", capture=True).decode().strip() != COMMIT:
        raise ValueError("Use the pinned Polygames checkout")
    if not (repo / "ludii/Ludii.jar").is_file():
        raise FileNotFoundError(repo / "ludii/Ludii.jar")
    if sha256((repo / "ludii/Ludii.jar").read_bytes()).hexdigest() != LUDII_SHA256:
        raise ValueError("Ludii JAR does not match the official 1.1.6 release")
    return repo


def map_channels(repo, source, target, *, java="java", javac="javac", compiler_jar=None, output):
    repo = check_checkout(repo)
    output = Path(output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    jar = repo / "ludii/Ludii.jar"
    code = THIS / "PaperTransferChannels.java"
    compile_with = [java, "-jar", Path(compiler_jar).resolve(), "-21"] if compiler_jar else [javac]
    run(compile_with + ["-proc:none", "-encoding", "UTF-8", "-cp", jar, "-d", output, code])
    raw = run([java, "-Djava.awt.headless=true", "-cp", os.pathsep.join((str(jar), str(output))),
               "PaperTransferChannels", source.name[5:], target.name[5:], len(source.options),
               *source.options, *target.options], capture=True).decode("utf-8", errors="replace")
    lines = [line.partition("=") for line in raw.splitlines()]
    channels = {name: json.loads(value) for name, _, value in lines if name in {"STATE", "MOVE"}}
    if set(channels) != {"STATE", "MOVE"} or any(not values for values in channels.values()):
        raise RuntimeError(f"Ludii did not return both channel maps: {raw[-1500:]}")
    write_json(output / "channels.json", dict(source=asdict(source), target=asdict(target), **channels))
    return channels


def build(repo, *, python=sys.executable, jobs=4, cmake="cmake", extra=()):
    """Build upstream without replacing its C++/JNI engine or game tensors."""
    repo = check_checkout(repo)
    if type(jobs) is not int or jobs < 1:
        raise ValueError("CMake build jobs must be positive")
    torch_config = run([python, "-c", "import torch; print(torch.utils.cmake_prefix_path)"],
                       cwd=repo, capture=True).decode().strip()
    directory = repo / "build"
    run([cmake, "-S", repo, "-B", directory, "-DCMAKE_BUILD_TYPE=RelWithDebInfo",
         f"-DCMAKE_PREFIX_PATH={torch_config}", f"-DPYTHON_EXECUTABLE={python}",
         "-DWITH_LUDII=ON", *extra])
    run([cmake, "--build", directory, "--parallel", jobs])
    return directory


def preflight(repo, *, python=sys.executable, budget=Budget()):
    repo = check_checkout(repo)
    probe = (
        "import torch; from pypolygames.env_creation_helpers import create_game;"
        "print('CUDA devices', torch.cuda.device_count())"
    )
    if any(device.startswith("cuda:") for device in budget.devices):
        required = max(int(device.split(":")[1]) for device in budget.devices) + 1
        probe += f"; assert torch.cuda.device_count()>={required}, 'Insufficient CUDA devices'"
    try:
        run([python, "-c", probe], cwd=repo)
    except subprocess.CalledProcessError as error:
        raise RuntimeError("Build the pinned Polygames C++/JNI runtime and check its configured devices") from error
    return repo


def train_args(output, domain, budget, initial=None, *, device=None, channels=(), python=sys.executable):
    arguments = [python, "-u", "-m", "pypolygames", "train",
                 "--checkpoint_dir", str(output), "--max_time", str(budget.seconds),
                 "--saving_period", str(budget.saving_period), "--num_game", str(budget.games_per_client),
                 "--epoch_len", str(budget.epoch_len), "--batchsize", str(budget.batchsize),
                 "--sync_period", str(budget.sync), "--num_rollouts", str(budget.rollouts),
                 "--train_channel_timeout_ms", "1000", "--train_channel_num_slots", "3000",
                 "--replay_capacity", str(budget.replay_capacity), "--replay_warmup", str(budget.warmup),
                 "--do_not_save_replay_buffer", "--tournament_mode=true", "--bsfinder_max_bs", str(budget.max_batch),
                 "--seed", str(budget.seed), "--devices", device or budget.devices[0], *channels]
    if initial is None:
        arguments += [*domain.args(), "--model_name", "ResConvConvLogitPoolModelV2", "--bn",
                      "--nnsize", "2", "--nb_layers_per_net", "6", "--nb_nets", "10",
                      "--history", "0", "--random_features", "0"]
    else:
        arguments += ["--init_checkpoint", str(Path(initial).resolve())]
    return arguments


def latest(directory):
    directory = Path(directory)
    files = []
    for entry in directory.glob("checkpoint_*.pt*"):
        found = re.fullmatch(r"checkpoint_(\d+)\.pt(?:\.gz)?", entry.name)
        if found and entry.stat().st_size > 0:
            files.append((int(found[1]), entry))
    if not files:
        raise FileNotFoundError(f"No completed checkpoint under {directory}; see launcher.log and train.log")
    return max(files)[1].resolve()


def _wait(server, clients):
    while server.poll() is None:
        for name, client in clients:
            if client.poll() not in (None, 0):
                raise subprocess.CalledProcessError(client.returncode, name)
        time.sleep(.5)
    if server.returncode:
        raise subprocess.CalledProcessError(server.returncode, "Polygames training server")


def train(repo, domain, output, *, budget=Budget(), initial=None, python=sys.executable, port=5611):
    repo = preflight(repo, python=python, budget=budget)
    output = Path(output).resolve()
    if initial is not None and not Path(initial).is_file():
        raise FileNotFoundError(initial)
    if not 1 <= port <= 65535:
        raise ValueError("Port must be in 1..65535")
    output.mkdir(parents=True, exist_ok=False)
    nodes = []
    for index, device in enumerate(budget.devices):
        folder = output / ("server" if index == 0 else f"client-{index}")
        folder.mkdir()
        env = os.environ.copy()
        env.update(RANK="0", WORLD_SIZE="1", MASTER_ADDR="127.0.0.1",
                   MASTER_PORT=str(12000 + index), TORCH_USE_RTLD_GLOBAL="YES")
        if device.startswith("cuda:"):
            env["CUDA_VISIBLE_DEVICES"] = device.split(":")[1]
            local = "cuda:0"
        else:
            local = device
        connect = ()
        if len(budget.devices) > 1:
            connect = ("--listen" if index == 0 else "--connect", f"tcp://127.0.0.1:{port}")
        nodes.append((folder, env, train_args(folder, domain, budget, initial,
                                              device=local, channels=connect, python=python)))
    write_json(output / "protocol.json", dict(domain=asdict(domain), budget=asdict(budget),
                                               commands=[args for _, _, args in nodes], commit=COMMIT,
                                               initial=str(initial) if initial else None))
    children = []
    try:
        for folder, env, args in nodes:
            with (folder / "launcher.log").open("x", encoding="utf-8") as stream:
                child = subprocess.Popen([str(arg) for arg in args], cwd=repo, env=env,
                                         stdout=stream, stderr=subprocess.STDOUT)
            children.append((str(folder), child))
        _wait(children[0][1], children[1:])
    finally:
        for _, child in children:
            if child.poll() is None:
                child.terminate()
        for _, child in children:
            try:
                child.wait(timeout=15)
            except subprocess.TimeoutExpired:
                child.kill()
                child.wait()
    return latest(output / "server")


def convert_args(source_checkpoint, target, destination, mappings, *, zero_shot, auto_tune=True,
                 python=sys.executable):
    args = [python, "-u", "-m", "pypolygames", "convert", "--init_checkpoint", str(source_checkpoint),
            "--out", str(destination), *target.args()]
    if zero_shot:
        args.append("--zero_shot=true")
    if auto_tune:
        args.append("--auto_tune_nnsize")
    args += ["--move_source_channels", *map(str, mappings["MOVE"]),
             "--state_source_channels", *map(str, mappings["STATE"])]
    return args


def convert(repo, source_checkpoint, target, destination, mappings, *, zero_shot,
            auto_tune=True, python=sys.executable):
    path = Path(destination).resolve()
    if path.exists():
        raise FileExistsError(path)
    source_checkpoint = Path(source_checkpoint).resolve(strict=True)
    command = convert_args(source_checkpoint, target, path, mappings, zero_shot=zero_shot,
                           auto_tune=auto_tune, python=python)
    run(command, cwd=check_checkout(repo))
    if not path.is_file() or path.stat().st_size == 0:
        raise RuntimeError("Polygames convert did not write the target checkpoint")
    return path


def evaluation_args(a, b, budget, *, python=sys.executable):
    device = budget.devices[0]
    return [python, "-u", "-m", "pypolygames", "eval", "--checkpoint", str(a),
            "--checkpoint_opponent", str(b), "--device_eval", device, "--device_opponent", device,
            "--num_game_eval", str(budget.evaluation_games), "--num_actor_eval", "1",
            "--num_actor_opponent", "1", "--num_parallel_games_eval", str(budget.evaluation_games),
            "--num_rollouts_eval", str(budget.evaluation_rollouts),
            "--num_rollouts_opponent", str(budget.evaluation_rollouts), "--seed_eval", str(budget.seed)]


def evaluate(repo, a, b, output, *, budget=Budget(), python=sys.executable):
    a, b = Path(a).resolve(strict=True), Path(b).resolve(strict=True)
    log = Path(output).resolve()
    repo = check_checkout(repo)
    with log.open("x", encoding="utf-8") as handle:
        subprocess.run([str(arg) for arg in evaluation_args(a, b, budget, python=python)], cwd=repo,
                       stdout=handle, stderr=subprocess.STDOUT, check=True)
    return log


def transfer_experiment(repo, source, target, output, *, budget=Budget(), python=sys.executable,
                        java="java", javac="javac", compiler_jar=None, port=5611,
                        run_40h_control=False, auto_tune_fine=True):
    repo = preflight(repo, python=python, budget=budget)
    root = Path(output).resolve()
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(source=asdict(source), target=asdict(target), budget=asdict(budget),
                    polygames_commit=COMMIT, ludii_sha256=LUDII_SHA256, outcomes={})
    write_json(root / "experiment.json", manifest)

    def record(key, path):
        manifest["outcomes"][key] = str(path)
        write_json(root / "experiment.json", manifest)
        return path

    mappings = map_channels(repo, source, target, java=java, javac=javac,
                            compiler_jar=compiler_jar, output=root / "channels")
    base = dict(budget=budget, python=python, port=port)
    from_source = record("source", train(repo, source, root / "source", **base))
    scratch = record("target_scratch", train(repo, target, root / "target_scratch", **base))
    zero = record("zero_shot", convert(repo, from_source, target, root / "zero_shot.pt.gz",
                                       mappings, zero_shot=True, python=python))
    record("zero_eval", evaluate(repo, zero, scratch, root / "zero_vs_scratch.log", budget=budget, python=python))
    start = record("fine_init", convert(repo, from_source, target, root / "fine_init.pt.gz",
                                       mappings, zero_shot=False, auto_tune=auto_tune_fine, python=python))
    fine = record("fine_tuned", train(repo, target, root / "fine_tuned", initial=start, **base))
    record("fine_eval", evaluate(repo, fine, scratch, root / "fine_vs_scratch.log", budget=budget, python=python))
    if run_40h_control:
        control_budget = Budget(**(asdict(budget) | {"seconds": 2 * budget.seconds}))
        long = record("target_double_budget", train(repo, target, root / "target_double_budget",
                                                    budget=control_budget, python=python, port=port))
        record("fine_double_eval", evaluate(repo, fine, long, root / "fine_vs_double.log", budget=budget, python=python))
    return manifest
