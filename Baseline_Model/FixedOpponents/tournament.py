"""Resumable fixed-opponent round robin. The project arena remains the referee."""
from argparse import ArgumentParser
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager, ExitStack
from datetime import datetime, timezone
from hashlib import sha256
from itertools import combinations
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys

from arena import HOME, opening_for, play


def write_json(path, data):
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def connect(run):
    connection = sqlite3.connect(run / "games.sqlite3", timeout=60)
    connection.row_factory = sqlite3.Row
    return connection


@contextmanager
def acquire(path):
    import msvcrt

    with path.open("a+b") as lock:
        lock.seek(0)
        msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        yield


def prepare(run, roster_path, pair_games, first_seed):
    raw = roster_path.read_bytes()
    roster = json.loads(raw)
    protocol = {
        "roster_sha256": sha256(raw).hexdigest(),
        "games_per_pair": pair_games,
        "first_seed": first_seed,
        "tracks": roster,
    }
    run.mkdir(parents=True, exist_ok=True)
    protocol_path = run / "protocol.json"
    if protocol_path.exists():
        if json.loads(protocol_path.read_text(encoding="utf-8")) != protocol:
            raise ValueError("The saved protocol differs from the requested roster or schedule")
    else:
        write_json(protocol_path, protocol)
    with connect(run) as db:
        db.execute("PRAGMA journal_mode=WAL")
        db.execute("""CREATE TABLE IF NOT EXISTS bouts (
            game TEXT NOT NULL, ordinal INTEGER NOT NULL, seed INTEGER NOT NULL,
            first_id TEXT NOT NULL, second_id TEXT NOT NULL,
            state TEXT NOT NULL DEFAULT 'queued', data TEXT,
            PRIMARY KEY (game, ordinal)
        )""")
        for track, config in roster.items():
            names = [opponent["id"] for opponent in config["opponents"]]
            if len(names) < 2 or len(names) != len(set(names)):
                raise ValueError(f"Invalid IDs for {track}")
            schedule = (
                (seed, first, second)
                for seed in range(first_seed, first_seed + pair_games // 2)
                for left, right in combinations(names, 2)
                for first, second in ((left, right), (right, left))
            )
            db.executemany("INSERT OR IGNORE INTO bouts(game, ordinal, seed, first_id, second_id) "
                           "VALUES (?, ?, ?, ?, ?)",
                           ((track, index, *bout) for index, bout in enumerate(schedule)))
    return protocol


def recover_interrupted(run, tracks):
    with ExitStack() as workers:
        for track in tracks:
            workers.enter_context(acquire(run / (track.replace(":", "_") + ".lock")))
        with connect(run) as db:
            mark_interrupted(db)


def mark_interrupted(db):
    for row in db.execute("SELECT * FROM bouts WHERE state = 'running'").fetchall():
        record = dict(status="interrupted", winner=None, result=None, moves=[], plies=0,
                      first=row["first_id"], second=row["second_id"], seed=row["seed"])
        db.execute("UPDATE bouts SET state='done', data=? WHERE game=? AND ordinal=?",
                   (json.dumps(record), row["game"], row["ordinal"]))


def worker(run, track, limit):
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    config = protocol["tracks"][track]
    game = track.split(":")[0]
    specs = {item["id"]: item for item in config["opponents"]}
    openings = {}
    with connect(run) as db:
        rows = db.execute("SELECT * FROM bouts WHERE game=? AND state='queued' "
                          "ORDER BY ordinal LIMIT ?", (track, limit)).fetchall()
        for row in rows:
            seed = row["seed"]
            if seed not in openings:
                openings[seed] = opening_for(game, config, seed)
            with db:
                claimed = db.execute("UPDATE bouts SET state='running' "
                                     "WHERE game=? AND ordinal=? AND state='queued'",
                                     (track, row["ordinal"])).rowcount
            if claimed != 1:
                raise RuntimeError(f"Duplicate worker for {track}")
            result = play(game, config, specs[row["first_id"]], specs[row["second_id"]],
                          openings[seed], seed)
            with db:
                db.execute("UPDATE bouts SET state='done', data=? WHERE game=? AND ordinal=?",
                           (json.dumps(result), track, row["ordinal"]))
            print(track, row["ordinal"] + 1, result["status"], result["result"],
                  result["plies"], result.get("error", ""), flush=True)


def run_tournament(run, roster, pair_games, seed, workers):
    run.mkdir(parents=True, exist_ok=True)
    with acquire(run / "scheduler.lock"):
        protocol = prepare(run, roster, pair_games, seed)
        recover_interrupted(run, protocol["tracks"])
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
        java_options = "-XX:ActiveProcessorCount=2 -XX:+UseSerialGC -Xmx480m"
        env["JAVA_TOOL_OPTIONS"] = (env.get("JAVA_TOOL_OPTIONS", "") + " " + java_options).strip()
        log_dir = run / "logs"
        log_dir.mkdir(exist_ok=True)
        past = HOME / "results.json"
        history = json.loads(past.read_text(encoding="utf-8"))["games"] if past.is_file() else {}
        weight = {}
        for track, record in history.items():
            log = HOME / record["run"] / "games.jsonl"
            if log.is_file():
                weight[track] = sum(json.loads(line)["seconds"]
                                    for line in log.read_text(encoding="utf-8").splitlines())

        def launch(track, limit):
            path = log_dir / (track.replace(":", "_") + ".log")
            with path.open("a", encoding="utf-8") as log:
                return subprocess.run([sys.executable, "-B", "-u", str(Path(__file__).resolve()),
                                       "worker", "--run", str(run), "--track", track,
                                       "--limit", str(limit)], stdout=log, stderr=subprocess.STDOUT,
                                      env=env).returncode

        # Sweep all variants before spending the rest of the budget on any of them.
        limits = (2, 10, pair_games)
        for target in sorted({limit for limit in limits if limit <= pair_games}):
            with connect(run) as db:
                done = {row["game"]: row["count"] for row in db.execute(
                    "SELECT game, COUNT(*) AS count FROM bouts WHERE state='done' GROUP BY game")}
            jobs = {}
            for track, config in protocol["tracks"].items():
                opponents = len(config["opponents"])
                expected = target * opponents * (opponents - 1) // 2
                remaining = expected - done.get(track, 0)
                if remaining > 0:
                    jobs[track] = remaining
            if not jobs:
                continue
            print(datetime.now(timezone.utc).isoformat(), f"{target} games/pair", jobs, flush=True)
            # Avoid overlapping the two largest native memory footprints.
            heavy = [track for track in ("Go", "Shogi") if track in jobs]
            light = sorted((track for track in jobs if track not in heavy),
                           key=lambda track: -weight.get(track, 0))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                def heavy_queue():
                    return [(track, launch(track, jobs[track])) for track in heavy]

                tasks = {pool.submit(heavy_queue): None} if heavy else {}
                tasks.update({pool.submit(launch, track, jobs[track]): track for track in light})
                failures = []
                for future in as_completed(tasks):
                    track = tasks[future]
                    status = future.result()
                    results = status if track is None else [(track, status)]
                    for name, code in results:
                        print(name, f"exit={code}", flush=True)
                        if code:
                            failures.append(name)
                if failures:
                    with connect(run) as db:
                        unfinished = {
                            row["game"] for row in db.execute(
                                "SELECT DISTINCT game FROM bouts WHERE state != 'done'")
                        }
                    failures = [name for name in failures if name in unfinished]
                    if failures:
                        raise RuntimeError(f"Worker stopped for {failures}. Inspect logs before resuming.")


def main():
    parser = ArgumentParser(description=__doc__)
    routes = parser.add_subparsers(dest="action", required=True)
    run_parser = routes.add_parser("run")
    run_parser.add_argument("--run", type=Path, required=True)
    run_parser.add_argument("--roster", type=Path, default=HOME / "roster.json")
    run_parser.add_argument("--games-per-pair", type=int, default=100)
    run_parser.add_argument("--seed", type=int, default=241100)
    run_parser.add_argument("--workers", type=int, default=4)
    worker_parser = routes.add_parser("worker")
    worker_parser.add_argument("--run", type=Path, required=True)
    worker_parser.add_argument("--track", required=True)
    worker_parser.add_argument("--limit", required=True, type=int)
    args = parser.parse_args()
    if args.action == "worker":
        run = args.run.resolve()
        with acquire(run / (args.track.replace(":", "_") + ".lock")):
            worker(run, args.track, args.limit)
    else:
        if not 2 <= args.games_per_pair <= 100 or args.games_per_pair % 2:
            parser.error("Games per pair must be an even number from 2 to 100")
        if args.workers < 1:
            parser.error("At least one worker is required")
        run_tournament(args.run.resolve(), args.roster, args.games_per_pair, args.seed, args.workers)


if __name__ == "__main__":
    main()
