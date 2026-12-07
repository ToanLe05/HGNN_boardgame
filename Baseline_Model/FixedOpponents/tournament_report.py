"""Refresh the combined report and future-test selections from actual tournament bouts."""
from argparse import ArgumentParser
from collections import Counter, defaultdict
from datetime import datetime, timedelta, timezone
from fractions import Fraction
from itertools import combinations
import json
import os
from pathlib import Path
import time

from tournament import connect, write_json

LOCAL = timezone(timedelta(hours=7))


def atomic_text(path, content):
    temporary = path.with_suffix(f"{path.suffix}.{os.getpid()}.tmp")
    temporary.write_text(content, encoding="utf-8")
    temporary.replace(path)


def summary(rows, who=None):
    statuses = Counter(row["status"] for row in rows)
    completed = [row for row in rows if row["status"] == "completed"]
    wins = sum(row["winner"] == who for row in completed) if who is not None else 0
    draws = sum(row["winner"] is None for row in completed)
    return dict(processed=len(rows), completed=len(completed), wins=wins, draws=draws,
                losses=len(completed) - wins - draws if who is not None else 0,
                truncated=statuses["truncated"], technical=len(rows) - len(completed) - statuses["truncated"],
                win_rate=None if not completed or who is None else wins / len(completed))


def rate(stats):
    return Fraction(stats["wins"], stats["completed"]) if stats["completed"] else None


def rank(names, standings, matches):
    eligible = [name for name in names if rate(standings[name]) is not None]
    if not eligible:
        return None, []
    highest = max(rate(standings[name]) for name in eligible)
    tied = [name for name in eligible if rate(standings[name]) == highest]
    if len(tied) == 1:
        return tied[0], tied
    direct = {}
    for name in tied:
        rows = [row for rival in tied if rival != name for row in matches[frozenset((name, rival))]]
        direct[name] = rate(summary(rows, name))
    if all(value is not None for value in direct.values()):
        highest_direct = max(direct.values())
        tied = [name for name in tied if direct[name] == highest_direct]
    return tied[0], tied


def pct(value):
    return "—" if value is None else f"{100 * value:.2f}%"


def wdl(stats):
    return f"{stats['wins']}/{stats['draws']}/{stats['losses']}"


def track_summary(config, slots, limit):
    names = [item["id"] for item in config["opponents"]]
    rows = [json.loads(slot["data"]) for slot in slots if slot["state"] == "done"]
    attempts = defaultdict(list)
    for row in rows:
        attempts[frozenset((row["first"], row["second"]))].append(row)
    totals = summary(rows)
    totals.update(scheduled=len(slots), active=sum(slot["state"] == "running" for slot in slots))
    scheduled_by_seed = Counter(slot["seed"] for slot in slots)
    done_by_seed = Counter(row["seed"] for row in rows)
    paired_rows = [row for row in rows
                   if done_by_seed[row["seed"]] == scheduled_by_seed[row["seed"]]]
    comparable_attempts = defaultdict(list)
    for row in paired_rows:
        comparable_attempts[frozenset((row["first"], row["second"]))].append(row)
    standings = {name: summary([row for row in paired_rows if name in (row["first"], row["second"])], name)
                 for name in names}
    pairwise = []
    for first, second in combinations(names, 2):
        pair = attempts[frozenset((first, second))]
        pairwise.append({"first": first, "second": second, "scheduled": limit,
                         "first_stats": summary(pair, first), "second_stats": summary(pair, second)})
    leader, tied = rank(names, standings, comparable_attempts)
    complete = totals["processed"] == totals["scheduled"]
    selected = leader if complete else None
    direct = {} if not leader else {
        rival: summary(comparable_attempts[frozenset((leader, rival))], rival)
        for rival in names if rival != leader
    }
    return dict(names=names, totals=totals, standings=standings, pairs=pairwise, complete=complete,
                selected=selected, leader=leader, tied=tied, versus_leader=direct,
                paired_games_per_pair=2 * sum(done_by_seed[seed] == count
                                              for seed, count in scheduled_by_seed.items()))


def game_section(game, record):
    totals = record["totals"]
    selected = record["selected"]
    leader = record["leader"]
    lines = [
        f"## {game}", "",
        f"**{len(record['names'])} đối thủ cố định.** "
        f"{totals['processed']}/{totals['scheduled']} ván đã có trạng thái, "
        f"{totals['completed']} ván kết thúc theo luật, "
        f"{totals['truncated']} ván chạm giới hạn và {totals['technical']} lỗi hoặc gián đoạn.", "",
        f"Bảng xếp hạng dùng {record['paired_games_per_pair']} ván/cặp từ các seed đã chạy đủ hai bên cho mọi cặp.", "",
        "| Đối thủ | Ván trong bảng xếp hạng | W/D/L | Win rate | Ván chạm giới hạn | Lỗi |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    standings = record["standings"]
    order = sorted(record["names"], key=lambda name: (
        standings[name]["win_rate"] is None, -(standings[name]["win_rate"] or 0)))
    for name in order:
        stats = standings[name]
        lines.append(f"| {name} | {stats['processed']} | {wdl(stats)} | {pct(stats['win_rate'])} | "
                     f"{stats['truncated']} | {stats['technical']} |")
    lines.append("")
    if selected:
        lines.append(f"**Baseline để test HGNN** — {selected} ({pct(standings[selected]['win_rate'])}).")
        missing = [f"{pair['first']} – {pair['second']}" for pair in record["pairs"]
                   if not pair["first_stats"]["completed"]]
        if missing:
            lines.append("Win rate dựa trên các ván có kết quả quan sát được. "
                         "Các cặp sau chưa có ván kết thúc theo luật. " + ", ".join(missing) + ".")
        if len(record["tied"]) > 1:
            lines.append("Các đối thủ sau vẫn đồng hạng sau đối đầu trực tiếp. "
                         "Thứ tự đã lưu trong roster quyết định baseline vận hành. "
                         + ", ".join(record["tied"]) + ".")
    elif not record["complete"] and leader:
        lines.append(f"**Dẫn đầu tạm thời** — {leader}. Lịch đấu của biến thể đang tiếp tục.")
    elif record["complete"]:
        lines.append("**Chưa chốt baseline.** Biến thể chưa có ván kết thúc theo luật.")
    else:
        lines.append("Đang chờ ván kết thúc theo luật để tính win rate.")
    if leader:
        lines.extend(["", f"### Các đối thủ gặp {leader}", "",
                      "| Đối thủ | W/D/L trực tiếp | Win rate trực tiếp |",
                      "| --- | ---: | ---: |"])
        for rival, stats in record["versus_leader"].items():
            lines.append(f"| {rival} | {wdl(stats)} | {pct(stats['win_rate'])} |")
    if record["pairs"]:
        lines += ["", "### Kết quả từng cặp", "",
                  "| Cặp đấu (W/D/L của đối thủ bên trái) | Đã ghi nhận / Lịch | W/D/L | Cắt ngắn | Lỗi |",
                  "| --- | ---: | ---: | ---: | ---: |"]
        for pair in record["pairs"]:
            stats = pair["first_stats"]
            lines.append(f"| {pair['first']} – {pair['second']} | {stats['processed']}/{pair['scheduled']} | "
                         f"{wdl(stats)} | {stats['truncated']} | {stats['technical']} |")
    return "\n".join(lines) + "\n"


def refresh(run):
    protocol = json.loads((run / "protocol.json").read_text(encoding="utf-8"))
    limit = protocol["games_per_pair"]
    grouped = defaultdict(list)
    with connect(run) as db:
        for row in db.execute("SELECT * FROM bouts ORDER BY ordinal"):
            grouped[row["game"]].append(row)
    records = {game: track_summary(config, grouped[game], limit)
               for game, config in protocol["tracks"].items()}
    totals = {key: sum(item["totals"][key] for item in records.values())
              for key in ("scheduled", "processed", "completed", "truncated", "technical", "active")}
    updated = datetime.now(LOCAL).strftime("%Y-%m-%d %H:%M:%S (UTC+7)")
    selected = {
        game: next(opponent for opponent in protocol["tracks"][game]["opponents"]
                   if opponent["id"] == record["selected"])
        for game, record in records.items() if record["selected"]
    }
    report = [
        "# Giải đấu chọn đối thủ cố định", "", f"Cập nhật {updated}.",
        f"Đã ghi {totals['processed']}/{totals['scheduled']} ván, gồm "
        f"{totals['completed']} kết thúc theo luật, {totals['truncated']} chạm giới hạn và "
        f"{totals['technical']} lỗi hoặc gián đoạn.", "",
        f"Mỗi cặp có tối đa {limit} ván. Các cặp trong cùng biến thể dùng cùng lịch seed "
        "và đổi bên sau mỗi khai cuộc. Mã, trọng số, ngân sách tìm kiếm và luật lấy từ roster đã khóa. "
        "Qubic 56 đường là biến thể bổ sung có bảng riêng.", "",
        "Win rate = số ván thắng chia số ván kết thúc theo luật, gồm ván hòa. "
        "Ván chạm giới hạn, lỗi và gián đoạn chỉ xuất hiện ở cột tiến độ. "
        "Khi hai đối thủ cùng win rate, xét win rate đối đầu trong nhóm đồng hạng. "
        "Nếu vẫn đồng hạng, thứ tự trong roster chọn baseline vận hành. "
        "Chốt baseline sau khi lịch của biến thể đã chạy hết và có đủ dữ liệu để tính ít nhất một win rate. "
        "Cặp chưa có ván kết thúc để trống win rate trực tiếp.", "",
        "| Game / biến thể | Đối thủ | Ván đã ghi / Lịch | Ván kết thúc | Baseline đã chốt | Win rate baseline |",
        "| --- | ---: | ---: | ---: | --- | ---: |",
    ]
    for game, record in records.items():
        t = record["totals"]
        selected_rate = (record["standings"][record["selected"]]["win_rate"]
                         if record["selected"] else None)
        report.append(f"| {game} | {len(record['names'])} | {t['processed']}/{t['scheduled']} | "
                      f"{t['completed']} | {record['selected'] or '—'} | {pct(selected_rate)} |")
    directory = run / "reports"
    directory.mkdir(exist_ok=True)
    for game, record in records.items():
        section = game_section(game, record)
        atomic_text(directory / (game.replace(":", "_") + ".md"), section)
        report.extend(["", section])
    atomic_text(run / "REPORT.md", "\n".join(report) + "\n")
    write_json(run / "standings.json", {"updated": updated, "totals": totals, "tracks": records})
    write_json(run / "selected_baselines.json", {"roster_sha256": protocol["roster_sha256"],
                                                 "baselines": selected})
    return totals


def main():
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("--follow", action="store_true")
    args = parser.parse_args()
    last = None
    while True:
        totals = refresh(args.run.resolve())
        snapshot = (totals["processed"], totals["active"])
        if snapshot != last:
            print(json.dumps(totals), flush=True)
        if not args.follow or totals["processed"] == totals["scheduled"]:
            break
        last = snapshot
        time.sleep(30)


if __name__ == "__main__":
    main()
