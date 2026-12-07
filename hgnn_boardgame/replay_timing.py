"""Decision durations for the moves played during a rollout."""
import math


def summarize_move_decisions(seconds):
    """Keep the chronological durations and the mean across both players."""
    return dict(move_decision_seconds=seconds,
                mean_decision_seconds=math.fsum(seconds) / len(seconds) if seconds else None)


def _validate_seconds(seconds):
    if type(seconds) not in (float, int) or not math.isfinite(seconds) or seconds < 0:
        raise ValueError('Decision time must be a finite, nonnegative number of seconds')


def normalize_replay_timing(row):
    """Validate recorded timings and represent unmeasured legacy timings as null."""
    seconds = row.get('decision_seconds')
    if seconds is not None:
        _validate_seconds(seconds)
    timing = row.get('game_timing')
    if timing is not None:
        if not row.get('done') or not isinstance(timing, dict):
            raise ValueError('Whole-game timing belongs to the terminal replay row')
        durations = timing.get('move_decision_seconds')
        if not isinstance(durations, list) or not durations:
            raise ValueError('Whole-game timing requires the ordered move durations')
        for duration in durations:
            _validate_seconds(duration)
        mean = timing.get('mean_decision_seconds')
        _validate_seconds(mean)
        if not math.isclose(mean, math.fsum(durations) / len(durations), rel_tol=1e-12):
            raise ValueError('Mean decision time does not match the move durations')
    return dict(row, decision_seconds=seconds, game_timing=timing)
