"""Automatic Development gate recommendations from immutable frame scores.

Only detector decisions are searched. The acoustic network, source reports and
model files are never changed. Point estimates suffice for ranking; expensive
bootstrap intervals are not recomputed hundreds of times for identical calls.
"""
from collections import defaultdict
from contextlib import contextmanager
from copy import deepcopy
import json
import math
import os
from pathlib import Path

import numpy as np

from .common import digest, identity, now, read_json, write_json, writer_lock
from .data import CATEGORIES
from .evaluate import CALL_MATCHING_REVISION, EvaluationPaused, _calls_need_sort, adoption, adoption_criteria
from .events import chronological_call_indices
from .project import load_project
from .storage import project_storage


METHOD = "joint_cached_hard_conditions_v5"
COARSE_THRESHOLDS = tuple(i / 100 for i in range(1, 100))
CONSECUTIVE_COUNTS = (1, 2, 3, 4, 5, 6)
COMPARISON_COMMIT_ROWS = 32
_LEGACY_HARD_CONDITIONS = tuple(
    [(reverb, category, snr) for reverb in ("none", "moderate", "strong")
     for category in CATEGORIES for snr in (10, 5)]
    + [(reverb, "clean", None) for reverb in ("moderate", "strong")])
_REPORT_REVERB_LEVELS = ("moderate", "strong")
HARD_CONDITIONS = tuple((reverb, category, snr) for reverb in _REPORT_REVERB_LEVELS
                        for category in CATEGORIES for snr in (10, 5, 0))
LEGACY_SEARCH_POLICY = {
    "method": "joint_cached_hard_conditions_v3",
    "starting_threshold": .5,
    "starting_consecutive_frames": 1,
    "coarse_thresholds": list(COARSE_THRESHOLDS),
    "threshold_step": .01,
    "consecutive_frames": list(CONSECUTIVE_COUNTS),
    "refinement": "none",
    "refinement_rounds": 0,
    "max_false_activations_per_hour": 1.,
    "hard_conditions": [{"reverb_condition": reverb, "category": category, "snr_db": snr}
                        for reverb, category, snr in _LEGACY_HARD_CONDITIONS],
    "objective": "Equal-weight mean of all 20 hard-condition recalls; dry Clean and SNR0 are excluded; missing conditions prevent a recommendation",
    "selection_order": ["clean/false-activation/latency/duration protections and complete hard-condition coverage passed", "clean protection passed", "false-activation protection passed", "lower false activations/hour when its protection is missed", "latency protection passed", "negative duration protection passed", "complete hard-condition coverage", "higher hard-condition mean recall", "higher worst hard-condition recall", "lower false activations/hour", "lower primary latency p95", "fewer consecutive frames", "lower threshold"],
    "no_feasible_candidate": "Show the conservative tradeoff separately; preserve the original runtime for microphone testing instead of silently applying the tradeoff",
    "scope": "Best among this declared finite grid; not a global optimum or independent Final result",
}
PREVIOUS_SEARCH_POLICY = dict(
    LEGACY_SEARCH_POLICY,
    method="joint_cached_hard_conditions_v4",
    selection_order=[
        "all protections and complete hard-condition coverage passed",
        "only the false-activation limit was exceeded, with a measured rate",
        "lower false activations/hour among candidates exceeding the limit",
        "higher hard-condition mean recall",
        "higher worst hard-condition recall",
        "lower false activations/hour",
        "lower primary latency p95",
        "fewer consecutive frames",
        "lower threshold",
    ],
    no_feasible_candidate="Show the diagnostic comparison and use the original runtime for microphone testing "
    "when the other protections or hard-condition coverage are not met",
)
SEARCH_POLICY = dict(PREVIOUS_SEARCH_POLICY, method=METHOD,
    hard_conditions=[{"reverb_condition": reverb, "category": category, "snr_db": snr}
                     for reverb, category, snr in HARD_CONDITIONS],
    objective="Equal-weight mean of 18 recalls across moderate and strong reverberation, SNR 10, 5 and 0 dB, and all three noise categories; missing conditions prevent a recommendation")

_SCORE_CLIP_FIELDS = ("sample_id", "kind", "category", "snr_db", "reverb_condition", "calls", "eligible_seconds")


def _measured_false_alarm_rate(value):
    return type(value) in (int, float) and math.isfinite(value) and value >= 0


def _over_false_alarm_limit(row):
    checks = row.get("constraint_checks") or {}
    negative = (row.get("metrics") or {}).get("negative") or {}
    return (checks.get("false_activations") is False
            and all(checks.get(key) is True for key in ("clean", "latency", "negative_duration", "hard_conditions"))
            and all(passed is True for key, passed in checks.items() if key != "false_activations")
            and _measured_false_alarm_rate(negative.get("fa_per_hour")))


def recommendation_is_available(row):
    """Interpret a saved row while preserving the original recommendation evidence."""
    recorded = row.get("recommendation_available")
    return recorded is None or recorded is True or (recorded is False and _over_false_alarm_limit(row))


def _point_statistics(success, latency):
    count = len(success)
    successes = int(np.count_nonzero(success))
    values = latency[success]
    p50, p95 = map(float, np.quantile(values, (.5, .95))) if successes else (None, None)
    return {"calls": count, "successes": successes,
            "recall": successes / count if count else None,
            "latency_p50_s": p50, "latency_p95_s": p95}


class PreparedScores:
    """Small metadata plus one vectorized score pass per detector setting.

    Rolling minima encode consecutive qualification. Event extraction obeys
    the same rising-edge, warmup and cooldown rules as EventDetector. Calls
    normally have one event window; overlapping/multiple calls use the exact
    earliest-unmatched assignment rule rather than counting one event twice.
    """
    def __init__(self, clips, offsets, runtime):
        self.rows = [{key: deepcopy(row[key]) for key in _SCORE_CLIP_FIELDS if key in row} for row in clips]
        self.offsets = np.asarray(offsets, dtype=np.int64)
        lengths = np.diff(self.offsets)
        self.session_starts = self.offsets[:-1][lengths > 0]
        self.session = np.repeat(np.arange(len(lengths), dtype=np.int32), lengths)
        self.local = np.arange(int(self.offsets[-1]), dtype=np.int64) - self.offsets[self.session]
        self.eligible = self.local * .08 + 1e-9 >= runtime["warmup_s"]
        self.first_eligible = self.offsets[:-1] + max(0, int(math.ceil((runtime["warmup_s"] - 1e-9) / .08)))
        self.first_eligible = self.first_eligible[self.first_eligible < self.offsets[1:]]
        self.runtime = runtime
        self.negative = np.asarray([row["kind"] == "negative" for row in self.rows], dtype=bool)
        self.negative_hours = sum(row["eligible_seconds"] for row in self.rows if row["kind"] == "negative") / 3600
        call_session, call_start, call_end, self.calls = [], [], [], []
        self.multiple = {}
        for index, row in enumerate(self.rows):
            if row["kind"] != "positive":
                continue
            positions = []
            for call in row.get("calls", []):
                positions.append(len(self.calls))
                self.calls.append(call)
                call_session.append(index)
                call_start.append(self.offsets[index] + max(0, int(math.ceil((call["start_s"] - 1e-9) / .08 - 1))))
                call_end.append(min(self.offsets[index + 1] - 1, self.offsets[index] + int(math.floor((call["end_s"] + runtime["call_postroll_s"] + 1e-9) / .08 - 1))))
            if len(positions) > 1:
                self.multiple[index] = [positions[call] for call in chronological_call_indices(row["calls"])]
        self.call_session = np.asarray(call_session, dtype=np.int64)
        self.call_start = np.asarray(call_start, dtype=np.int64)
        self.call_end = np.asarray(call_end, dtype=np.int64)
        self.end_seconds = np.asarray([call["end_s"] for call in self.calls], dtype=np.float64)
        self.clean, self.primary = [], []
        cells, hard_cells = defaultdict(list), defaultdict(list)
        for position, session in enumerate(self.call_session):
            row = self.rows[session]
            dry = not row.get("reverb_condition") or row.get("reverb_condition") == "none"
            self.clean.append(row["category"] == "clean" and dry)
            self.primary.append(row["category"] == "clean" or row.get("snr_db") in (20, 15, 10, 5))
            if dry:
                cells[f"{row['category']}:{row.get('snr_db')}"].append(position)
            hard_cells[(row.get("reverb_condition") or "none", row["category"], row.get("snr_db"))].append(position)
        self.clean = np.asarray(self.clean, dtype=bool)
        self.primary = np.asarray(self.primary, dtype=bool)
        self.cells = {key: np.asarray(value, dtype=np.int64) for key, value in cells.items()}
        self.hard_cells = {key: np.asarray(hard_cells[key], dtype=np.int64) for key in HARD_CONDITIONS}

    def rolling_scores(self, values, count):
        # float64 comparison is intentional: EventDetector compares float(score)
        # with a Python threshold. Rounding the threshold to float32 can change
        # an equality decision and is not an acceptable optimization.
        values = np.asarray(values, dtype=np.float64)
        result = values.copy()
        for shift in range(1, count):
            np.minimum(result[shift:], values[:-shift], out=result[shift:])
        result[self.local < count - 1] = -math.inf
        return result

    def events(self, rolling, threshold):
        qualified = rolling >= threshold
        starts = qualified.copy()
        starts[1:] &= ~qualified[:-1]
        starts[self.session_starts] = qualified[self.session_starts]
        starts[self.first_eligible] = qualified[self.first_eligible]
        starts &= self.eligible
        return self._apply_cooldown(np.flatnonzero(starts))

    def _apply_cooldown(self, indices):
        cooldown = self.runtime["cooldown_s"]
        if cooldown <= 0 or len(indices) < 2:
            return indices
        sessions = self.session[indices]
        conflicts = np.flatnonzero((sessions[1:] == sessions[:-1]) & (np.diff(indices) * .08 + 1e-9 < cooldown)) + 1
        if not len(conflicts):
            return indices
        keep = np.ones(len(indices), dtype=bool)
        previous_conflict = -1
        for position in conflicts.tolist():
            # A sufficiently distant preceding edge always emits. Only a
            # contiguous run of nearby edges needs the greedy cooldown rule.
            if position != previous_conflict + 1:
                prior_frame = indices[position - 1]
            frame = indices[position]
            if (frame - prior_frame) * .08 + 1e-9 >= cooldown:
                prior_frame = frame
            else:
                keep[position] = False
            previous_conflict = position
        return indices[keep]

    def grid_events(self, values):
        """Index all possible rising edges in the fixed comparison grid."""
        # A rank is the number of exact float64 grid thresholds a score meets.
        # Its ordering preserves rolling minima and both rising-edge bounds.
        ranks = np.searchsorted(COARSE_THRESHOLDS, np.asarray(values, dtype=np.float64), side="right")
        ranks = ranks.astype(np.min_scalar_type(len(COARSE_THRESHOLDS)))
        edge_ranges = {}
        for count in CONSECUTIVE_COUNTS:
            rolling = ranks.copy()
            for shift in range(1, count):
                np.minimum(rolling[shift:], ranks[:-shift], out=rolling[shift:])
            rolling[self.local < count - 1] = 0
            prior = np.empty_like(rolling)
            prior[:1] = 0
            prior[1:] = rolling[:-1]
            # At either boundary even an already qualified run is eligible.
            prior[self.session_starts] = 0
            prior[self.first_eligible] = 0
            indices = np.flatnonzero((rolling > prior) & self.eligible)
            edge_ranges[count] = indices, prior[indices], rolling[indices]
        return edge_ranges

    def summary(self, values, threshold, count, candidate, rolling=None):
        indices = self.events(self.rolling_scores(values, count) if rolling is None else rolling, threshold)
        return self._summarize_indices(indices, candidate)

    def _summarize_indices(self, indices, candidate):
        success = np.zeros(len(self.calls), dtype=bool)
        latency = np.full(len(self.calls), np.nan, dtype=np.float64)
        if len(indices) and len(self.calls):
            positions = np.searchsorted(indices, self.call_start)
            valid = positions < len(indices)
            matched = indices[np.minimum(positions, len(indices) - 1)]
            valid &= matched <= self.call_end
            valid &= self.session[matched] == self.call_session
            success[valid] = True
            latency[valid] = (self.local[matched[valid]] + 1) * .08 - self.end_seconds[valid]
            for session, calls in self.multiple.items():
                success[calls] = False
                latency[calls] = np.nan
                next_call, active = 0, []
                lower, upper = np.searchsorted(indices, self.offsets[session:session + 2])
                for frame in indices[lower:upper]:
                    timestamp = (self.local[frame] + 1) * .08
                    while next_call < len(calls) and self.calls[calls[next_call]]["start_s"] <= timestamp + 1e-9:
                        active.append(calls[next_call])
                        next_call += 1
                    active = [position for position in active if timestamp <= self.calls[position]["end_s"] + self.runtime["call_postroll_s"] + 1e-9]
                    chosen = next((position for position in active if not success[position]), None)
                    if chosen is not None:
                        success[chosen], latency[chosen] = True, timestamp - self.calls[chosen]["end_s"]
        conditions = {key: _point_statistics(success[positions], latency[positions]) for key, positions in self.cells.items()}
        noise = [stats["recall"] for key, stats in conditions.items()
                 if key.split(":")[0] in CATEGORIES and key.split(":")[1] in ("20", "15", "10", "5", "20.0", "15.0", "10.0", "5.0")]
        hard = {}
        for (reverb, category, snr), positions in self.hard_cells.items():
            key = f"{reverb}:{category}:{snr if snr is not None else 'none'}"
            # The objective needs recall only. Repeating latency quantiles for
            # every hard cell would add work without affecting any decision.
            successes = int(np.count_nonzero(success[positions]))
            hard[key] = {"calls": len(positions), "successes": successes,
                         "recall": successes / len(positions) if len(positions) else None,
                         "reverb_condition": reverb, "category": category, "snr_db": snr}
        missing = [key for key, stats in hard.items() if stats["recall"] is None]
        recalls = [stats["recall"] for stats in hard.values() if stats["recall"] is not None]
        hard_summary = {"conditions": hard, "cell_mean": float(np.mean(recalls)) if not missing else None,
                        "worst_recall": min(recalls) if not missing else None,
                        "measured_cells": len(recalls), "expected_cells": len(HARD_CONDITIONS),
                        "complete": not missing, "missing_conditions": missing}
        false = int(np.count_nonzero(self.negative[self.session[indices]]))
        return {"id": candidate["id"], "kind": candidate["kind"],
                "clean": _point_statistics(success[self.clean], latency[self.clean]),
                "primary": _point_statistics(success[self.primary], latency[self.primary]),
                "all_positive": _point_statistics(success, latency),
                "conditions": conditions, "noise_cell_mean": float(np.mean(noise)) if noise else None,
                "noise_cells_measured": len(noise),
                "hard_conditions": hard_summary,
                "negative": {"events": false, "hours": self.negative_hours,
                             "fa_per_hour": false / self.negative_hours if self.negative_hours else None}}


def _rank(item):
    summary, runtime = item["metrics"], item["runtime"]
    checks = item["constraint_checks"]
    hard = summary["hard_conditions"]
    false, latency = summary["negative"]["fa_per_hour"], summary["primary"]["latency_p95_s"]
    # Prefer candidates within the limit, then measured over-limit candidates
    # meeting every other protection. Keep the remaining rows diagnostic.
    priority = 2 if all(checks.values()) else 1 if _over_false_alarm_limit(item) else 0
    false_failure = 0 if checks["false_activations"] else (false if _measured_false_alarm_rate(false) else math.inf)
    return (priority,
            checks["clean"], checks["false_activations"], -false_failure, checks["latency"], checks["negative_duration"],
            checks["hard_conditions"],
            hard["cell_mean"] if hard["cell_mean"] is not None else -1,
            hard["worst_recall"] if hard["worst_recall"] is not None else -1,
            -false if _measured_false_alarm_rate(false) else -math.inf,
            -latency if latency is not None else -math.inf,
            -runtime["consecutive_frames"], -runtime["threshold"])


def _constraint_checks(metrics, targets):
    """Record the measured outcome of each recommendation protection."""
    clean, false, latency = metrics["clean"]["recall"], metrics["negative"]["fa_per_hour"], metrics["primary"]["latency_p95_s"]
    return {"clean": clean is not None and clean >= targets["clean_recall"],
            "false_activations": _measured_false_alarm_rate(false) and false <= targets["fa_per_hour"],
            "latency": latency is not None and latency <= targets["latency_p95_s"],
            "negative_duration": metrics["negative"]["hours"] >= targets["minimum_negative_hours"],
            "hard_conditions": metrics["hard_conditions"]["complete"]}


def recommendation_criteria(config):
    """Use the search policy's false-alarm ceiling for recommendations only."""
    return dict(adoption_criteria(config), fa_per_hour=SEARCH_POLICY["max_false_activations_per_hour"])


def _recommendation_reasons(checks, targets):
    reasons = {"clean": "Clean recall below target or unmeasured",
               "false_activations": "FA/hour target failed or unmeasured",
               "latency": "Latency p95 target failed or unmeasured",
               "negative_duration": f"Development FP duration below {targets['minimum_negative_hours']:g}h",
               "hard_conditions": "Hard noise/reverberation conditions incomplete"}
    return [reason for key, reason in reasons.items() if not checks[key]]


def _bindings(project, bundle, evaluation):
    return {"project_config_sha256": digest(project),
            "source_bundle_manifest_sha256": digest(Path(bundle) / "manifest.json"),
            "source_report_sha256": digest(Path(evaluation) / "report.json"),
            "source_clips_sha256": digest(Path(evaluation) / "clips.json"),
            "source_score_cache_sha256": digest(Path(evaluation) / "scores.npz")}


def read_recommendation(project, bundle, evaluation, output, verify_inputs=True):
    """Validate the recommendation receipt and its scoring inputs.

    Display callers that pass verify_inputs=False must invalidate their cache
    when a source file identity changes.
    """
    directory = Path(output)
    result, receipt = read_json(directory / "recommendation.json"), read_json(directory / "receipt.json")
    if verify_inputs:
        bindings = _bindings(project, bundle, evaluation)
    else:
        # Display-only callers already validated the frozen evaluation and
        # invalidate their caches on source file identity changes. Do not hash
        # hundreds of megabytes of clips at every browser status poll.
        report = read_json(Path(evaluation) / "report.json")
        completion = read_json(Path(evaluation) / "receipt.json")
        bindings = {"project_config_sha256": digest(project),
                    "source_bundle_manifest_sha256": digest(Path(bundle) / "manifest.json"),
                    "source_report_sha256": digest(Path(evaluation) / "report.json"),
                    "source_clips_sha256": completion.get("clips_sha256"),
                    "source_score_cache_sha256": report.get("score_cache_sha256")}
        if (completion.get("report_sha256") != bindings["source_report_sha256"]
                or completion.get("bundle_sha256") != bindings["source_bundle_manifest_sha256"]):
            raise ValueError("Automatic detection recommendation source completion receipt changed")
    policy_matches = any(result.get("method") == policy["method"] and result.get("search_policy") == policy
                         for policy in (SEARCH_POLICY, PREVIOUS_SEARCH_POLICY, LEGACY_SEARCH_POLICY))
    if (result.get("schema_version") != 1 or not policy_matches
            or result.get("bindings") != bindings or receipt.get("bindings") != bindings
            or receipt.get("recommendation_sha256") != digest(directory / "recommendation.json")
            or result.get("stage") != "development" or result.get("Final_used_for_selection") is not False):
        raise ValueError("Automatic detection recommendation inputs or receipt changed")
    return result


def _snr_zero_diagnostics(clips, scores, offsets, candidates, selected):
    """Replay the report's SNR 0 trials with the already selected gates."""
    from .tune import iter_replay

    rows, frames, starts = [], [], [0]
    for index, row in enumerate(clips):
        if (row["kind"] == "positive" and row.get("reverb_condition") in _REPORT_REVERB_LEVELS
                and row.get("snr_db") == 0 and row["category"] in CATEGORIES):
            block = scores[offsets[index]:offsets[index + 1]]
            rows.append(row)
            frames.append(block)
            starts.append(starts[-1] + len(block))
    if not rows:
        return {}
    frames = np.concatenate(frames)
    columns = {candidate["id"]: index for index, candidate in enumerate(candidates)}
    measured = {}
    for candidate in selected:
        model_id = candidate["id"]
        settings = {"chosen": candidate, "baseline": candidate.get("baseline")}
        by_setting = measured[model_id] = {}
        for label, setting in settings.items():
            if not setting:
                continue
            totals = {reverb: {category: [0, 0] for category in CATEGORIES}
                      for reverb in _REPORT_REVERB_LEVELS}
            for row in iter_replay(rows, frames, starts, [model_id], setting["runtime"], columns=[columns[model_id]]):
                calls = row["results"][model_id]["calls"]
                counts = totals[row["reverb_condition"]][row["category"]]
                counts[0] += len(calls)
                counts[1] += sum(call["success"] for call in calls)
            by_setting[label] = {
                reverb: {f"{category}:0": {"calls": calls, "successes": successes, "recall": successes / calls if calls else None}
                         for category, (calls, successes) in cells.items()}
                for reverb, cells in totals.items()}
    return measured


def _add_report_diagnostics(recommendation, measured):
    if not measured:
        return recommendation
    result = deepcopy(recommendation)
    for candidate in result["candidates"]:
        for label, setting in (("chosen", candidate), ("baseline", candidate.get("baseline"))):
            groups = measured.get(candidate["id"], {}).get(label)
            if groups and setting:
                reverb_conditions = setting["metrics"].setdefault("reverb_conditions", {})
                for reverb, cells in groups.items():
                    reverb_conditions.setdefault(reverb, {}).setdefault("conditions", {}).update(cells)
    return result


def report_recommendation(project, bundle, evaluation, output, recommendation, *, compute=True):
    """Supplement a verified older recommendation without rewriting its artifacts.

    Report pages may check the small cache first and run a cold replay separately.
    """
    rows = recommendation["candidates"]
    def has_diagnostics(setting):
        groups = setting["metrics"].get("reverb_conditions", {})
        return all(f"{category}:0" in groups.get(reverb, {}).get("conditions", {})
                   for reverb in _REPORT_REVERB_LEVELS for category in CATEGORIES)

    if all(has_diagnostics(row) and (not row.get("baseline") or has_diagnostics(row["baseline"])) for row in rows):
        return recommendation
    publication = Path(output) / "recommendation.json"
    evaluation = Path(evaluation)
    sources = [evaluation / name for name in ("clips.json", "scores.npz")]
    if not all(path.is_file() for path in sources):
        return recommendation

    def evidence():
        sources_identity = []
        for path in sources:
            stat = path.stat()
            sources_identity.append([stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino])
        return {"schema_version": 2, "sources": sources_identity,
                "bindings": recommendation["bindings"], "recommendation_sha256": digest(publication)}

    binding = evidence()
    cache = publication.parent.parent / ("report_diagnostics_" + binding["recommendation_sha256"][:24] + ".json")
    if cache.is_file():
        try:
            saved = read_json(cache)
            if saved.get("binding") == binding and saved.get("checksum") == identity(saved["measured"]):
                return _add_report_diagnostics(recommendation, saved["measured"])
        except (OSError, ValueError, KeyError, AttributeError, TypeError):
            pass  # Rebuild a disposable projection from verified evidence.
    if not compute:
        return None

    if read_recommendation(project, bundle, evaluation, output) != recommendation:
        raise ValueError("Recommendation changed while preparing report diagnostics")
    from .selection import verified_evaluation
    _, _, _, _, clips, scores, offsets, candidates = verified_evaluation(project, bundle, evaluation)
    measured = _snr_zero_diagnostics(clips, scores, offsets, candidates, rows)
    if evidence() != binding:
        raise ValueError("Evaluation evidence changed while preparing report diagnostics")
    write_json(cache, {"binding": binding, "measured": measured, "checksum": identity(measured)})
    return _add_report_diagnostics(recommendation, measured)


def _comparison_rows(path):
    """Preserve checked rows and repair only an interrupted final append."""
    if not path.exists():
        return
    with path.open("r+b") as stream:
        while True:
            offset = stream.tell()
            raw = stream.readline()
            if not raw:
                return
            terminated = raw.endswith(b"\n")
            try:
                line = raw.decode("utf-8" if offset else "utf-8-sig")
                if not line.strip():
                    continue
                row = json.loads(line)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if terminated:
                    raise
                # Only an unterminated tail can be an interrupted append.
                # The caller has already checked the search binding and all
                # preceding comparison checksums before reaching this line.
                stream.truncate(offset)
                stream.flush()
                os.fsync(stream.fileno())
                return
            yield row
            if not terminated:
                stream.write(b"\n")
                stream.flush()
                os.fsync(stream.fileno())
                return


@contextmanager
def _comparison_appender(path):
    pending = []

    def append(row):
        pending.append(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")

    def flush():
        nonlocal pending
        if pending:
            # A failed append may already have written bytes. The journal
            # reader checks them on retry; never append the same batch again.
            rows, pending = pending, []
            with path.open("a", encoding="utf-8") as stream:
                stream.writelines(rows)
                stream.flush()
                os.fsync(stream.fileno())

    try:
        yield append, flush
    finally:
        # Explicit pause and callback exceptions still preserve completed rows.
        flush()


@project_storage
def recommend(project, bundle, evaluation, output, progress_callback=None, *, pause_requested=None):
    """Recommend one jointly searched gate for every single and mean candidate.

    Interrupted searches resume only matching, completed comparison records.
    A completed directory is immutable. New source evidence requires a new
    output directory. GPU cache recommendations describe that exact numerical
    protocol; they do not certify CPU microphone/deployment decisions.
    """
    from .selection import _verified_evaluation_snapshot
    root, config = load_project(project)
    if (root / "final_lock.json").exists():
        raise ValueError("Final is frozen; start a versioned experiment before automatic recommendation")
    bundle, evaluation, output = map(lambda value: Path(value).resolve(), (bundle, evaluation, output))
    if any(output == source or output.is_relative_to(source) or source.is_relative_to(output) for source in (bundle, evaluation)):
        raise ValueError("Recommendation output must not modify or contain the source bundle/evaluation")
    def completed():
        if not (output / "receipt.json").exists():
            return None
        saved = read_recommendation(project, bundle, evaluation, output)
        return {"recommendation": str(output / "recommendation.json"), "receipt": str(output / "receipt.json"),
                "candidates": saved["candidates"], "network_rerun": False, "selection_applied": False}

    if result := completed():
        return result
    if pause_requested and pause_requested():
        raise EvaluationPaused()
    score_clips = []

    def collect_clip(clip):
        score_clips.append({key: clip[key] for key in _SCORE_CLIP_FIELDS if key in clip})

    # The snapshot reader still validates every row and hashes the archive.
    # Keep the search's small projection during that pass.
    verified, bindings = _verified_evaluation_snapshot(project, bundle, evaluation, visit_clip=collect_clip)
    root, config, package, report, _, scores, offsets, candidates = verified
    prepared = PreparedScores(score_clips, offsets, package["runtime"])
    del score_clips
    if _bindings(project, bundle, evaluation) != bindings:
        raise ValueError("Automatic detection recommendation inputs changed during verification")
    protocol = report.get("execution", {}).get("scoring_protocol", "reference_cpu_session_v1")
    cpu = report.get("execution", {}).get("backend", "cpu") == "cpu" and protocol == "reference_cpu_session_v1"
    declaration = {"bindings": bindings, "search_policy": SEARCH_POLICY,
                   "candidates": candidates, "adoption_criteria": adoption_criteria(config),
                   "recommendation_criteria": recommendation_criteria(config)}
    if any(_calls_need_sort(clip) for clip in prepared.rows):
        declaration["call_matching"] = CALL_MATCHING_REVISION
    journal = output / "comparisons.jsonl"
    comparisons = defaultdict(dict)
    with writer_lock(output), _comparison_appender(journal) as (append_comparison, flush_comparisons):
        if result := completed():
            return result
        declaration_path = output / "search.json"
        if declaration_path.exists():
            if read_json(declaration_path) != declaration:
                raise ValueError("Resumable detection search inputs or policy changed; use a new directory")
        elif any(path.name != ".writer.lock" for path in output.iterdir()):
            raise ValueError("Recommendation output is not a matching resumable search")
        else:
            write_json(declaration_path, declaration)
        for row in _comparison_rows(journal):
            if (row.get("candidate") not in {candidate["id"] for candidate in candidates}
                    or row.get("checksum") != identity({key: value for key, value in row.items() if key != "checksum"})):
                raise ValueError("Resumable detection comparison record changed")
            entry = row["entry"]
            key = (entry["runtime"]["threshold"], entry["runtime"]["consecutive_frames"])
            if key[0] not in COARSE_THRESHOLDS or key[1] not in CONSECUTIVE_COUNTS:
                raise ValueError("Resumable detection comparison is outside the declared fixed grid")
            comparisons[row["candidate"]][key] = entry
        selected = []
        total_coarse = len(candidates) * len(COARSE_THRESHOLDS) * len(CONSECUTIVE_COUNTS)
        completed = 0
        for column, candidate in enumerate(candidates):
            cache = comparisons[candidate["id"]]
            edge_ranges = None
            def compare(threshold, rank, count):
                nonlocal completed, edge_ranges
                if pause_requested and pause_requested():
                    raise EvaluationPaused()
                key = (threshold, count)
                if key not in cache:
                    if edge_ranges is None:
                        edge_ranges = prepared.grid_events(scores[:, column])
                    positions, lower, upper = edge_ranges[count]
                    indices = prepared._apply_cooldown(positions[(lower < rank) & (rank <= upper)])
                    runtime = dict(package["runtime"], threshold=threshold, consecutive_frames=count)
                    metrics = prepared._summarize_indices(indices, candidate)
                    entry = {"runtime": runtime, "metrics": metrics, "adoption": adoption([metrics], config, candidate["id"]),
                             "constraint_checks": _constraint_checks(metrics, declaration["recommendation_criteria"])}
                    row = {"candidate": candidate["id"], "entry": entry}
                    append_comparison(dict(row, checksum=identity(row)))
                    cache[key] = entry
                completed += 1
                if completed % COMPARISON_COMMIT_ROWS == 0 or completed == total_coarse:
                    flush_comparisons()
                if progress_callback:
                    progress_callback({"phase": "runtime_recommendation", "candidate": candidate["id"],
                                       "done": completed, "completed": completed,
                                       "total": total_coarse,
                                       "unit": "조합", "label": "모델별 감지 설정 비교",
                                       "threshold": threshold, "consecutive_frames": count})
                return cache[key]
            for rank, threshold in enumerate(COARSE_THRESHOLDS, 1):
                for count in CONSECUTIVE_COUNTS:
                    compare(threshold, rank, count)
            baseline = cache[(.5, 1)]
            best = deepcopy(max(cache.values(), key=_rank))
            checks = best["constraint_checks"]
            within_limit = all(checks.values())
            over_limit = _over_false_alarm_limit(best)
            status = "recommended" if within_limit else (
                "recommended_over_false_alarm_limit" if over_limit else "no_feasible_candidate")
            best.update(id=candidate["id"], kind=candidate["kind"],
                        passed=best["adoption"]["passed"],
                        status=status,
                        recommendation_available=within_limit or over_limit,
                        protection_passed=all(value for key, value in checks.items() if key != "hard_conditions"),
                        recommendation_reasons=_recommendation_reasons(checks, declaration["recommendation_criteria"]),
                        original_runtime=deepcopy(package["runtime"]),
                        baseline=baseline, tested_combinations=len(cache),
                        source_scoring_protocol=protocol, deployment_backend_verified=cpu,
                        verification_scope="reference_cpu_scores" if cpu else "cached_score_protocol_only")
            selected.append(best)
            print(f"Detection settings: {candidate['id']} threshold={best['runtime']['threshold']:g} frames={best['runtime']['consecutive_frames']} recommendation_available={best['recommendation_available']} targets_passed={best['passed']}", flush=True)
            del edge_ranges
        result = {"schema_version": 1, "method": METHOD, "stage": "development", "created_at": now(),
                  "bindings": bindings, "search_policy": SEARCH_POLICY,
                  "adoption_criteria": declaration["adoption_criteria"],
                  "recommendation_criteria": declaration["recommendation_criteria"], "candidates": selected,
                  "selection_applied": False, "network_rerun": False, "Final_used_for_selection": False}
        # These cells are already part of the search objective, including at
        # SNR 0. Keep the detailed report format without replaying them.
        for candidate in selected:
            for setting in (candidate, candidate["baseline"]):
                metrics = setting["metrics"]
                cells = metrics["hard_conditions"]["conditions"]
                metrics["reverb_conditions"] = {
                    reverb: {"conditions": {f"{category}:0": cells[f"{reverb}:{category}:0"] for category in CATEGORIES}}
                    for reverb in _REPORT_REVERB_LEVELS}
        if _bindings(project, bundle, evaluation) != bindings:
            raise ValueError("Automatic detection recommendation inputs changed during search")
        flush_comparisons()
        write_json(output / "recommendation.json", result)
        write_json(output / "receipt.json", {"schema_version": 1, "bindings": bindings,
                   "recommendation_sha256": digest(output / "recommendation.json"), "completed_at": now()})
    return {"recommendation": str(output / "recommendation.json"), "receipt": str(output / "receipt.json"),
            "candidates": result["candidates"], "network_rerun": False, "selection_applied": False}
