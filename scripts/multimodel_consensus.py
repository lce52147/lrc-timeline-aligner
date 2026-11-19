"""Pure multi-model consensus windowing and guard logic.

The module deliberately has no audio, model, filesystem, or production-state
dependencies. Runtime orchestration lives in multimodel_align.py.
"""
from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math
import os
from pathlib import Path
import re
from statistics import median
from typing import Mapping, Sequence
from functools import lru_cache

import file_digest
import runtime_paths


TAU_SECONDS = 0.10
MIN_SHIFT_SECONDS = 0.50
COLLISION_SECONDS = 0.20
PROTOCOL_REVISION = "multimodel-align-v3-g8-g9"
MODEL_SPECS = (
    "mms",
    "mms1b:eng:roman",
    "mms1b:jpn:native",
    "en-ctc:facebook/wav2vec2-large-960h-lv60-self:roman",
    "en-ctc:jonatasgrosman/wav2vec2-large-xlsr-53-english:roman",
    "en-ctc:torchaudio:roman",
    "ja-ctc:jonatasgrosman/wav2vec2-large-xlsr-53-japanese:native",
)

# Opt-in experiment models (never in MODEL_SPECS; see extra_model_specs()).
KARAOKE_JA_REPO = "NextFire/mms-300m-ForcedAligner-karaoke-ja-Latn"
KARAOKE_JA_SPEC = f"en-ctc:{KARAOKE_JA_REPO}:roman"
EXTRA_MODELS_ENV = "LRC_MULTIMODEL_EXTRA_MODELS"

HF_MODEL_REVISIONS = {
    "facebook/mms-1b-all": "3d33597edbdaaba14a8e858e2c8caa76e3cec0cd",
    KARAOKE_JA_REPO: "2ab2b5f46539ee284703c281f286b01d2410ee12",
    "facebook/wav2vec2-large-960h-lv60-self": "54074b1c16f4de6a5ad59affb4caa8f2ea03a119",
    "jonatasgrosman/wav2vec2-large-xlsr-53-english": "569a6236e92bd5f7652a0420bfe9bb94c5664080",
    "jonatasgrosman/wav2vec2-large-xlsr-53-japanese": "cf031e020336460d15a417eba710bbc5bb43be9a",
}


def extra_model_specs(value: str | None = None) -> tuple[str, ...]:
    """Opt-in model specs from LRC_MULTIMODEL_EXTRA_MODELS (comma/semicolon separated).

    Only ``en-ctc:<pinned repo>:roman|native`` and ``ja-ctc:...`` forms are accepted,
    so an experiment can never pull an unpinned model. Specs already in MODEL_SPECS
    are ignored. Invalid entries fail loudly instead of being skipped.
    """
    raw = os.environ.get(EXTRA_MODELS_ENV, "") if value is None else value
    specs: list[str] = []
    for item in re.split(r"[,;]", raw or ""):
        spec = item.strip()
        if not spec or spec in MODEL_SPECS or spec in specs:
            continue
        parts = spec.split(":", 2)
        if len(parts) != 3 or parts[0] not in {"en-ctc", "ja-ctc"} or parts[2] not in {"roman", "native"}:
            raise RuntimeError(f"{EXTRA_MODELS_ENV}: unsupported model spec: {spec}")
        if parts[1] == "torchaudio" or parts[1] not in HF_MODEL_REVISIONS:
            raise RuntimeError(f"{EXTRA_MODELS_ENV}: unpinned model repo: {parts[1]}")
        specs.append(spec)
    return tuple(specs)


def active_model_specs(value: str | None = None) -> tuple[str, ...]:
    """MODEL_SPECS plus any opt-in extra specs; the cache identity uses this list."""
    return tuple(MODEL_SPECS) + extra_model_specs(value)


_WEIGHT_NAME = re.compile(
    r"^(?:pytorch_model|model|adapter(?:\.[^/]+)?)-?\d*(?:-of-\d+)?\.(?:bin|safetensors)$"
)


def _sha256_file(path: Path) -> str:
    return file_digest.sha256(path)


def _hf_snapshot(repo: str, revision: str | None = None) -> Path | None:
    roots = runtime_paths.hf_hub_cache_candidates()
    repo_dir_name = "models--" + repo.replace("/", "--")
    for root in dict.fromkeys(roots):
        repo_dir = root / repo_dir_name
        snapshots = repo_dir / "snapshots"
        if not snapshots.is_dir():
            continue
        if revision:
            candidate = snapshots / revision
            if candidate.is_dir():
                return candidate
            continue
        ref = repo_dir / "refs" / "main"
        if ref.is_file():
            ref_revision = ref.read_text(encoding="utf-8").strip()
            candidate = snapshots / ref_revision
            if candidate.is_dir():
                return candidate
        found = sorted(item for item in snapshots.iterdir() if item.is_dir())
        if len(found) == 1:
            return found[0]
    return None


def _snapshot_weights(snapshot: Path) -> tuple[Path, ...]:
    files = sorted(
        item for item in snapshot.iterdir()
        if item.is_file() and _WEIGHT_NAME.fullmatch(item.name)
    )
    if any(item.name.startswith("model") and item.suffix == ".safetensors" for item in files):
        files = [item for item in files if not item.name.startswith("pytorch_model")]
    return tuple(files)


def _snapshot_blob(snapshot: Path) -> str:
    files = _snapshot_weights(snapshot)
    if not files:
        return "UNVERIFIED"
    blobs: list[str] = []
    for item in files:
        resolved = item.resolve()
        blob = resolved.name
        if not re.fullmatch(r"[0-9a-f]{64}", blob):
            blob = _sha256_file(resolved)
        blobs.append(f"{item.name}:{blob}")
    return hashlib.sha256("\n".join(blobs).encode("utf-8")).hexdigest()


def hf_model_load_options(repo: str) -> dict[str, object]:
    revision = HF_MODEL_REVISIONS.get(repo)
    if revision is None:
        raise RuntimeError(f"unpinned Hugging Face model: {repo}")
    snapshot = _hf_snapshot(repo, revision)
    if snapshot is None:
        raise RuntimeError(f"pinned Hugging Face snapshot unavailable: {repo}@{revision}")
    weights = _snapshot_weights(snapshot)
    if not weights:
        raise RuntimeError(f"pinned Hugging Face weights unavailable: {repo}@{revision}")
    return {
        "revision": revision,
        "local_files_only": True,
        "use_safetensors": any(
            item.name.startswith("model") and item.suffix == ".safetensors"
            for item in weights
        ),
    }


def _torch_blob(filename: str) -> str:
    roots = []
    torch_home = os.environ.get("TORCH_HOME")
    if torch_home:
        root = Path(torch_home)
        roots.extend((root / "hub" / "checkpoints", root / "checkpoints"))
    roots.append(Path.home() / ".cache" / "torch" / "hub" / "checkpoints")
    for root in dict.fromkeys(roots):
        path = root / filename
        if path.is_file():
            return _sha256_file(path)
    return "UNVERIFIED"


@lru_cache(maxsize=None)
def model_identity(spec: str) -> dict[str, str]:
    """Return local revision/blob evidence; unresolved evidence stays explicit."""
    value = str(spec)
    if value == "mms":
        return {
            "model_revision": "torchaudio:MMS_FA:model.pt",
            "model_blob_sha256": _torch_blob("model.pt"),
        }
    if value.startswith("en-ctc:torchaudio:"):
        return {
            "model_revision": "torchaudio:WAV2VEC2_ASR_LARGE_960H:wav2vec2_fairseq_large_ls960_asr_ls960.pth",
            "model_blob_sha256": _torch_blob("wav2vec2_fairseq_large_ls960_asr_ls960.pth"),
        }
    if value.startswith("mms1b:"):
        repo = "facebook/mms-1b-all"
    elif value.startswith("en-ctc:") or value.startswith("ja-ctc:"):
        parts = value.split(":", 2)
        repo = parts[1]
    else:
        return {"model_revision": "UNVERIFIED", "model_blob_sha256": "UNVERIFIED"}
    snapshot = _hf_snapshot(repo, HF_MODEL_REVISIONS.get(repo))
    if snapshot is None:
        return {"model_revision": "UNVERIFIED", "model_blob_sha256": "UNVERIFIED"}
    return {
        "model_revision": snapshot.name,
        "model_blob_sha256": _snapshot_blob(snapshot),
    }


@dataclass(frozen=True)
class ConsensusOverride:
    entry_index: int
    seconds: float
    support_families: tuple[str, ...]
    model_times: tuple[tuple[str, float], ...]
    near_written_families: tuple[str, ...]
    guards: tuple[tuple[str, bool], ...]


def model_family(model: str) -> str:
    """Map model variants to the family that counts as one vote."""
    value = str(model).lower()
    if value == "mms" or value.startswith("mms:"):
        return "mms"
    if value.startswith("mms1b") or "mms-1b" in value:
        return "mms1b"
    if value.startswith("ja-ctc") or "japanese" in value or "ja-xlsr" in value:
        return "ja-ctc"
    if (
        value.startswith("en-ctc")
        or "english" in value
        or "en-large" in value
        or "torchaudio" in value
    ):
        return "en-ctc"
    return value


def build_windows(
    written_times: Sequence[float],
    statuses: Sequence[str],
    texts: Sequence[str] | None = None,
) -> tuple[dict[str, object], ...]:
    """Build the exact bounded windows required by the consensus spec."""
    if len(written_times) != len(statuses):
        raise ValueError("written_times/statuses cardinality mismatch")
    if texts is not None and len(texts) != len(written_times):
        raise ValueError("texts cardinality mismatch")
    selected = [
        index for index, status in enumerate(statuses) if status == "selected_valid"
    ]
    windows: list[dict[str, object]] = []
    for index, status in enumerate(statuses):
        if status != "provisional_unresolved":
            continue
        prior = [other for other in selected if other < index]
        if prior:
            start_index = prior[-1]
            start = float(written_times[start_index])
        else:
            start_index = index
            start = max(0.0, float(written_times[index]) - 8.0)
        following = [
            other for other in selected
            if other > index and float(written_times[other]) > start + 0.5
        ]
        end = float(written_times[following[0]]) if following else start + 30.0
        actual_start = max(0.0, start - 0.3)
        actual_end = end - 0.05
        if actual_end <= actual_start:
            actual_end = actual_start + 0.5
        window_texts = list(texts[start_index:index + 1]) if texts is not None else []
        windows.append({
            "entry_index": index,
            "start": round(actual_start, 6),
            "end": round(actual_end, 6),
            "text_start_index": start_index,
            "target_offset": index - start_index,
            "texts": window_texts,
        })
    return tuple(windows)


def _finite(value: object) -> bool:
    try:
        return math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def _family_points(
    model_times: Mapping[str, object],
) -> list[tuple[float, str, str]]:
    points: list[tuple[float, str, str]] = []
    for model, value in model_times.items():
        if not _finite(value):
            continue
        point = float(value)
        if point < 0:
            continue
        points.append((point, model_family(str(model)), str(model)))
    return sorted(points, key=lambda item: (item[0], item[1], item[2]))


def _best_cluster(
    model_times: Mapping[str, object],
    tau: float,
) -> tuple[float, tuple[str, ...], tuple[tuple[str, float], ...]] | None:
    points = _family_points(model_times)
    if not points:
        return None
    candidates: list[
        tuple[int, float, float, tuple[str, ...], tuple[tuple[str, float], ...]]
    ] = []
    for left_time, _, _ in points:
        cluster = [
            point for point in points
            if 0.0 <= point[0] - left_time <= tau + 1e-9
        ]
        by_family: dict[str, list[tuple[float, str]]] = {}
        for point, family, model in cluster:
            by_family.setdefault(family, []).append((point, model))
        representatives = {
            family: median(value for value, _ in values)
            for family, values in by_family.items()
        }
        support = tuple(sorted(representatives))
        family_times = tuple((family, representatives[family]) for family in support)
        center = float(median(representatives.values()))
        span = max(representatives.values()) - min(representatives.values())
        candidates.append((len(support), span, center, support, family_times))
    chosen = min(
        candidates,
        key=lambda item: (-item[0], item[1], item[2], item[3]),
    )
    return chosen[2], chosen[3], chosen[4]


def model_disagreement_review(
    written_times: Sequence[float],
    statuses: Sequence[str],
    model_outputs: Mapping[int | str, Mapping[str, object]],
    windows: Sequence[Mapping[str, object]],
    *,
    tau: float = TAU_SECONDS,
    min_disagreement: float = 1.0,
) -> dict[int, dict[str, object]]:
    """Find review-only model disagreements without proposing a new time."""
    if len(written_times) != len(statuses):
        raise ValueError("written_times/statuses cardinality mismatch")
    windows_by_entry: dict[int, tuple[float, float]] = {}
    for window in windows:
        try:
            index = int(window["entry_index"])
            start = float(window["start"])
            end = float(window["end"])
        except (KeyError, TypeError, ValueError):
            continue
        if 0 <= index < len(statuses) and math.isfinite(start) and math.isfinite(end) and start <= end:
            windows_by_entry[index] = (start, end)

    reviewed: dict[int, dict[str, object]] = {}
    for raw_index, values in model_outputs.items():
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if not (0 <= index < len(statuses)) or index not in windows_by_entry:
            continue
        if not isinstance(values, Mapping):
            continue
        start, end = windows_by_entry[index]
        written = float(written_times[index])
        triggers: list[str] = []
        mms_time = values.get("mms")
        if _finite(mms_time) and start <= float(mms_time) <= end:
            if abs(float(mms_time) - written) > min_disagreement:
                triggers.append("mms")
        cluster = _best_cluster(values, tau)
        cluster_time = None
        cluster_families: tuple[str, ...] = ()
        if cluster is not None:
            cluster_time, cluster_families, _ = cluster
            if (
                len(cluster_families) >= 3
                and start <= cluster_time <= end
                and abs(cluster_time - written) > min_disagreement
            ):
                triggers.append("cluster")
        if triggers:
            reviewed[index] = {
                "entry_index": index,
                "reason": "model-disagreement",
                "written_time": written,
                "mms_time": float(mms_time) if _finite(mms_time) else None,
                "best_cluster_time": cluster_time,
                "cluster_families": list(cluster_families),
                "triggers": triggers,
            }
    return reviewed


def _raw_order_violation(
    index: int,
    seconds: float,
    raw_anchors: Sequence[tuple[int, float]],
) -> bool:
    return any(
        (other > index and value <= seconds)
        or (other < index and value >= seconds)
        for other, value in raw_anchors
    )


def choose_consensus_overrides(
    written_times: Sequence[float],
    statuses: Sequence[str],
    model_outputs: Mapping[int | str, Mapping[str, object]],
    raw_anchors: Sequence[tuple[int, float]] = (),
    *,
    tau: float = TAU_SECONDS,
    min_shift: float = MIN_SHIFT_SECONDS,
    collision: float = COLLISION_SECONDS,
) -> dict[int, ConsensusOverride]:
    """Return only gated provisional-row rewrites."""
    if len(written_times) != len(statuses):
        raise ValueError("written_times/statuses cardinality mismatch")
    proposed: dict[int, ConsensusOverride] = {}
    for raw_index, values in model_outputs.items():
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if not (0 <= index < len(statuses)):
            continue
        if statuses[index] != "provisional_unresolved":
            continue
        cluster = _best_cluster(values, tau)
        if cluster is None:
            continue
        consensus, support, _ = cluster
        near = tuple(sorted({
            model_family(model)
            for model, value in values.items()
            if _finite(value) and abs(float(value) - float(written_times[index])) <= tau + 1e-9
        }))
        clean_support = tuple(family for family in support if family not in near)
        g2 = not _raw_order_violation(index, consensus, raw_anchors)
        g10 = len(clean_support) >= 3
        g8 = "mms" in clean_support
        g4 = abs(consensus - float(written_times[index])) > min_shift
        g5_initial = len(near) < 3
        if not (g2 and g10 and g8 and g4 and g5_initial):
            continue
        proposed[index] = ConsensusOverride(
            entry_index=index,
            seconds=consensus,
            support_families=support,
            model_times=tuple(sorted(
                (str(model), float(value))
                for model, value in values.items()
                if _finite(value)
            )),
            near_written_families=near,
            guards=(
                ("G2_raw_order", g2),
                ("G10_clean_family_support", g10),
                ("G4_shift", g4),
                ("G5_near_written", g5_initial),
                ("G8_mms_support", g8),
            ),
        )

    active = set(proposed)
    while active:
        rewritten = {
            index: (
                proposed[index].seconds
                if index in active
                else float(written_times[index])
            )
            for index in range(len(written_times))
        }
        revoke: set[int] = set()
        active_list = sorted(active)
        for index in active_list:
            for other in range(len(written_times)):
                if other == index:
                    continue
                if abs(rewritten[index] - rewritten[other]) <= collision + 1e-9:
                    if other in active:
                        if other > index:
                            revoke.update((index, other))
                    else:
                        revoke.add(index)
                elif other in active and other > index:
                    if rewritten[index] > rewritten[other] + 1e-9:
                        revoke.update((index, other))
        if not revoke:
            break
        active.difference_update(revoke)
    return {
        index: replace(
            proposed[index],
            guards=proposed[index].guards + (("G9_monotonic_order", True),),
        )
        for index in sorted(active)
    }


ORDER_MIN_GAP_SECONDS = 0.05
ORDER_FORCED_GAP_SECONDS = 0.01


@dataclass(frozen=True)
class OrderReplacement:
    entry_index: int
    seconds: float
    old_seconds: float
    method: str  # "model-candidate" | "interpolated" | "forced"
    reason: str

    @property
    def forced(self) -> bool:
        return self.method == "forced"


def enforce_lyric_order(
    times: Sequence[float],
    movable: Sequence[bool],
    model_outputs: Mapping[int | str, Mapping[str, object]] | None = None,
    weights: Sequence[float] | None = None,
    silences: Sequence[tuple[float, float]] = (),
) -> dict[int, OrderReplacement]:
    """Re-place rows whose time falls before an earlier lyric row.

    A row is a violator when it is earlier than the largest time before it.
    Movable violators (provisional rows that no stage vouched for) are
    re-placed between the last good time and the next row that is already
    in order: a model candidate time when one lies near the even spread of
    the run, else the even spread itself. A non-movable violator is forced
    to just after its predecessor ("forced") so the output stays monotone;
    the caller must mark forced rows for review. With ``weights`` (sung
    letters per row) the spread gives each line a share of the gap in
    proportion to its text, so a long line is not squeezed into the same
    time as a short one; without it the spread is even. When the next row
    in order starts right after a silence (``silences``: start, end), the
    last re-placed line is sung up to the start of that silence, so the
    spread ends there.
    """
    n = len(times)
    if len(movable) != n:
        raise ValueError("times/movable cardinality mismatch")
    outputs: dict[int, Mapping[str, object]] = {}
    for raw_index, values in (model_outputs or {}).items():
        try:
            outputs[int(raw_index)] = values
        except (TypeError, ValueError):
            continue
    result: dict[int, OrderReplacement] = {}
    floor = -math.inf
    i = 0
    while i < n:
        if times[i] >= floor:
            floor = times[i]
            i += 1
            continue
        end = i
        while end < n and times[end] < floor:
            end += 1
        # [i, end) violate the order; times[end] (if any) is in order.
        upper = times[end] if end < n else None
        run = list(range(i, end))
        movable_run = [k for k in run if movable[k]]
        for k in run:
            if not movable[k]:
                # Pinned row behind the floor: nothing may move it.
                result[k] = OrderReplacement(
                    k, floor + ORDER_FORCED_GAP_SECONDS, times[k], "forced",
                    "non-movable row earlier than its predecessor",
                )
        if not movable_run:
            floor += ORDER_FORCED_GAP_SECONDS * len(run)
            i = end
            continue
        if upper is None:
            gaps = [b - a for a, b in zip(times, times[1:]) if b > a]
            step = float(median(gaps)) if gaps else 1.0
            upper = floor + step * (len(movable_run) + 1)
        span = upper - floor
        count = len(movable_run)
        if span < ORDER_MIN_GAP_SECONDS * (count + 1):
            for position, k in enumerate(movable_run, 1):
                result[k] = OrderReplacement(
                    k, floor + ORDER_FORCED_GAP_SECONDS * position, times[k],
                    "forced", "no room between neighbours",
                )
            floor += ORDER_FORCED_GAP_SECONDS * count
            i = end
            continue
        spacing = span / (count + 1)
        shares = None
        if weights is not None and len(weights) == n and i > 0:
            parts = [max(1.0, float(weights[i - 1]))] + [
                max(1.0, float(weights[k])) for k in movable_run
            ]
            sung_end = upper
            for silence_start, silence_end in silences:
                if abs(silence_end - upper) <= SPAN_COLLISION_SECONDS and floor < silence_start < upper:
                    sung_end = silence_start
                    break
            scale = (sung_end - floor) / span
            shares = [scale * sum(parts[:p]) / sum(parts) for p in range(1, count + 1)]
        previous = floor
        for position, k in enumerate(movable_run, 1):
            expected = floor + (
                span * shares[position - 1] if shares is not None else spacing * position
            )
            lo = previous + ORDER_MIN_GAP_SECONDS
            hi = upper - ORDER_MIN_GAP_SECONDS * (count - position + 1)
            pool = [
                float(value)
                for value in (outputs.get(k) or {}).values()
                if _finite(value) and lo <= float(value) <= hi
            ]
            best = min(pool, key=lambda v: abs(v - expected), default=None)
            if best is not None and abs(best - expected) <= spacing / 2:
                seconds, method = best, "model-candidate"
            else:
                seconds, method = expected, "interpolated"
            result[k] = OrderReplacement(
                k, seconds, times[k], method,
                "earlier than its lyric predecessor",
            )
            previous = seconds
        floor = previous
        i = end
    return result


def consensus_report(
    overrides: Mapping[int, ConsensusOverride],
) -> list[dict[str, object]]:
    return [
        {
            "entry_index": item.entry_index,
            "time": round(item.seconds, 6),
            "source": "multi-model-consensus",
            "support_families": list(item.support_families),
            "model_times": dict(item.model_times),
            "near_written_families": list(item.near_written_families),
            "guards": dict(item.guards),
        }
        for item in overrides.values()
    ]


# --- CHOIR2A: span rescue -------------------------------------------------
# The per-row windows above align only the text from the previous trusted row
# up to the target line, in a window that ends at the next trusted row. The
# aligner is free to stretch that prefix over the whole window, so on a long
# window (or when CTC itself is off) the cloud is noise. A span window aligns
# the whole text between two trusted rows, with both trusted lines inside the
# audio, and reads every line from one alignment. A coherent span cloud may
# replace a CTC time that is a large outlier versus it; rows it does not
# explain keep their time.
SPAN_PROTOCOL_REVISION = "multimodel-span-v2"
SPAN_TAU_SECONDS = 0.60
SPAN_MIN_FAMILIES = 2
SPAN_MIN_MODELS = 3
SPAN_COLLAPSE_SECONDS = 0.30
SPAN_COLLISION_SECONDS = 0.30
SPAN_MIN_SECONDS_PER_CHAR = 0.08
SPAN_MIN_SHIFT_SECONDS = 0.60
SPAN_TAIL_SECONDS = 4.0
SPAN_ORDER_GAP_SECONDS = 0.05
SUSPECT_OUTLIER_SECONDS = 2.0
SUSPECT_MIN_MODELS = 4
COMPRESSED_GAP_SECONDS = 1.2
COMPRESSED_MIN_RUN = 3
ONSET_HOP_SECONDS = 0.05
ONSET_GAP_DB = -40.0
ONSET_GAP_SECONDS = 0.8
ONSET_DIP_DB = -35.0
ONSET_DIP_SECONDS = 0.2
ONSET_MODEL_HINT_SECONDS = 2.5
ONSET_STEP_DB = 12.0
ONSET_STEP_WINDOW_SECONDS = 1.0
CTC_RIVAL_LEAD = 2
ACTIVE_END_MARGIN_SECONDS = 1.0


def suspect_rows(
    written_times: Sequence[float],
    statuses: Sequence[str],
    model_outputs: Mapping[int | str, Mapping[str, object]],
    *,
    outlier: float = SUSPECT_OUTLIER_SECONDS,
    compressed_gap: float = COMPRESSED_GAP_SECONDS,
    compressed_run: int = COMPRESSED_MIN_RUN,
) -> dict[int, str]:
    """Provisional rows whose CTC time cannot be trusted at face value.

    "cloud-outlier": the model median is more than ``outlier`` seconds from
    the written time. "compressed-run": at least ``compressed_run``
    consecutive provisional rows with gaps under ``compressed_gap``.
    """
    if len(written_times) != len(statuses):
        raise ValueError("written_times/statuses cardinality mismatch")
    suspects: dict[int, str] = {}
    for raw_index, values in model_outputs.items():
        try:
            index = int(raw_index)
        except (TypeError, ValueError):
            continue
        if not (0 <= index < len(statuses)) or statuses[index] != "provisional_unresolved":
            continue
        finite = [float(v) for v in values.values() if _finite(v)]
        if len(finite) >= SUSPECT_MIN_MODELS and abs(
            float(median(finite)) - float(written_times[index])
        ) > outlier:
            suspects[index] = "cloud-outlier"
    n = len(written_times)
    i = 0
    while i < n:
        if statuses[i] != "provisional_unresolved":
            i += 1
            continue
        j = i
        while (
            j + 1 < n
            and statuses[j + 1] == "provisional_unresolved"
            and float(written_times[j + 1]) - float(written_times[j]) < compressed_gap
        ):
            j += 1
        if j - i + 1 >= compressed_run:
            for k in range(i, j + 1):
                suspects.setdefault(k, "compressed-run")
        i = j + 1
    return suspects


def build_span_windows(
    written_times: Sequence[float],
    statuses: Sequence[str],
    texts: Sequence[str],
    suspects: Mapping[int, str],
    duration: float | None = None,
    active_end: float | None = None,
) -> tuple[dict[str, object], ...]:
    """One window per run of provisional rows that contains a suspect row.

    The window covers the trusted row before the run (line 0), every row of
    the run, and the trusted row after it (last line, plus a short audio
    tail) so the models are checked against both ends. A run with no later
    trusted row ends 30 s after its start, or at the vocal stem's last sound
    (``active_end``) plus ``ACTIVE_END_MARGIN_SECONDS`` when that comes
    sooner (no window reaches into the silence after the stem ends, where
    the last lines can stretch). A longer window was measured and is worse:
    CHOIR2C, Choir lines 40-44.
    """
    n = len(written_times)
    if len(statuses) != n or len(texts) != n:
        raise ValueError("written_times/statuses/texts cardinality mismatch")
    windows: list[dict[str, object]] = []
    i = 0
    while i < n:
        if statuses[i] != "provisional_unresolved":
            i += 1
            continue
        j = i
        while j + 1 < n and statuses[j + 1] == "provisional_unresolved":
            j += 1
        run = list(range(i, j + 1))
        i = j + 1
        if not any(k in suspects for k in run):
            continue
        before = run[0] - 1 if run[0] > 0 else None
        after = run[-1] + 1 if run[-1] + 1 < n else None
        first = before if before is not None else run[0]
        last = after if after is not None else run[-1]
        if before is not None:
            start = max(0.0, float(written_times[before]) - 0.3)
        else:
            start = max(0.0, float(written_times[run[0]]) - 8.0)
        if after is not None:
            end = float(written_times[after]) + SPAN_TAIL_SECONDS
            if duration is not None and float(duration) > 0:
                end = min(end, float(duration))
        elif active_end is not None and float(active_end) > start:
            end = min(start + 30.0, float(active_end) + ACTIVE_END_MARGIN_SECONDS)
            if duration is not None and float(duration) > 0:
                end = min(end, float(duration))
        elif duration is not None and float(duration) > 0:
            end = float(duration)
        else:
            end = start + 30.0
        if end <= start:
            end = start + 0.5
        lines = list(range(first, last + 1))
        windows.append({
            "entry_index": run[0],
            "span": True,
            "start": round(start, 6),
            "end": round(end, 6),
            "text_start_index": first,
            "target_offset": 0,
            "line_indices": lines,
            "run": run,
            "texts": [texts[k] for k in lines],
        })
    return tuple(windows)


def vocal_onsets(
    envelope_db: Sequence[float],
    hop: float = ONSET_HOP_SECONDS,
) -> tuple[tuple[float, str], ...]:
    """Vocal re-entries in a stem RMS envelope (dB per ``hop`` seconds).

    "gap": the envelope stayed under ``ONSET_GAP_DB`` for at least
    ``ONSET_GAP_SECONDS`` and then rose (a phrase boundary; on the Choir stem
    13 of 16 model times that sit within 0.6 s of such an onset are within
    0.5 s of the human time). "dip": a shorter break (``ONSET_DIP_DB`` for
    ``ONSET_DIP_SECONDS``, a breath; only about half of these are line starts,
    so it carries fewer votes). Returns ``(time, tier)`` sorted by time.
    """
    found: list[tuple[float, str]] = []
    n = len(envelope_db)
    i = 0
    while i < n:
        if float(envelope_db[i]) >= ONSET_DIP_DB:
            i += 1
            continue
        j = i
        while j < n and float(envelope_db[j]) < ONSET_DIP_DB:
            j += 1
        if j < n:
            longest = run = 0
            for k in range(i, j):
                if float(envelope_db[k]) < ONSET_GAP_DB:
                    run += 1
                    longest = max(longest, run)
                else:
                    run = 0
            if longest * hop >= ONSET_GAP_SECONDS - 1e-9:
                found.append((round(j * hop, 3), "gap"))
            elif (j - i) * hop >= ONSET_DIP_SECONDS - 1e-9:
                found.append((round(j * hop, 3), "dip"))
        i = j
    # "step": the level changes by ONSET_STEP_DB between the second before and
    # the second after (a loud block ends or starts, e.g. a chorus into a solo).
    w = max(1, int(round(ONSET_STEP_WINDOW_SECONDS / hop)))
    diffs = [0.0] * n
    for index in range(w, n - w):
        diffs[index] = (
            sum(float(v) for v in envelope_db[index:index + w])
            - sum(float(v) for v in envelope_db[index - w:index])
        ) / w
    index = w
    while index < n - w:
        if abs(diffs[index]) >= ONSET_STEP_DB:
            end = index
            while end < n - w and abs(diffs[end]) >= ONSET_STEP_DB:
                end += 1
            peak = max(range(index, end), key=lambda m: abs(diffs[m]))
            found.append((round(peak * hop, 3), "step"))
            index = end
        else:
            index += 1
    return tuple(sorted(found))


def vocal_silences(
    envelope_db: Sequence[float],
    hop: float = ONSET_HOP_SECONDS,
) -> tuple[tuple[float, float], ...]:
    """``(start, end)`` of every silence of at least ``ONSET_GAP_SECONDS`` followed by sound."""
    found: list[tuple[float, float]] = []
    n = len(envelope_db)
    i = 0
    while i < n:
        if float(envelope_db[i]) >= ONSET_GAP_DB:
            i += 1
            continue
        j = i
        while j < n and float(envelope_db[j]) < ONSET_GAP_DB:
            j += 1
        if j < n and (j - i) * hop >= ONSET_GAP_SECONDS - 1e-9:
            found.append((round(i * hop, 3), round(j * hop, 3)))
        i = j
    return tuple(found)


def vocal_active_end(
    envelope_db: Sequence[float],
    hop: float = ONSET_HOP_SECONDS,
) -> float | None:
    """End of the last frame above the gap threshold (the stem's final silence starts here)."""
    for index in range(len(envelope_db) - 1, -1, -1):
        if float(envelope_db[index]) >= ONSET_GAP_DB:
            return round((index + 1) * hop, 3)
    return None


@dataclass(frozen=True)
class SpanReplacement:
    entry_index: int
    seconds: float
    old_seconds: float
    support_families: tuple[str, ...]
    model_times: tuple[tuple[str, float], ...]
    reason: str


@dataclass(frozen=True)
class _SpanCluster:
    center: float
    families: tuple[str, ...]
    members: tuple[tuple[str, float], ...]
    span: float
    onset: float | None = None
    onset_tier: str | None = None

    @property
    def votes(self) -> int:
        return len(self.members)

    @property
    def family_count(self) -> int:
        return len(self.families) + (1 if self.onset is not None else 0)


def _span_clusters(
    row_times: Mapping[str, object],
    tau: float,
) -> list[_SpanCluster]:
    """Disjoint clusters of model times, most models first (families, span break ties)."""
    remaining = {
        str(model): float(value)
        for model, value in row_times.items()
        if _finite(value) and float(value) >= 0
    }
    clusters: list[_SpanCluster] = []
    while remaining:
        points = sorted((value, model) for model, value in remaining.items())
        best = None
        for left, _ in points:
            members = [(v, m) for v, m in points if 0.0 <= v - left <= tau + 1e-9]
            families = {model_family(m) for _, m in members}
            key = (-len(members), -len(families), members[-1][0] - members[0][0], left)
            if best is None or key < best[0]:
                best = (key, members)
        members = best[1]
        by_family: dict[str, list[float]] = {}
        for value, model in members:
            by_family.setdefault(model_family(model), []).append(value)
        reps = {family: median(values) for family, values in by_family.items()}
        clusters.append(_SpanCluster(
            center=float(median(reps.values())),
            families=tuple(sorted(reps)),
            members=tuple(sorted((m, v) for v, m in members)),
            span=float(members[-1][0] - members[0][0]),
        ))
        for _, model in members:
            remaining.pop(model, None)
    return clusters


def _nearest_onset(
    onsets: Sequence[tuple[float, str]], center: float, tau: float
) -> tuple[float, str] | None:
    near = [item for item in onsets if abs(item[0] - center) <= tau + 1e-9]
    if not near:
        return None
    rank = {"gap": 0, "dip": 1, "step": 2}
    return min(near, key=lambda item: (rank.get(item[1], 3), abs(item[0] - center)))


def _row_times(outputs: Mapping[str, object], offset: int) -> dict[str, object]:
    """Per-model start of one window line; collapsed neighbours do not vote."""
    row: dict[str, object] = {}
    for model, values in outputs.items():
        if not (isinstance(values, (list, tuple)) and offset < len(values)):
            continue
        here = values[offset]
        if not _finite(here):
            continue
        collapsed = any(
            0 <= other < len(values)
            and _finite(values[other])
            and abs(float(values[other]) - float(here)) < SPAN_COLLAPSE_SECONDS
            for other in (offset - 1, offset + 1)
        )
        if not collapsed:
            row[str(model)] = here
    return row


def _chars(text: object) -> int:
    return sum(1 for ch in str(text) if ch.isalnum())


def choose_span_replacements(
    written_times: Sequence[float],
    statuses: Sequence[str],
    windows: Sequence[Mapping[str, object]],
    span_outputs: Mapping[int | str, Mapping[str, object]],
    suspects: Mapping[int, str],
    *,
    onsets: Sequence[tuple[float, str]] = (),
    tau: float = SPAN_TAU_SECONDS,
    min_families: int = SPAN_MIN_FAMILIES,
    min_models: int = SPAN_MIN_MODELS,
    min_shift: float = SPAN_MIN_SHIFT_SECONDS,
) -> dict[int, SpanReplacement]:
    """Replace suspect CTC rows by span evidence; touch nothing else.

    Per suspect row the model times form disjoint clusters. A cluster that
    sits at a vocal onset (re-entry after a silence gap or breath dip) counts
    as one more family. Clusters that cannot hold the row (outside the trusted
    rows, on a neighbour's time, or leaving too little room for the previous
    line) are dropped first. The winner is the cluster with the most models
    and it is accepted only if (1) it has ``min_models`` models from
    ``min_families`` families, or is the only usable cluster with two models
    from two families, (2) when the written CTC time is itself supported by
    another cluster of two or more models, the winner leads it by
    ``CTC_RIVAL_LEAD`` models or sits at an onset (a split cloud needs a
    clearly stronger side; if it is not, the side that sits at an onset, even
    a single model, wins, else the row is left alone), and (3) it is more
    than ``min_shift`` from the written time. A model whose start for a line
    equals its start for the neighbouring line has collapsed those lines and
    does not vote. When no cluster of two models exists, the first row after
    a trusted row is placed on the first gap onset after the previous line
    has had time to be sung (with a model within ``ONSET_MODEL_HINT_SECONDS``).
    """
    result: dict[int, SpanReplacement] = {}
    gap_onsets = tuple(sorted(t for t, tier in onsets if tier == "gap"))
    for window in windows:
        try:
            key = int(window["entry_index"])
            lines = [int(k) for k in window["line_indices"]]
            run = [int(k) for k in window["run"]]
        except (KeyError, TypeError, ValueError):
            continue
        outputs = span_outputs.get(key)
        if outputs is None:
            outputs = span_outputs.get(str(key))
        if not isinstance(outputs, Mapping):
            continue
        before = lines[0] if lines[0] < run[0] else None
        after = lines[-1] if lines[-1] > run[-1] else None
        lower = float(written_times[before]) if before is not None else -math.inf
        upper = float(written_times[after]) if after is not None else math.inf
        texts = window.get("texts")
        previous = lower
        for k in run:
            if k not in suspects:
                continue
            offset = lines.index(k)
            row_times = _row_times(outputs, offset)
            previous_time = None
            min_gap = 0.0
            if isinstance(texts, list) and k - 1 in lines and 0 <= lines.index(k - 1) < len(texts):
                min_gap = SPAN_MIN_SECONDS_PER_CHAR * _chars(texts[lines.index(k - 1)])
                previous_time = (
                    result[k - 1].seconds if k - 1 in result else float(written_times[k - 1])
                )
            written = float(written_times[k])
            ceiling = upper
            own_gap = 0.0
            if k + 1 in lines and isinstance(texts, list) and offset < len(texts):
                next_written = float(written_times[k + 1])
                supporters = [
                    v for v in _row_times(outputs, offset + 1).values()
                    if abs(float(v) - next_written) <= tau + 1e-9
                ]
                if len(supporters) >= 2 and k + 1 not in result:
                    # The next row's CTC time is backed by the span models: this
                    # row, and its own text, must fit before it.
                    ceiling = min(ceiling, next_written)
                    own_gap = SPAN_MIN_SECONDS_PER_CHAR * _chars(texts[offset])

            def feasible(center: float) -> bool:
                if any(
                    0 <= other < len(written_times)
                    and other not in result
                    and abs(center - float(written_times[other])) < SPAN_COLLISION_SECONDS
                    for other in (k - 1, k + 1)
                ):
                    return False
                if previous_time is not None and center - previous_time < min_gap:
                    return False
                return (
                    previous + SPAN_ORDER_GAP_SECONDS < center
                    and center + own_gap < ceiling - SPAN_ORDER_GAP_SECONDS
                )

            clusters: list[_SpanCluster] = []
            for cluster in _span_clusters(row_times, tau):
                near = _nearest_onset(onsets, cluster.center, tau)
                if near is not None:
                    cluster = _SpanCluster(
                        cluster.center, cluster.families, cluster.members,
                        cluster.span, near[0], near[1],
                    )
                clusters.append(cluster)
            usable = [c for c in clusters if feasible(c.center)]
            usable.sort(key=lambda c: (-c.votes, -c.family_count, c.span, c.center))
            chosen = None
            if usable:
                top = usable[0]
                backed = [c for c in usable if c.votes >= 2 and c.family_count >= min_families]
                strong = top.votes >= min_models and top.family_count >= min_families
                # Two models are below the three-model bar: they may only continue
                # a chain, i.e. place the row right after one this stage placed.
                sole_pair = (
                    top.votes >= 2 and top.family_count >= min_families
                    and len(backed) == 1 and k - 1 in result
                )
                split = [
                    c for c in clusters
                    if c is not top and len(c.members) >= 2
                    and top.votes - c.votes < CTC_RIVAL_LEAD
                ]
                ctc_side = [c for c in split if abs(c.center - written) <= tau]
                if not (strong or sole_pair):
                    pass
                elif top.onset is not None:
                    chosen = top
                else:
                    # Split cloud: the side that sits at a vocal onset wins; the CTC
                    # time's own side never wins it, and with no onset on any side
                    # the larger side stands unless the CTC time is the other side.
                    seated = [
                        c for c in usable
                        if c is not top and c.onset is not None and c not in ctc_side
                        and (c in split or ctc_side)
                        and (len(c.members) >= 2 or ctc_side)
                    ]
                    if seated:
                        chosen = seated[0]
                    elif not ctc_side:
                        chosen = top
            if chosen is not None:
                center = chosen.center
                if chosen.onset is not None and len(chosen.members) < min_models:
                    center = chosen.onset
                if abs(center - written) <= min_shift or not feasible(center):
                    continue
                result[k] = SpanReplacement(
                    entry_index=k,
                    seconds=float(center),
                    old_seconds=written,
                    support_families=(
                        chosen.families + (("onset",) if chosen.onset is not None else ())
                    ),
                    model_times=tuple(sorted(chosen.members)),
                    reason=f"suspect-{suspects[k]}" + ("+onset" if chosen.onset is not None else ""),
                )
                previous = center
                continue
            if any(len(c.members) >= 2 for c in clusters):
                continue
            # No cloud: a vocal re-entry after a silence gap places the row.
            # Only the first row after a trusted row: its previous start is known.
            if k != run[0] or previous_time is None or not gap_onsets:
                continue
            hints = [float(v) for v in row_times.values() if _finite(v)]
            earliest = max(previous, previous_time + min_gap)
            for onset_time in gap_onsets:
                if onset_time <= earliest:
                    continue
                if onset_time >= ceiling - SPAN_ORDER_GAP_SECONDS:
                    break
                if abs(onset_time - written) <= min_shift:
                    break
                if not any(abs(h - onset_time) <= ONSET_MODEL_HINT_SECONDS for h in hints):
                    break
                if not feasible(onset_time):
                    break
                result[k] = SpanReplacement(
                    entry_index=k,
                    seconds=float(onset_time),
                    old_seconds=written,
                    support_families=("onset",),
                    model_times=tuple(sorted(
                        (m, float(v)) for m, v in row_times.items() if _finite(v)
                    )),
                    reason=f"suspect-{suspects[k]}+onset-only",
                )
                previous = onset_time
                break
    return result
