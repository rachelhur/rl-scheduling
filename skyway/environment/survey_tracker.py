"""Survey-wide progress tracking, separated from per-episode visit counters.
 
`SurveyProgressTracker` tracks survey-wide cumulative visit counts and depth. The
counts array is either 1D (per-field, when `do_filt=False`) or 2D
(per-field-and-filter, when `do_filt=True`); the env owns one tracker
whose shape matches the configured action space, and feature/feature-mask
code asks the tracker for derived quantities rather than indexing arrays
directly. Depth (teff times exposure time of accepted exposures, in seconds)
is always per-field-and-filter.
 
Lifecycles by env:
 
  * HistoricBlancoEnv reloads counts at every night boundary from a
    per-night lookup (`set_counts` from a snapshot).
  * SimBlancoEnv carries forward across nights and accumulates per visit
    via `increment` (called from `_record_visit`).
  * OnlineBlancoEnv syncs from telemetry on `sync_telemetry` when the
    snapshot includes counts; otherwise running counts are preserved
    and only `increment` updates them between syncs.
"""

from __future__ import annotations
 
from typing import Optional, Union
import numpy as np
 
 
class SurveyProgressTracker:
    """Cumulative per-field-filter visit counts and depth at the survey level.
 
    Three explicit update modes:
        * `set_counts(arr)` -- overwrite running counts (per-night reload,
        telemetry sync, initial seeding).
        * `increment()` -- accumulate one visit (called from
        * `zero_counts()` -- reset all counts and depth to zero.    
        `_record_visit` after each successful observation).
        * `accrue_depth()` -- add one exposure's depth if its teff is accepted.
        * `set_depth(arr)` -- overwrite depth (replayed survey state).
 
    Querying:
      * `get_filter_progress(filter_idx)` -- fractional progress across all fields for a filter
      * `get_field_progress(field_id)` -- fractional progress across all filters for a field
      * `get_ff_progress(field_id, filter_idx)` -- fractional progress for a specific field-filter pair
      * `get_survey_progress()` -- fractional progress across all field-filter pairs.
      * `raw_counts` -- read-only view of the raw counts
      * `target_counts` -- read-only view of the target counts
      * `depth` -- read-only view of the depth per field-filter
      * `get_depth_incomplete_mask()` / `check_depth_completion()` -- depth against target depth
      * `depth_uniformity()` -- U, minus the target-weighted variance of completion per filter, O(1)
      * `depth_uniformity_per_filter()` -- U's per-filter terms"""
 
    def __init__(
        self,
        target_counts: np.ndarray,
        min_teff: np.ndarray,
        initial_counts: Optional[np.ndarray] = None,
        initial_depth: Optional[np.ndarray] = None,
        target_depth: Optional[np.ndarray] = None,
    ):
        """
        Parameters
        ----------
        target_counts : np.ndarray
            Target visits, shape (n_fields,) or (n_fields, n_filters).
        min_teff : np.ndarray
            Minimum accepted teff per filter index, shape (n_filters,).
        initial_counts : np.ndarray, optional
            Starting visit counts, same shape as target_counts; zeros if None.
        initial_depth : np.ndarray, optional
            Starting depth in seconds, shape (n_fields, n_filters); zeros if None.
        target_depth : np.ndarray, optional
            Target depth in seconds (target visits times exposure time), shape (n_fields, n_filters); required by
            the depth completion queries.
        """
        target_counts = np.asarray(target_counts, dtype=np.int32)
        if target_counts.ndim not in (1, 2):
            raise ValueError(
                "target_counts must be 1D (field-only) or 2D (field-filter); "
                f"got ndim={target_counts.ndim}"
            )

        self._target_counts = target_counts
        self._is_field_filter = self._target_counts.ndim == 2
        
        if initial_counts is None:
            self._counts = np.zeros_like(self._target_counts)
        else:
            initial_counts = np.asarray(initial_counts, dtype=np.int32)
            if initial_counts.shape != self._target_counts.shape:
                raise ValueError(
                    f"initial_counts shape {initial_counts.shape} does not match "
                    f"target_counts shape {self._target_counts.shape}"
                )
            self._counts = initial_counts.copy()

        self._min_teff = np.asarray(min_teff, dtype=np.float64)   # [n_filters]
        depth_shape = (len(self._target_counts), len(self._min_teff))
        self._depth = (np.zeros(depth_shape) if initial_depth is None
                       else np.array(initial_depth, dtype=np.float64))   # [n_fields, n_filters]
        self._target_depth = None if target_depth is None else np.asarray(target_depth, dtype=np.float64)
        if self._target_depth is not None:
            self._filter_target_depth = self._target_depth.sum(axis=0)   # [n_filters] W_b
            self._reset_uniformity_sums()
    
    # properties ------------------------------------------------

    @property
    def shape(self) -> tuple:
        return self._counts.shape

    # idx helper ---------------------------------------------------


    def _get_counts_idx(self, field_id: int, filter_idx: Optional[int] = None) -> tuple[int, int] | int:
        if self._is_field_filter:
            if filter_idx is None:
                raise ValueError("filter_idx must be provided for 2D counts")
            return field_id, filter_idx
        if filter_idx is not None:
            raise ValueError("filter_idx must be None for 1D (field-only) counts")
        return field_id
    
    # updates ---------------------------------------------------
        
    def zero_counts(self) -> None:
        """Reset all counts and depth to zero (targets preserved)"""
        self._counts.fill(0)
        self._depth.fill(0.0)
        if self._target_depth is not None:
            self._reset_uniformity_sums()
        
    def set_counts(self, counts: np.ndarray) -> None:
        """Overwrite running counts (per-night reload, telemetry sync)."""
        counts = np.asarray(counts, dtype=np.int32)
        if counts.shape != self._counts.shape:
            raise ValueError(
                f"counts shape {counts.shape} does not match tracker shape "
                f"{self._counts.shape}"
            )
        self._counts[:] = counts
 
    def add_new_field(self, count: np.ndarray | int, targets: np.ndarray | int) -> None:
        """Extends tracker """
        targets = np.asarray(targets, dtype=np.int32)
        if targets.shape != self._target_counts.shape:
            raise ValueError(
                f"targets shape {targets.shape} does not match tracker shape "
                f"{self._target_counts.shape}"
            )
        self._target_counts[:] = targets
        raise NotImplementedError("Adding new fields is not yet implemented")
        
    def increment(self, field_id: int, filter_idx: Optional[int] = None, n: int = 1) -> None:
        """Accumulate `n` visits at the given index."""
        idx = self._get_counts_idx(field_id, filter_idx)
        self._counts[idx] += n

    def accrue_depth(self, field_id: int, filter_idx: int, teff: float, exptime: float) -> None:
        """Add teff * exptime to a field-filter's depth when teff exceeds the filter's minimum accepted teff.

        Parameters
        ----------
        field_id : int
            Exposed field.
        filter_idx : int
            Exposed filter.
        teff : float
            Effective exposure time ratio of the exposure.
        exptime : float
            Exposure time in seconds.
        """
        if teff > self._min_teff[filter_idx]:
            if self._target_depth is None:
                self._depth[field_id, filter_idx] += teff * exptime
                return
            x_old = self._completion(field_id, filter_idx)
            self._depth[field_id, filter_idx] += teff * exptime
            x_new = self._completion(field_id, filter_idx)
            t = self._target_depth[field_id, filter_idx]
            self._sum_tx[filter_idx] += t * (x_new - x_old)
            self._sum_txx[filter_idx] += t * (x_new ** 2 - x_old ** 2)

    def set_depth(self, depth: np.ndarray) -> None:
        """Overwrite depth in seconds, shape (n_fields, n_filters).

        Parameters
        ----------
        depth : np.ndarray
            New depth per field-filter.
        """
        depth = np.asarray(depth, dtype=np.float64)
        if depth.shape != self._depth.shape:
            raise ValueError(f"depth shape {depth.shape} does not match tracker depth shape {self._depth.shape}")
        self._depth[:] = depth
        if self._target_depth is not None:
            self._reset_uniformity_sums()

    def _completion(self, field_id: int, filter_idx: int) -> float:
        """Completion x = min(depth, target depth) / target depth of one field-filter; 0 when out of plan."""
        t = self._target_depth[field_id, filter_idx]
        return min(self._depth[field_id, filter_idx], t) / t if t > 0 else 0.0

    def _reset_uniformity_sums(self) -> None:
        """Per-filter running sums sum_f T_fb * x_fb and sum_f T_fb * x_fb^2, from the depth array."""
        t = self._target_depth
        x = np.divide(np.minimum(self._depth, t), t, out=np.zeros_like(t), where=t > 0)   # [n_fields, n_filters]
        self._sum_tx = (t * x).sum(axis=0)        # [n_filters]
        self._sum_txx = (t * x ** 2).sum(axis=0)  # [n_filters]

    def copy(self) -> 'SurveyProgressTracker':
        """Return an independent copy (safe to pass to callers that must not mutate live state)."""
        return SurveyProgressTracker(
            target_counts=self._target_counts.copy(),
            min_teff=self._min_teff,
            initial_counts=self._counts.copy(),
            initial_depth=self._depth,
            target_depth=self._target_depth,
        )

    # raw queries ------------------------------------------------------

    def get_counts(self) -> np.ndarray:
        """Return a writable copy of the raw counts.
 
        Used by callers that need to mutate (e.g. `get_info` building an
        info dict). For read-only access prefer `raw_counts` (cheap view).
        """
        return self._counts.copy()
 
    @property
    def raw_counts(self) -> np.ndarray:
        """Read-only view of raw counts (cheap, no copy)."""
        view = self._counts.view()
        view.flags.writeable = False
        return view
 
    @property
    def target_counts(self) -> np.ndarray:
        """Read-only view of target counts."""
        view = self._target_counts.view()
        view.flags.writeable = False
        return view

    @property
    def depth(self) -> np.ndarray:
        """Read-only view of depth in seconds, shape (n_fields, n_filters)."""
        view = self._depth.view()
        view.flags.writeable = False
        return view
 
    @property
    def target_depth(self) -> np.ndarray:
        """Read-only view of target depth in seconds, shape (n_fields, n_filters)."""
        view = self._target_depth.view()
        view.flags.writeable = False
        return view

    @property
    def target_field_counts(self) -> np.ndarray:
        """Per-field target counts (summed over filters in 2D mode)."""
        if self._is_field_filter:
            return self._target_counts.sum(axis=1)
        return self._target_counts.copy()   
 
    @property
    def target_filter_counts(self) -> np.ndarray:
        """Per-filter target counts. Field-filter (2D) mode only."""
        if not self._is_field_filter:
            raise ValueError(
                "target_filter_counts requires a field-filter (2D) tracker"
            )
        return self._target_counts.sum(axis=0)
       
    @property
    def field_counts(self) -> np.ndarray:
        """Per-field current counts (summed over filters in 2D mode).
 
        Always returns a 1D array of length `nfields`.
        """
        if self._is_field_filter:
            return self._counts.sum(axis=1)
        return self._counts.copy()
 
    @property
    def filter_counts(self) -> np.ndarray:
        """Per-filter current counts. Field-filter (2D) mode only."""
        if not self._is_field_filter:
            raise ValueError("filter_counts requires a field-filter (2D) tracker")
        return self._counts.sum(axis=0)
 
 
    # progress queries ----------------------------------------------------

    def get_filter_progress(self, filter_idx: int) -> float:
        """Fractional progress for one filter, summed across fields. 2D only."""
        if not self._is_field_filter:
            raise ValueError(
                "get_filter_progress requires a field-filter (2D) tracker"
            )
        target = int(self._target_counts[:, filter_idx].sum())
        if target == 0:
            return 0.0
        counts = int(self._counts[:, filter_idx].sum())
        return counts / target
    
    def get_field_progress(self, field_id: int) -> float:
        """Fractional progress for one field (summed over filters in 2D mode)."""
        if self._is_field_filter:
            target = int(self._target_counts[field_id].sum())
            counts = int(self._counts[field_id].sum())
        else:
            target = int(self._target_counts[field_id])
            counts = int(self._counts[field_id])
        return counts / target if target > 0 else 0.0

    def get_ff_progress(self, field_id: int, filter_idx: int) -> float:
        """Fractional progress for one (field, filter) cell. 2D only."""
        idx = self._get_counts_idx(field_id, filter_idx)
        target = int(self._target_counts[idx])
        if target == 0:
            return 0.0
        return float(self._counts[idx]) / target

    def get_survey_field_progress(self) -> Union[float, np.ndarray]:
        """Overall progress.
 
        In 1D mode, returns a scalar (total counts / total target).
        In 2D mode, returns a 1D per-field progress array.
        """
        if self._is_field_filter:
            target = self._target_counts.sum(axis=1)
            counts = self._counts.sum(axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                return np.where(target > 0, counts / target, 0.0)
        target = int(self._target_counts.sum())
        if target == 0:
            return 0.0
        return int(self._counts.sum()) / target
    
    def get_survey_progress(self) -> np.ndarray:
        """Element-wise fractional progress; same shape as raw_counts."""
        with np.errstate(divide="ignore", invalid="ignore"):
            out = np.where(
                self._target_counts > 0,
                self._counts.astype(np.float64) / self._target_counts,
                0.0,
            )
        return out
    
    # mask / completion ---------------------------------------------

    def get_incomplete_mask(self) -> np.ndarray:
        """Boolean mask where counts < target. Same shape as raw_counts.

        Returns a writable array -- callers (e.g. `_update_action_masks`)
        combine it in place with visibility/airmass masks via `&=`.
        """
        return self._counts < self._target_counts

        
    def check_completion(self) -> bool:
        """True iff every cell has met or exceeded its target."""
        return bool(np.all(self._counts >= self._target_counts))

    def get_depth_incomplete_mask(self) -> np.ndarray:
        """Boolean mask, shape (n_fields, n_filters), where depth is below target depth (completion < 1).

        Returns
        -------
        np.ndarray
            Writable mask; False where the target depth is 0 (not in plan).
        """
        return self._depth < self._target_depth

    def check_depth_completion(self) -> bool:
        """True iff every in-plan field-filter has reached its target depth (completion 1).

        Returns
        -------
        bool
            Whether the survey is complete on depth.
        """
        return bool(np.all(self._depth >= self._target_depth))

    def depth_uniformity(self) -> float:
        """Uniformity of depth completion, U = -sum_b sum_f T_fb * (x_fb - m_b)^2 / W_b, from running sums.

        x_fb is capped depth completion, T_fb the target depth, W_b = sum_f T_fb, and m_b = sum_f T_fb * x_fb / W_b;
        out-of-plan field-filters (T_fb = 0) and filters with W_b = 0 add nothing.

        Returns
        -------
        float
            U, at most 0; 0 for an even survey.
        """
        return float(self.depth_uniformity_per_filter().sum())

    def depth_uniformity_per_filter(self) -> np.ndarray:
        """Per-filter terms of U, U_b = -sum_f T_fb * (x_fb - m_b)^2 / W_b, from running sums.

        Returns
        -------
        np.ndarray
            U_b, each at most 0, shape (n_filters,); 0 for a filter with W_b = 0.
        """
        w = self._filter_target_depth
        in_plan = w > 0
        safe_w = np.where(in_plan, w, 1.0)
        var = np.maximum(self._sum_txx / safe_w - (self._sum_tx / safe_w) ** 2, 0.0)   # [n_filters], at least 0
        return -np.where(in_plan, var, 0.0)

    def depth_mean_completion_per_filter(self) -> np.ndarray:
        """Target-weighted mean depth completion per filter, m_b = sum_f T_fb * x_fb / W_b, from running sums.

        Returns
        -------
        np.ndarray
            m_b in [0, 1], shape (n_filters,); 0 for a filter with W_b = 0.
        """
        w = self._filter_target_depth
        return np.where(w > 0, self._sum_tx / np.where(w > 0, w, 1.0), 0.0)

    def dispersion_index(self) -> tuple[np.ndarray, np.ndarray]:
        """Per-filter dispersion of completion, D_b = Var_b(x) / m_b, and its random-visit baseline.

        x = count / target over in-plan fields (target > 0), uncapped. For Poisson visits,
        Var(x_f) = m_b / T_f, so the baseline is mean_f(1 / T_f): D_b below it means more even than random.

        Returns
        -------
        tuple[np.ndarray, np.ndarray]
            (D_b, baseline_b), each shape (n_filters,) (shape (1,) for a field-only tracker); NaN where
            a filter has no in-plan fields or m_b = 0.
        """
        counts = self._counts.reshape(len(self._counts), -1).astype(np.float64)       # [n_fields, n_filters]
        targets = self._target_counts.reshape(len(self._counts), -1).astype(np.float64)
        in_plan = targets > 0
        n = in_plan.sum(axis=0)
        x = np.divide(counts, targets, out=np.zeros_like(counts), where=in_plan)
        inv_t = np.divide(1.0, targets, out=np.zeros_like(targets), where=in_plan)
        mean = np.divide(x.sum(axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)
        sq_dev = np.where(in_plan, (x - np.nan_to_num(mean)) ** 2, 0.0).sum(axis=0)
        var = np.divide(sq_dev, n, out=np.full(n.shape, np.nan), where=n > 0)
        dispersion = np.divide(var, mean, out=np.full(n.shape, np.nan), where=(n > 0) & (mean > 0))
        baseline = np.divide(inv_t.sum(axis=0), n, out=np.full(n.shape, np.nan), where=n > 0)
        return dispersion, baseline
 
    # ---------------------------------------------------------------- repr
    def __repr__(self) -> str:
        target_total = int(self._target_counts.sum())
        if target_total == 0:
            progress = 0.0
        else:
            progress = int(self._counts.sum()) / target_total
        return (
            f"SurveyProgressTracker("
            f"shape={self._counts.shape}, "
            f"counts={int(self._counts.sum())}/{target_total}, "
            f"progress={progress:.3f})"
        )
