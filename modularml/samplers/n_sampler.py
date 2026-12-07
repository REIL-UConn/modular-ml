"""Generalized similarity-based samplers."""

from __future__ import annotations

import bisect
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures import wait as futures_wait
from dataclasses import dataclass
from multiprocessing import Manager
from typing import TYPE_CHECKING, Any

import numpy as np

from modularml.core.data.featureset_view import FeatureSetView
from modularml.core.data.schema_constants import ROLE_ANCHOR, STREAM_DEFAULT
from modularml.core.experiment.experiment_context import ExperimentContext
from modularml.core.references.featureset_reference import FeatureSetColumnReference
from modularml.core.sampling.base_sampler import BaseSampler, SamplerStreamSpec, Samples
from modularml.utils.data.data_format import DataFormat

if TYPE_CHECKING:
    from numpy.typing import NDArray

    from modularml.core.data.featureset import FeatureSet
    from modularml.core.sampling.similiarity_condition import SimilarityCondition


@dataclass(frozen=True)
class SortedColumn:
    """
    Precomputed sorted view of a numeric column.

    Attributes:
        values (np.ndarray): Sorted column values.
        original_to_sorted_idxs (np.ndarray): Indices mapping sorted positions back to the original array.

    """

    values: np.ndarray  # Sorted values
    original_to_sorted_idxs: (
        np.ndarray
    )  # relative indices used to sort the original array


# ================================================
# Module-level helpers for parallel workers
# ================================================
def _build_minimal_specs(specs: list[dict]) -> list[dict]:
    """Return copies of specs with the non-picklable 'ref' key removed."""
    return [{k: v for k, v in s.items() if k != "ref"} for s in specs]


def _find_pairwise_matches(
    anchor_val: Any,
    cond: SimilarityCondition,
    col: np.ndarray,
) -> tuple[set[int], set[int]]:
    """Evaluate a condition directly for vectors and custom metrics."""
    matches = {
        i for i, candidate in enumerate(col) if cond.matches(anchor_val, candidate)
    }
    return matches, set(range(len(col))) - matches


def _process_anchor_chunk(
    rel_idx_chunk: list[int],
    n_view: int,
    abs_indices: np.ndarray,
    minimal_specs: list[dict],
    max_samples_per_anchor: int | None,
    choose_best_only: bool,  # noqa: FBT001
    seed_base: int | None,
    progress_counter: Any,
) -> tuple[list[int], list[int], list[float]]:
    """
    Process a chunk of anchor indices and return matched pairs.

    All inputs are passed explicitly.  After each anchor is processed,
    ``progress_counter`` is incremented atomically so the main process
    can poll real-time progress without a background thread.

    Args:
        rel_idx_chunk (list[int]):
            Relative anchor indices assigned to this worker.
        n_view (int):
            Total number of samples in the view.
        abs_indices (np.ndarray):
            Absolute index mapping from relative positions.
        minimal_specs (list[dict]):
            Picklable column specs (``ref`` key removed).
        max_samples_per_anchor (int | None):
            Maximum matches per anchor.
        choose_best_only (bool):
            Whether to select highest-scoring candidates.
        seed_base (int | None):
            Role-specific seed used to derive per-anchor RNGs.
        progress_counter (Any):
            Shared integer counter incremented per completed anchor.

    Returns:
        tuple[list[int], list[int], list[float]]:
            Merged anchor absolute indices, role absolute indices, and scores
            for all anchors in ``rel_idx_chunk``.

    """

    def _find_numeric(anchor_val, cond, spec):
        sorted_col = spec["sorted"]
        vals = sorted_col.values
        idxs = sorted_col.original_to_sorted_idxs
        tol = cond.tolerance
        li = bisect.bisect_left(vals, anchor_val - tol)
        ri = bisect.bisect_right(vals, anchor_val + tol)
        sim_idxs = set(idxs[li:ri])
        dissim_idxs = set(idxs) - sim_idxs
        if cond.mode == "similar":
            return sim_idxs, dissim_idxs
        return dissim_idxs, sim_idxs

    def _find_categorical(anchor_val, cond, spec):
        vals = spec["col"]
        cat_map = spec["cat_map"]
        sim_idxs = set(cat_map.get(anchor_val, []))
        dissim_idxs = set(range(len(vals))) - sim_idxs
        if cond.mode == "similar":
            return sim_idxs, dissim_idxs
        return dissim_idxs, sim_idxs

    def _compute_scores(anchor_idx, cand_list, specs):
        out = []
        for p_idx in cand_list:
            per_cond_score = []
            for spec in specs:
                cond = spec["cond"]
                a_val = spec["col"][anchor_idx]
                b_val = spec["col"][p_idx]
                per_cond_score.append(cond.score(a_val, b_val))
            out.append(float(np.mean(per_cond_score)))
        return np.array(out)

    anchor_abs_idxs: list[int] = []
    role_abs_idxs: list[int] = []
    role_scores: list[float] = []

    for rel_idx in rel_idx_chunk:
        # Per-anchor RNG (deterministic and indep. across anchors)
        rng = np.random.default_rng(
            [seed_base, rel_idx] if seed_base is not None else None,
        )

        per_cond_matches = []
        blocked_rel_idxs: set[int] = set()

        for spec in minimal_specs:
            cond = spec["cond"]
            anchor_val = spec["col"][rel_idx]

            if spec["pairwise"]:
                matches, non_matches = _find_pairwise_matches(
                    anchor_val,
                    cond,
                    spec["col"],
                )
            elif not spec["categorical"]:
                matches, non_matches = _find_numeric(anchor_val, cond, spec)
            else:
                matches, non_matches = _find_categorical(anchor_val, cond, spec)

            matches -= blocked_rel_idxs
            matches.discard(rel_idx)
            per_cond_matches.append(matches)

            if not cond.allow_fallback:
                blocked_rel_idxs |= non_matches

        allowed_idxs: set[int] = set(range(n_view)) - blocked_rel_idxs - {rel_idx}

        if allowed_idxs:
            full_matches: set[int] = set.intersection(*per_cond_matches) & allowed_idxs
            partial_matches: set[int] = (
                set.union(*per_cond_matches) & allowed_idxs
            ) - full_matches
            non_matches_set: set[int] = allowed_idxs - full_matches - partial_matches

            n_select: int = max_samples_per_anchor or (n_view - 1)
            selected_pairs: list[int] = []
            selected_scores: list[float] = []

            for group in (full_matches, partial_matches, non_matches_set):
                if not group:
                    continue

                group_list: list[int] = list(group)

                if choose_best_only:
                    scores = _compute_scores(rel_idx, group_list, minimal_specs)
                    order = np.flip(np.argsort(scores))
                    group_selected = [group_list[j] for j in order[:n_select]]
                    group_scores = [scores[j] for j in order[:n_select]]
                else:
                    rng.shuffle(group_list)
                    group_selected = group_list[:n_select]
                    group_scores = _compute_scores(
                        rel_idx,
                        group_selected,
                        minimal_specs,
                    )

                selected_pairs.extend(group_selected)
                selected_scores.extend(list(group_scores))

                n_select -= len(group_selected)
                if n_select <= 0:
                    break

            for p_rel_idx, score in zip(selected_pairs, selected_scores, strict=True):
                if p_rel_idx == rel_idx:
                    msg = f"Pairing between the same sample is not allowed: {rel_idx} == {p_rel_idx}"
                    raise ValueError(msg)
                anchor_abs_idxs.append(int(abs_indices[rel_idx]))
                role_abs_idxs.append(int(abs_indices[p_rel_idx]))
                role_scores.append(score)

        progress_counter.put(1)

    return anchor_abs_idxs, role_abs_idxs, role_scores


# ================================================
# NSampler
# ================================================
class NSampler(BaseSampler):
    """
    General N-way sampler for similarity-based multi-role batching.

    Attributes:
        condition_mapping (dict[str, dict[str, SimilarityCondition]]):
            Per-role column conditions.
        max_samples_per_anchor (int | None):
            Cap on matches selected per anchor.
        choose_best_only (bool):
            Whether to keep only the top-scoring matches per role.

    """

    __SPECS__ = SamplerStreamSpec(
        stream_names=(STREAM_DEFAULT,),
        roles=(ROLE_ANCHOR,),  # minimum guaranteed role
    )

    def __init__(
        self,
        condition_mapping: dict[str, dict[str, SimilarityCondition]],
        *,
        batch_size: int = 1,
        shuffle: bool = False,
        max_samples_per_anchor: int | None = 3,
        choose_best_only: bool = False,
        group_by: list[str] | None = None,
        group_by_role: str = ROLE_ANCHOR,
        stratify_by: list[str] | None = None,
        stratify_by_role: str = ROLE_ANCHOR,
        strict_stratification: bool = True,
        drop_last: bool = False,
        seed: int | None = None,
        show_progress: bool = True,
        n_workers: int = 1,
        source: FeatureSet | FeatureSetView | None = None,
    ):
        """
        Initialize similarity rules for each sampler role.

        Description:
            Every entry in `condition_mapping` defines a role name that maps to
            one or more :class:`SimilarityCondition` objects keyed by column specifiers.
            For each anchor sample the sampler gathers candidate matches per role,
            trims to `max_samples_per_anchor` matches (optionally keeping only the
            top-scoring ones), intersects anchors that have valid matches for *all*
            roles, and finally emits aligned batches.

        Args:
            condition_mapping (dict[str, dict[str, SimilarityCondition]]):
                Mapping from role name to column-condition pairs (e.g. `{"positive": {...}}`).
            batch_size (int):
                Number of N-way samples per batch.
            shuffle (bool):
                Whether to shuffle aligned samples prior to batching.
            max_samples_per_anchor (int | None):
                Maximum matches to keep per role; `None` keeps every candidate.
            choose_best_only (bool):
                Select only the highest-scoring matches per role when True.
            group_by (list[str] | None):
                Optional FeatureSet keys used for grouping (mutually exclusive with `stratify_by`).
            group_by_role (str):
                Role whose data drive grouping operations.
            stratify_by (list[str] | None):
                Optional keys for stratified sampling.
            stratify_by_role (str):
                Role whose data drive stratification.
            strict_stratification (bool):
                Whether to stop when any stratum exhausts.
            drop_last (bool):
                Drop the final incomplete batch.
            seed (int | None):
                Random seed for reproducible shuffling.
            show_progress (bool):
                Whether to display progress updates.
            n_workers (int):
                Number of worker processes for parallel anchor processing.
                Set to ``1`` (default) to disable parallelism. Values ``> 1`` use
                :class:`~concurrent.futures.ProcessPoolExecutor` to distribute anchor
                indices across workers. Not supported when any
                :class:`~modularml.core.sampling.similiarity_condition.SimilarityCondition`
                has a custom ``metric`` callable.
            source (FeatureSet | FeatureSetView | None):
                Optional :class:`FeatureSet` or :class:`FeatureSetView` to bind immediately.

        Raises:
            ValueError: If `condition_mapping` defines the reserved role `anchor`.
            ValueError: If `n_workers` is less than 1.

        """
        self.condition_mapping = {
            role: dict(conds) for role, conds in condition_mapping.items()
        }
        if ROLE_ANCHOR in self.condition_mapping:
            msg = f"Condition mapping cannot contain a role named '{ROLE_ANCHOR}'."
            raise ValueError(msg)
        self.max_samples_per_anchor = max_samples_per_anchor
        self.choose_best_only = choose_best_only
        if n_workers < 1:
            msg = "`n_workers` must be >= 1."
            raise ValueError(msg)
        self.n_workers = n_workers

        super().__init__(
            batch_size=batch_size,
            shuffle=shuffle,
            group_by=group_by,
            group_by_role=group_by_role,
            stratify_by=stratify_by,
            stratify_by_role=stratify_by_role,
            strict_stratification=strict_stratification,
            drop_last=drop_last,
            seed=seed,
            show_progress=show_progress,
            sources=source,
        )

    def build_samples(self) -> dict[tuple[str, str], Samples]:
        """
        Construct N-way batches using similarity intersections.

        Description:
            For every anchor row, the sampler resolves the configured columns,
            generates role-specific candidate matches, intersects anchors that
            satisfy every role, optionally shuffles, and slices the aligned arrays
            into batches of size `batch_size`.

        Returns:
            dict[tuple[str, str], Samples]: Mapping from `(stream_label, source_label)` to :class:`Samples` describing aligned indices and weights.

        Raises:
            RuntimeError: If :meth:`BaseSampler.bind_source` has not been called.
            TypeError: If the bound source is not a :class:`FeatureSetView`.
            ValueError: If the source has fewer than two samples or if no anchors satisfy every role.

        """
        # Validate sources
        if self.sources is None:
            raise RuntimeError(
                "`bind_source` must be called before sampling can occur.",
            )
        src_lbl = next(iter(self.sources.keys()))
        src = self.sources[src_lbl]
        if not isinstance(src, FeatureSetView):
            msg = f"`source` must be of type FeatureSetView. Received: {type(src)}"
            raise TypeError(msg)
        if len(src) < 2:
            msg = f"NSampler requires at least 2 samples; got {len(src)}."
            raise ValueError(msg)

        # Precompute specs per role
        role_specs: dict[str, list[dict[str, Any]]] = {
            role: self._resolve_columns_for_role(view=src, conds=role_conds)
            for role, role_conds in self.condition_mapping.items()
        }

        # Setup progress bar (only shows if `self.show_progress` is True)
        self._progress_task.set_total(total=len(role_specs) * len(src))

        # Build role-specific matchings
        # Each role key contains a tuple of: anchor indices, role indices, and role scores
        # All returned indices are absolute indicies from the parent source
        role_results: dict[str, tuple[np.ndarray]] = {
            role: self._generate_role_matches(view=src, specs=specs, role_index=i)
            for i, (role, specs) in enumerate(role_specs.items())
        }

        # Each role may return a different array of anchor indices
        # We need to get the intersection and ensure proper alignment
        role_idxs, role_weights = self._standardize_role_idxs(d=role_results)

        # dict key is 2-tuple of stream_label, source_label
        # For single-stream samplers like this one, we use a default label
        return {
            (STREAM_DEFAULT, src_lbl): Samples(
                role_indices=role_idxs,
                role_weights=role_weights,
            ),
        }

    def __repr__(self):
        """Return a concise representation of the sampler state."""
        if self.is_bound:
            return f"NSampler(n_batches={self.num_batches}, batch_size={self.batcher.batch_size})"
        return f"NSampler(batch_size={self.batcher.batch_size})"

    # =====================================================
    # Properties
    # =====================================================
    @property
    def role_names(self) -> list[str]:
        """
        Return the roles produced by this sampler.

        Returns:
            list[str]: Ordered tuple of :attr:`ROLE_ANCHOR` followed by configured roles.

        """
        return (ROLE_ANCHOR, *self.condition_mapping.keys())

    # =====================================================
    # Helpers
    # =====================================================
    def _standardize_role_idxs(self, d: dict[str, tuple[NDArray, ...]]):
        """
        Align anchor and role indices returned by each role.

        Args:
            d (dict[str, tuple[NDArray, ...]]):
                Mapping from role name to `(anchor_idxs, role_idxs, role_scores)`
                tuples using absolute indices.

        Returns:
            tuple[dict[str, NDArray], dict[str, NDArray]]:
                Pair containing aligned role indices and aligned score arrays keyed by
                :attr:`ROLE_ANCHOR` and each configured role.

        Raises:
            ValueError: If array lengths mismatch, anchors fail to intersect,
            or anchor order cannot be aligned.

        """
        # 1. Convert everything to NumPy arrays
        role_arrays = {}
        for role, arrs in d.items():
            a, r, s = arrs
            a = np.asarray(a).reshape(-1)
            r = np.asarray(r).reshape(-1)
            s = np.asarray(s).reshape(-1)

            if not (len(a) == len(r) == len(s)):
                msg = (
                    f"Role '{role}' returned arrays of mismatched length: "
                    f"{len(a)}, {len(r)}, {len(s)}."
                )
                raise ValueError(msg)

            role_arrays[role] = (a, r, s)

        # 2. Compute global valid anchor set (intersection)
        anchor_sets = [set(a) for (a, _, _) in role_arrays.values()]
        valid_anchors = set.intersection(*anchor_sets)
        if not valid_anchors:
            msg = (
                "No common anchors exist across all roles. "
                "At least one anchor must produce valid matches for every role."
            )
            raise ValueError(msg)

        # 3. For each role, keep only anchors in valid_anchors
        all_role_idxs: dict[str, np.ndarray[int]] = {}
        all_role_scores: dict[str, np.ndarray[float]] = {}
        for role, (a, r, s) in role_arrays.items():
            # Keep only valid anchors
            mask = np.isin(a, list(valid_anchors))
            a2 = a[mask]
            r2 = r[mask]
            s2 = s[mask]

            # Sort by anchor idx
            perm = np.argsort(a2)

            # Apply this permutation to all arrays
            if ROLE_ANCHOR not in all_role_idxs:
                all_role_idxs[ROLE_ANCHOR] = a2[perm]
            elif not np.array_equal(all_role_idxs[ROLE_ANCHOR], a2[perm]):
                raise ValueError("Failed to align anchor indices across roles.")
            all_role_idxs[role] = r2[perm]

            # Apply same perm for scores
            if ROLE_ANCHOR not in all_role_scores:
                all_role_scores[ROLE_ANCHOR] = np.ones_like(s2, dtype=float)
            all_role_scores[role] = s2[perm]

        return all_role_idxs, all_role_scores

    def _find_numeric_matches(
        self,
        anchor_val: Any,
        cond: SimilarityCondition,
        spec: dict[str, Any],
    ) -> tuple[set[int], set[int]]:
        """
        Identify numeric matches using tolerance-based search.

        Args:
            anchor_val (Any):
                Value of the anchor sample.
            cond (SimilarityCondition):
                Rule specifying similarity mode and tolerance.
            spec (dict[str, Any]):
                Column metadata including sorted values,
                index mapping, and categorical flag.

        Returns:
            tuple[set[int], set[int]]: Matched and non-matched relative indices.

        Raises:
            ValueError:
                If the column is categorical or if match and non-match
                sets overlap.

        """
        if spec["categorical"]:
            raise ValueError("Cannot compute numeric match on categorical data.")

        # orig_idxs:    [0, 1, 2, 3, 4, 5, ...]
        # after_sort:   [4, 2, 1, 5, 3, 0, ...]  <- this is what is stored in `original_to_sorted_idxs`
        sorted_col: SortedColumn = spec["sorted"]
        vals = sorted_col.values
        idxs = sorted_col.original_to_sorted_idxs
        tol = cond.tolerance

        # Similar values will be within the [a - tol, a + tol] window of the sorted array
        # Similarity: |a - b| <= tol -> window [a - tol, a + tol]
        left = anchor_val - tol
        right = anchor_val + tol

        li = bisect.bisect_left(vals, left)
        ri = bisect.bisect_right(vals, right)

        sim_idxs = set(idxs[li:ri])
        dissim_idxs = set(idxs) - sim_idxs

        overlap = set.intersection(sim_idxs, dissim_idxs)
        if len(overlap):
            msg = f"Samples detected in both matching and non-match groups: {overlap}"
            raise ValueError(msg)

        # Return (matches, non-matches)
        if cond.mode == "similar":
            return sim_idxs, dissim_idxs

        # Debugging that values are unique in match vs non-match
        # print(f"anchor_val: {anchor_val}")
        # print("sim_vals:", {spec["col"][i] for i in sim_idxs})
        # print("dissim_vals:", {spec["col"][i] for i in dissim_idxs})
        return dissim_idxs, sim_idxs

    def _find_categorical_matches(
        self,
        anchor_val: Any,
        cond: SimilarityCondition,
        spec: dict[str, Any],
    ) -> tuple[set[int], set[int]]:
        """
        Identify exact-match categorical similarities.

        Args:
            anchor_val (Any): Anchor categorical value.
            cond (SimilarityCondition): Similarity rule describing match mode.
            spec (dict[str, Any]): Column metadata including categorical mappings.

        Returns:
            tuple[set[int], set[int]]: Matched and non-matched relative indices.

        Raises:
            ValueError: If the column is numeric or if category groups overlap.

        """
        if not spec["categorical"]:
            raise ValueError("Cannot compute categorical match on numeric data.")

        vals = spec["col"]
        cat_map = spec["cat_map"]
        sim_idxs = set(cat_map.get(anchor_val, []))
        dissim_idxs = set(range(len(vals))) - sim_idxs

        overlap = set.intersection(sim_idxs, dissim_idxs)
        if len(overlap):
            msg = f"Samples detected in both matching and non-match groups: {overlap}"
            raise ValueError(msg)

        # Return (matches, non-matches)
        if cond.mode == "similar":
            return sim_idxs, dissim_idxs
        return dissim_idxs, sim_idxs

    def _compute_scores(
        self,
        anchor_idx: int,
        cand_list: list[int],
        specs: list[dict[str, Any]],
    ) -> np.ndarray[float]:
        """
        Compute per-candidate similarity scores across all conditions.

        Args:
            anchor_idx (int):
                Relative index of the anchor sample.
            cand_list (list[int]):
                Relative indices for candidate samples.
            specs (list[dict[str, Any]]):
                Column and :class:`SimilarityCondition`
                specifications for the role.

        Returns:
            np.ndarray[float]: Mean similarity scores, one per candidate.

        """
        out = []
        for p_idx in cand_list:
            per_cond_score = []
            for spec in specs:
                cond: SimilarityCondition = spec["cond"]
                a_val = spec["col"][anchor_idx]
                b_val = spec["col"][p_idx]
                per_cond_score.append(cond.score(a_val, b_val))
            out.append(float(np.mean(per_cond_score)))
        return np.array(out)

    def _precompute_numeric_sorted(self, arr: NDArray) -> SortedColumn:
        """
        Precompute sorted order for a numeric array.

        Args:
            arr (NDArray): Numeric 1D array.

        Returns:
            SortedColumn: Sorted values and permutation indices.

        """
        order = np.argsort(arr)
        return SortedColumn(values=arr[order], original_to_sorted_idxs=order)

    def _resolve_columns_for_role(
        self,
        view: FeatureSetView,
        conds,
    ) -> list[dict[str, Any]]:
        """
        Resolve and prepare column specifications for a single role.

        Args:
            view (FeatureSetView):
                Bound :class:`FeatureSetView` containing all samples.
            conds (dict[str, SimilarityCondition]):
                Mapping from column identifiers to similarity rules.

        Returns:
            list[dict[str, Any]]:
                List of column specs containing the resolved
                :class:`FeatureSetColumnReference`, raw values, condition,
                and helper structures.

        Raises:
            ValueError:
                If a reference cannot be resolved.

        """
        # Resolve columns for each condition
        specs: list[dict[str, Any]] = []
        for key_str, cond in conds.items():
            # Infer node/domain/key/rep from string
            ref = FeatureSetColumnReference.from_string(
                val=key_str,
                known_attrs={
                    "node_label": view.source.label,
                    "node_id": view.source.node_id,
                },
                experiment=ExperimentContext.get_active(),
            )
            # Gather actual data in the column defined by `ref`
            data = view.get_data(
                columns=f"{ref.domain}.{ref.key}.{ref.rep}",
                fmt=DataFormat.DICT_NUMPY,
            )
            col: np.ndarray = next(iter(data.values()))
            if col.ndim > 1 and all(size == 1 for size in col.shape[1:]):
                col = col.reshape(len(col))

            spec = {
                "key": key_str,
                "ref": ref,
                "cond": cond,
                "col": col,
                "pairwise": cond.metric is not None or col.ndim > 1,
            }

            # We utilize different selection algorithms for numeric and categorical data
            # If numeric, we use a sorted array + binary search
            if spec["pairwise"]:
                specs.append(spec)
                continue
            if np.issubdtype(col.dtype, np.number):
                spec["sorted"] = self._precompute_numeric_sorted(col)
                spec["categorical"] = False
            # For categorical, we use binning of unique values
            else:
                # Build reverse lookup: value -> set of relative indices with same value
                cat_map = {}
                try:
                    for i, v in enumerate(col):
                        cat_map.setdefault(v, []).append(i)
                except TypeError:
                    spec["pairwise"] = True
                else:
                    spec["cat_map"] = cat_map
                    spec["categorical"] = True

            specs.append(spec)

        return specs

    def _generate_role_matches(
        self,
        view: FeatureSetView,
        specs: list[dict[str, Any]],
        role_index: int = 0,
    ):
        """
        Generate matched samples for a single role.

        Args:
            view (FeatureSetView):
                Bound :class:`FeatureSetView` containing samples.
            specs (list[dict[str, Any]]):
                Column specification dictionaries per condition.
            role_index (int):
                Position of this role in the ordered role list, used to derive
                independent per-role RNG seeds when ``n_workers > 1``.

        Returns:
            tuple[list[int], list[int], list[float]]:
                Parallel arrays of anchor indices, matched indices, and match scores.

        Raises:
            ValueError: If a sample is paired with itself or if ``n_workers > 1``
                and any condition uses a custom ``metric`` callable.

        """
        n_anchors = len(view)

        # ------------------------------------------------
        # Parallel sampling (n_workers > 1)
        # ------------------------------------------------
        if self.n_workers > 1:
            for spec in specs:
                if spec["cond"].metric is not None:
                    msg = (
                        "Parallel processing (n_workers > 1) is not supported when "
                        "a SimilarityCondition has a custom metric callable. "
                        "Set n_workers=1 or remove the custom metric."
                    )
                    raise ValueError(msg)

            effective_workers = min(self.n_workers, n_anchors)

            # Derive a role-specific seed base so anchors in different roles get
            # independent RNG streams even when self.seed is the same.
            if self.seed is not None:
                role_seq = np.random.SeedSequence(self.seed).spawn(role_index + 1)[-1]
                seed_base: int | None = int(role_seq.generate_state(1)[0])
            else:
                seed_base = None

            minimal_specs = _build_minimal_specs(specs)

            # Split anchor indices into even chunks
            all_rel_idxs = list(range(n_anchors))
            chunk_size = (n_anchors + effective_workers - 1) // effective_workers
            chunks = [
                c
                for c in (
                    all_rel_idxs[i * chunk_size : (i + 1) * chunk_size]
                    for i in range(effective_workers)
                )
                if c
            ]

            anchor_abs_idxs: list[int] = []
            role_abs_idxs: list[int] = []
            role_scores: list[float] = []

            # Manager creates a server process whose proxy objects are picklable
            # under Windows' spawn start method (unlike bare Queue/Value).
            with Manager() as manager:
                # Workers put(1) after each anchor; main thread drains and calls tick()
                progress_counter = manager.Queue()

                with ProcessPoolExecutor(max_workers=effective_workers) as executor:
                    pending = {
                        executor.submit(
                            _process_anchor_chunk,
                            chunk,
                            n_anchors,
                            view.indices,
                            minimal_specs,
                            self.max_samples_per_anchor,
                            self.choose_best_only,
                            seed_base,
                            progress_counter,
                        )
                        for chunk in chunks
                    }

                    while pending:
                        # Short timeout so progress is drained at ~50 ms granularity
                        done, pending = futures_wait(pending, timeout=0.05)

                        # Drain any per-anchor completions — tick() always in main thread
                        drained = progress_counter.qsize()
                        for _ in range(drained):
                            progress_counter.get_nowait()
                        if drained:
                            self._progress_task.tick(n=drained)

                        for future in done:
                            a_chunk, r_chunk, s_chunk = future.result()
                            anchor_abs_idxs.extend(a_chunk)
                            role_abs_idxs.extend(r_chunk)
                            role_scores.extend(s_chunk)

                    # Final drain — workers are done, qsize() is exact here
                    remaining = progress_counter.qsize()
                    for _ in range(remaining):
                        progress_counter.get_nowait()
                    if remaining:
                        self._progress_task.tick(n=remaining)

            return anchor_abs_idxs, role_abs_idxs, role_scores

        # ------------------------------------------------
        # Sequential sampling (n_workers = 1)
        # ------------------------------------------------
        abs_indices = view.indices

        # Store selected pairings
        # - anchor + role store relative indices
        # - score stores scores of pairing
        anchor_abs_idxs = []
        role_abs_idxs = []
        role_scores = []

        for rel_idx in range(n_anchors):
            # Collect matches per condition
            per_cond_matches = []
            per_cond_fallbacks = []

            # If a condition does not allow fallback, any sample that do not match
            # that condition cannot be used in other conditions. We use `blocked_rel_idxs`
            # to determine which samples cannot be used
            blocked_rel_idxs: set[int] = set()

            for spec in specs:
                cond: SimilarityCondition = spec["cond"]
                anchor_val = spec["col"][rel_idx]

                # Find matches & non-matches bases on data type
                if spec["pairwise"]:
                    matches, non_matches = _find_pairwise_matches(
                        anchor_val,
                        cond,
                        spec["col"],
                    )
                elif not spec["categorical"]:
                    matches, non_matches = self._find_numeric_matches(
                        anchor_val=anchor_val,
                        cond=cond,
                        spec=spec,
                    )
                else:
                    matches, non_matches = self._find_categorical_matches(
                        anchor_val=anchor_val,
                        cond=cond,
                        spec=spec,
                    )

                # Remove any blocked idxs and anchor
                matches -= blocked_rel_idxs
                matches.discard(rel_idx)
                per_cond_matches.append(matches)

                # Check if fallback is allowed for this cond
                if cond.allow_fallback:
                    per_cond_fallbacks.append(non_matches)
                else:
                    blocked_rel_idxs |= non_matches

            # Compute the set of indices that are globally allowed after
            # enforcing all strict (no-fallback) conditions.
            allowed_idxs: set[int] = (
                set(range(len(view))) - blocked_rel_idxs - {rel_idx}
            )
            if not allowed_idxs:
                # No valid candidates for this anchor
                continue

            # Combine across all conditions
            full_matches: set[int] = set.intersection(*per_cond_matches) & allowed_idxs
            partial_matches: set[int] = (
                set.union(*per_cond_matches) & allowed_idxs
            ) - full_matches
            non_matches: set[int] = allowed_idxs - full_matches - partial_matches

            # Determine number of pairing to select
            n_select: int = self.max_samples_per_anchor or (len(view) - 1)

            selected_pairs: list[int] = []
            selected_scores: list[float] = []

            # Search in following order: full_matches -> partial -> non
            for group in (full_matches, partial_matches, non_matches):
                if not group:
                    continue

                # Convert set to list for stable processing
                group_list: list[int] = list(group)

                # Perform full scoring only if requested (expensive)
                if self.choose_best_only:
                    scores: np.ndarray[float] = self._compute_scores(
                        anchor_idx=rel_idx,
                        cand_list=group_list,
                        specs=specs,
                    )
                    order = np.flip(np.argsort(scores))  # higher score = better match
                    group_selected = [group_list[j] for j in order[:n_select]]
                    group_scores = [scores[j] for j in order[:n_select]]
                # Otherwise, use random selection
                else:
                    self.rng.shuffle(group_list)
                    group_selected = group_list[:n_select]
                    group_scores = self._compute_scores(
                        anchor_idx=rel_idx,
                        cand_list=group_selected,
                        specs=specs,
                    )

                # Record selection
                selected_pairs.extend(list(group_selected))
                selected_scores.extend(list(group_scores))

                # Check if need to select from next group
                n_select -= len(group_selected)
                if n_select <= 0:
                    break

            # Records pairing for this single anchor
            for p_rel_idx, score in zip(selected_pairs, selected_scores, strict=True):
                if p_rel_idx == rel_idx:
                    msg = f"Pairing between the same sample is not allowed: {rel_idx} == {p_rel_idx}"
                    raise ValueError(msg)

                anchor_abs_idxs.append(abs_indices[rel_idx])
                role_abs_idxs.append(abs_indices[p_rel_idx])
                role_scores.append(score)

            # Update progress bar
            self._progress_task.tick(n=1)

        return anchor_abs_idxs, role_abs_idxs, role_scores

    # ================================================
    # Configurable
    # ================================================
    def get_config(self) -> dict[str, Any]:
        """
        Return configuration required to reconstruct this sampler.

        Returns:
            dict[str, Any]: Serializable sampler configuration (sources excluded).

        """
        cfg = super().get_config()
        cfg.update(
            {
                "sampler_name": "NSampler",
                "condition_mapping": self.condition_mapping,
                "max_samples_per_anchor": self.max_samples_per_anchor,
                "choose_best_only": self.choose_best_only,
                "n_workers": self.n_workers,
            },
        )
        return cfg

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> NSampler:
        """
        Construct a sampler from configuration.

        Args:
            config (dict[str, Any]): Serialized sampler configuration.

        Returns:
            NSampler: Unbound sampler instance.

        Raises:
            ValueError: If the configuration was not produced by :meth:`get_config`.

        """
        if ("sampler_name" not in config) or (config["sampler_name"] != "NSampler"):
            raise ValueError("Invalid config for NSampler.")

        return cls(
            condition_mapping=config["condition_mapping"],
            batch_size=config["batch_size"],
            shuffle=config["shuffle"],
            max_samples_per_anchor=config["max_samples_per_anchor"],
            choose_best_only=config["choose_best_only"],
            group_by=config["group_by"],
            group_by_role=config["group_by_role"],
            stratify_by=config["stratify_by"],
            stratify_by_role=config["stratify_by_role"],
            strict_stratification=config["strict_stratification"],
            drop_last=config["drop_last"],
            seed=config["seed"],
            show_progress=config["show_progress"],
            n_workers=config.get("n_workers", 1),
        )
