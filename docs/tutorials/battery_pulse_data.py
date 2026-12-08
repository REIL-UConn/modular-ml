"""Example datasets for ModularML tutorials."""

import hashlib
import pickle
import tempfile
import urllib.request
import warnings
from pathlib import Path

import numpy as np


def _process_finetuning_data(data: dict) -> dict:
    """
    Process raw finetuning dataset into cleaned dict.

    Steps:
    1. Compute cumulative cycle counts per cell
    2. Align charge and discharge pulses
    3. Create current profiles
    4. Extract and organize all fields

    Args:
        data: Raw data dict from pickle file

    Returns:
        Cleaned data dict ready for FeatureSet

    """

    def _create_cumulative_cycle_counts(
        cell_ids: np.ndarray,
        rpt_nums: np.ndarray,
        cycle_counts: np.ndarray,
    ) -> np.ndarray:
        """
        For each cell_id, compute the cumulative cycle count across its RPT numbers.

        The input arrays are parallel and equal length. Each (cell_id, rpt_num)
        group may repeat multiple times (e.g., 9 duplicates for 9 SOC levels).
        The function collapses duplicates within a group, sorts by RPT number,
        and takes the cumulative sum of cycle_counts for that cell only.

        Args:
            cell_ids: Array of cell identifiers (N,)
            rpt_nums: Array of RPT numbers (N,)
            cycle_counts: Array of cycle counts per RPT (N,)

        Returns:
            Array of cumulative cycle counts (N,)

        """
        cum_cycle_nums = np.empty_like(cycle_counts)

        # Process each cell_id separately
        for cid in np.unique(cell_ids):
            mask = cell_ids == cid

            # Restrict arrays to this cell
            rpt_sub = rpt_nums[mask]
            cycles_sub = cycle_counts[mask]

            # Unique RPT numbers for this cell
            rpt_unique, first_idx = np.unique(rpt_sub, return_index=True)

            # Cycle count per RPT (one value per RPT)
            cycles_per_rpt = cycles_sub[first_idx]

            # Sort by RPT number and take cumulative sum
            order = np.argsort(rpt_unique)
            rpt_sorted = rpt_unique[order]
            cum_cycles = np.cumsum(cycles_per_rpt[order])

            # Map cumulative cycles back to every element of this cell's subset
            cum_map = dict(zip(rpt_sorted, cum_cycles, strict=True))
            cum_cycle_nums[mask] = [cum_map[r] for r in rpt_sub]

        return cum_cycle_nums

    def _align_charge_discharge_pulses(data: dict) -> tuple[np.ndarray, np.ndarray]:
        """
        Find matching discharge pulse for each charge pulse.

        Matching criteria:
        - Same cell_id
        - Same group_id
        - Same rpt
        - Same soc
        - Opposite pulse_type (chg vs dchg)

        Args:
            data: Raw data dict with keys: pulse_type, cell_id, group_id, rpt, soc

        Returns:
            Tuple of (charge_indices, discharge_indices) as parallel arrays

        Raises:
            ValueError: If any charge pulse has != 1 matching discharge pulse

        """
        chg_idxs = np.where(data["pulse_type"] == "chg")[0]
        dchg_idxs = []

        for chg_idx in chg_idxs:
            matching_dchg = np.where(
                (data["pulse_type"] == "dchg")
                & (data["cell_id"] == data["cell_id"][chg_idx])
                & (data["group_id"] == data["group_id"][chg_idx])
                & (data["rpt"] == data["rpt"][chg_idx])
                & (data["soc"] == data["soc"][chg_idx]),
            )[0]

            if len(matching_dchg) != 1:
                msg = (
                    f"Expected exactly 1 matching discharge pulse for charge index {chg_idx}. "
                    f"Found {len(matching_dchg)} matches."
                )
                raise ValueError(msg)

            dchg_idxs.append(matching_dchg[0])

        return chg_idxs, np.asarray(dchg_idxs)

    def _create_current_profiles(n_samples: int) -> tuple[np.ndarray, np.ndarray]:
        """
        Create charge and discharge current profiles.

        Current profile structure:
        - 1s: 0 A (initial rest)
        - 30s: C/5 rate (0.24 A for 1.2 Ah cell)
        - 10s: 1C rate (1.2 A)
        - 60s: 0 A (rest)
        - Total: 101 seconds

        Args:
            n_samples: Number of pulse pairs to create profiles for

        Returns:
            Tuple of (charge_currents, discharge_currents), each shape (n_samples, 101)

        """
        # Define single current profile (101 timesteps)
        c5 = np.full(shape=30, fill_value=1.2 / 5)  # C/5 rate
        c = np.full(shape=10, fill_value=1.2)  # 1C rate
        rest = np.full(shape=60, fill_value=0)  # Rest period

        chg_iprofile_single = np.hstack([0, c5, c, rest])  # Shape: (101,)

        # Replicate for all samples
        chg_currents = np.tile(
            chg_iprofile_single,
            (n_samples, 1),
        )  # Shape: (n_samples, 101)
        dchg_currents = -1 * chg_currents

        return chg_currents, dchg_currents

    # Clean invalid samples
    valid = (
        (data["soc - coulomb"] >= 0)
        & (data["soc - coulomb"] <= 100)
        & (data["soh"] >= 0)
        & (data["soh"] <= 100)
    )
    filtered_data = {key: value[valid] for key, value in data.items()}

    print("Computing cumulative cycle counts...")
    num_cycles_cumulative = _create_cumulative_cycle_counts(
        cell_ids=filtered_data["cell_id"],
        rpt_nums=filtered_data["rpt"],
        cycle_counts=filtered_data["num_cycles"],
    )

    print("Aligning charge and discharge pulses...")
    chg_idxs, dchg_idxs = _align_charge_discharge_pulses(filtered_data)

    print(f"Found {len(chg_idxs)} aligned charge-discharge pulse pairs")

    # Create current profiles
    chg_iprofile, dchg_iprofile = _create_current_profiles(len(chg_idxs))

    # Build cleaned filtered_data dictionary
    cleaned_data = {
        # Features
        "chg_voltage": filtered_data["voltage"][chg_idxs],
        "dchg_voltage": filtered_data["voltage"][dchg_idxs],
        "chg_current": chg_iprofile,
        "dchg_current": dchg_iprofile,
        # Targets
        "soh": filtered_data["soh"][chg_idxs],
        # Tags
        "cell_id": filtered_data["cell_id"][chg_idxs],
        "group_id": filtered_data["group_id"][chg_idxs],
        "rpt": filtered_data["rpt"][chg_idxs],
        "num_cycles": filtered_data["num_cycles"][chg_idxs],
        "num_cycles_cumulative": num_cycles_cumulative[chg_idxs],
        "expected_soc": filtered_data["soc"][chg_idxs],
        "true_soc": filtered_data["soc - coulomb"][chg_idxs],
    }

    print(f"Cleaned data shape: {cleaned_data['chg_voltage'].shape}")
    return cleaned_data


_NMC_URL = (
    "https://raw.githubusercontent.com/REIL-UConn/"
    "fine-tuning-for-rapid-soh-estimation/main/"
    "processed_data/UConn-ILCC-NMC/data_slowpulse_1.pkl"
)
_NMC_SHA256 = "e2ce7e3b80204f8277c8561b73662e7e65f2c4da0cb04a143567c0823b940e38"


def _load_nmc_file(path: Path) -> dict:
    with path.open("rb") as file:
        digest = hashlib.sha256()
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
        if digest.hexdigest() != _NMC_SHA256:
            msg = f"Unexpected NMC pulse file checksum. Remove {path} and retry."
            raise ValueError(msg)
        file.seek(0)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=DeprecationWarning)
            return pickle.load(file)


def load_battery_pulse_data(
    cache_dir: str | Path = "data/battery_pulses",
) -> dict[str, np.ndarray]:
    """
    Load paired NMC battery pulses and SOH labels from the UConn-ILCC study.

    The first call downloads the study's processed NMC pulse file. Later calls
    reuse the verified download. The default directory is relative to the
    current working directory. To run offline, put the official
    ``data_slowpulse_1.pkl`` file in ``cache_dir`` before calling this function.
    The returned arrays can be passed to ``FeatureSet.from_dict``.
    """
    cache_dir = Path(cache_dir).expanduser()
    cache_dir.mkdir(parents=True, exist_ok=True)
    path = cache_dir / "data_slowpulse_1.pkl"
    if path.is_file():
        return _process_finetuning_data(_load_nmc_file(path))

    with tempfile.TemporaryDirectory(dir=cache_dir) as temp_dir:
        pending = Path(temp_dir) / path.name
        try:
            urllib.request.urlretrieve(_NMC_URL, pending)
        except OSError as exc:
            msg = (
                f"Could not download the NMC pulse data. Download {_NMC_URL} to {path}."
            )
            raise RuntimeError(msg) from exc
        raw_data = _load_nmc_file(pending)
        pending.replace(path)

    return _process_finetuning_data(raw_data)


if __name__ == "__main__":
    load_battery_pulse_data()
