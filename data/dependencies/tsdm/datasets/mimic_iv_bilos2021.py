r"""MIMIC-IV clinical dataset.

Abstract
--------
Retrospectively collected medical data has the opportunity to improve patient care through knowledge discovery and
algorithm development. Broad reuse of medical data is desirable for the greatest public good, but data sharing must
be done in a manner which protects patient privacy. The Medical Information Mart for Intensive Care (MIMIC)-III
database provided critical care data for over 40,000 patients admitted to intensive care units at the
Beth Israel Deaconess Medical Center (BIDMC). Importantly, MIMIC-III was deidentified, and patient identifiers
were removed according to the Health Insurance Portability and Accountability Act (HIPAA) Safe Harbor provision.
MIMIC-III has been integral in driving large amounts of research in clinical informatics, epidemiology,
and machine learning. Here we present MIMIC-IV, an update to MIMIC-III, which incorporates contemporary data
and improves on numerous aspects of MIMIC-III. MIMIC-IV adopts a modular approach to data organization,
highlighting data provenance and facilitating both individual and combined use of disparate data sources.
MIMIC-IV is intended to carry on the success of MIMIC-III and support a broad set of applications within healthcare.
"""

__all__ = ["MIMIC_IV_Bilos2021"]


from pathlib import Path

import numpy as np
import pyarrow.csv

from data.dependencies.tsdm.datasets.base import SingleFrameDataset


class MIMIC_IV_Bilos2021(SingleFrameDataset):
    r"""MIMIC-IV Clinical Database.

    Retrospectively collected medical data has the opportunity to improve patient care through knowledge discovery and
    algorithm development. Broad reuse of medical data is desirable for the greatest public good, but data sharing must
    be done in a manner which protects patient privacy. The Medical Information Mart for Intensive Care (MIMIC)-III
    database provided critical care data for over 40,000 patients admitted to intensive care units at the
    Beth Israel Deaconess Medical Center (BIDMC). Importantly, MIMIC-III was deidentified, and patient identifiers
    were removed according to the Health Insurance Portability and Accountability Act (HIPAA) Safe Harbor provision.
    MIMIC-III has been integral in driving large amounts of research in clinical informatics, epidemiology,
    and machine learning. Here we present MIMIC-IV, an update to MIMIC-III, which incorporates contemporary data
    and improves on numerous aspects of MIMIC-III. MIMIC-IV adopts a modular approach to data organization,
    highlighting data provenance and facilitating both individual and combined use of disparate data sources.
    MIMIC-IV is intended to carry on the success of MIMIC-III and support a broad set of applications within healthcare.
    """

    BASE_URL = r"https://www.physionet.org/content/mimiciv/get-zip/3.0/"
    INFO_URL = r"https://www.physionet.org/content/mimiciv/3.0/"
    HOME_URL = r"https://mimic.mit.edu/"
    GITHUB_URL = r"https://github.com/mbilos/neural-flows-experiments"
    # The v1.0 hashes and row counts are invalid for the expanded v3.0 cohort.
    DATASET_SHA256 = None
    RAWDATA_SHA256 = None
    DATASET_SHAPE = None
    RAWDATA_SHAPE = None
    dataset_files = "timeseries.parquet"
    rawdata_files = r"full_dataset.csv"
    rawdata_paths: Path
    index = ["timeseries"]

    def validate(self, filespec, /, *, reference=None):
        """Avoid loading a version-dependent multi-GB file solely to hash it."""
        if reference is not None:
            return super().validate(filespec, reference=reference)
        path = Path(filespec)
        if not path.exists():
            raise FileNotFoundError(f"File '{path.name}' does not exist!")

    def _clean(self):
        if not self.rawdata_paths.exists():
            raise RuntimeError(
                f"Please apply the preprocessing code found at {self.GITHUB_URL}."
                f"\nPut the resulting file '{self.rawdata_files}' in {self.RAWDATA_DIR}."
            )

        # self.validate_filehash(key, self.rawdata_paths, reference=self.RAWDATA_SHA256)

        table = pyarrow.csv.read_csv(self.rawdata_paths)
        ts = table.to_pandas(self_destruct=True)

        if list(ts.columns[:2]) != ["hadm_id", "time_stamp"]:
            raise ValueError("MIMIC-IV data must start with hadm_id and time_stamp columns")
        if (ts.shape[1] - 2) % 2:
            raise ValueError("MIMIC-IV data must contain one mask column for every value column")
        for value_column, mask_column in zip(ts.columns[2::2], ts.columns[3::2]):
            if not value_column.startswith("Value_label_") or mask_column != value_column.replace("Value_", "Mask_", 1):
                raise ValueError(f"Mismatched MIMIC-IV value/mask columns: {value_column}, {mask_column}")

        ts = ts.sort_values(by=["hadm_id", "time_stamp"])
        ts = ts.astype(
            {
                "hadm_id": "int32",
                "time_stamp": "int16",
            }
        )
        ts = ts.set_index(list(ts.columns[:2]))
        for i, col in enumerate(ts):
            if i % 2 == 1:
                continue
            ts[col] = np.where(ts.iloc[:, i + 1], ts[col], np.nan)
        ts = ts.drop(columns=ts.columns[1::2])
        ts = ts.sort_index()
        ts = ts.astype("float32")
        ts.to_parquet(self.dataset_paths)

    def _download(self, **kwargs):
        if not self.rawdata_paths.exists():
            raise RuntimeError(
                f"Please apply the preprocessing code found at {self.GITHUB_URL}."
                f"\nPut the resulting file '{self.rawdata_files}' in {self.rawdata_paths}."
            )
