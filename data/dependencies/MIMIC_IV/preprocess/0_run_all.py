# Code from: https://github.com/Ladbaby/PyOmniTS
'''
Launcher script that invokes all MIMIC-IV preprocessing scripts sequentially.

sha256 checksums of output files are also checked.
'''

import hashlib
import csv
import gzip
import os
import subprocess
import sys
import warnings

warnings.filterwarnings('ignore')


MIMIC_IV_3_REQUIRED_COLUMNS = {
    "hosp/admissions.csv.gz": {"subject_id", "hadm_id", "admittime", "dischtime"},
    "hosp/patients.csv.gz": {"subject_id", "anchor_age"},
    "hosp/labevents.csv.gz": {"subject_id", "hadm_id", "charttime", "valuenum", "itemid"},
    "hosp/d_labitems.csv.gz": {"itemid", "label"},
    "hosp/prescriptions.csv.gz": {"subject_id", "hadm_id", "starttime", "dose_val_rx", "dose_unit_rx", "drug"},
    "icu/chartevents.csv.gz": {"hadm_id"},
    "icu/outputevents.csv.gz": {"subject_id", "hadm_id", "charttime", "itemid", "value"},
    "icu/inputevents.csv.gz": {"subject_id", "hadm_id", "starttime", "endtime", "itemid", "amount", "amountuom", "rate", "rateuom", "patientweight", "ordercategorydescription"},
    "icu/d_items.csv.gz": {"itemid", "label"},
}


def validate_mimic_iv_3(root):
    """Fail early with a useful message when the v3.0 export is incomplete."""
    missing_files = []
    schema_errors = []
    for relative_path, required_columns in MIMIC_IV_3_REQUIRED_COLUMNS.items():
        path = os.path.join(root, relative_path)
        if not os.path.isfile(path):
            missing_files.append(relative_path)
            continue
        with gzip.open(path, mode="rt", encoding="utf-8", newline="") as file:
            columns = set(next(csv.reader([file.readline()])))
        missing_columns = required_columns - columns
        if missing_columns:
            schema_errors.append(f"{relative_path}: missing {sorted(missing_columns)}")
    if missing_files or schema_errors:
        details = []
        if missing_files:
            details.append("missing files: " + ", ".join(missing_files))
        details.extend(schema_errors)
        raise RuntimeError("The selected folder is not a compatible MIMIC-IV 3.0 export:\n  " + "\n  ".join(details))

def sha256_checksum(filename, chunk_size=8192):
    sha256 = hashlib.sha256()
    with open(filename, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            sha256.update(chunk)
    return sha256.hexdigest()

def check_package_version():
    import numpy
    import pandas

    if numpy.__version__ != "1.24.4":
        print(f"WARNING: numpy==1.24.4 is strongly recommended. Current version is {numpy.__version__}. You may get incorrect results!")
    if pandas.__version__ != "2.0.3":
        print(f"WARNING: pandas==2.0.3 is strongly recommended. Current version is {pandas.__version__}. You may get incorrect results!")


def main():
    check_package_version()
    # Get the absolute path of the directory where this launcher script resides
    script_dir = os.path.dirname(os.path.abspath(__file__))

    target_script_name_list = [
        "1_Admissions.py",
        "2_Outputs.py",
        "3_LabEvents.py",
        "4_Prescriptions.py",
        "5_InputEvents.py",
        "6_DataMerging.py"
    ]
    legacy_output_file_name_and_checksum_dict = {
        1: { # indexed by iteration counter
            "Admissions_processed.csv": "07374d7fdfefd98b441c4c2708d98086b8b3e5df6be594732e8dc0f6ab4ca033"
        },
        2: {
            "OUTPUTS_processed.csv": "486ee10f69ddb65d6f9bea50a615134f20bfa64c73298717ff7736fda70a5c01"
        },
        3: {
            "LAB_processed.csv": "7b638a1ebf591502edcb106b7aaadf79a3f5075c9c81a477fb4d795a74d29780"
        },
        4: {
            "PRESCRIPTIONS_processed.csv": "fc62c4e13c28c1dc095327a32b6011c4af3da52b2114d9a2e82af8838bf13242"
        },
        5: {
            "INPUTS_processed.csv": "9b363af5a6049e76ce71c38e67240ff465877a0ceed99424f1997b23d4b4e46c"
        },
        6: {
            "full_dataset.csv": "f2b09be20b021a681783d92a0091a49dcd23d8128011cb25990a61b1c2c1210f"
        }
    }

    raw_file_path = os.path.abspath(os.path.expanduser(input("Enter the MIMIC-IV 3.0 folder path (the folder containing hosp/, icu/, and LICENSE.txt): ").strip()))
    validate_mimic_iv_3(raw_file_path)
    modern_layout = os.path.isfile(os.path.join(raw_file_path, "hosp", "admissions.csv.gz"))
    raw_file_path = raw_file_path + os.sep
    outfile_path = os.path.expanduser("~/.tsdm/rawdata/MIMIC_IV_Bilos2021/")
    os.makedirs(outfile_path, exist_ok=True)

    for i, target_script_name in enumerate(target_script_name_list, start=1):
        target_script = os.path.join(script_dir, target_script_name)

        print(f"Running {target_script}")
        subprocess.run([sys.executable, target_script, raw_file_path], check=True)
        for output_file_name, checksum_groundtruth in legacy_output_file_name_and_checksum_dict[i].items():
            if modern_layout:
                print(f"Checksum verification for {output_file_name} skipped: stored checksums describe the legacy MIMIC-IV 1.0 cohort, not v3.0.")
                continue
            if i == 6:
                checksum = sha256_checksum(outfile_path+output_file_name)
            else:
                checksum = sha256_checksum(f"{raw_file_path}processed/{output_file_name}")
            if checksum == checksum_groundtruth:
                print(f"Checksum verification for {output_file_name} passed.")
            else:
                print(f"WARNING: checksum incorrect for {output_file_name}!")

    print(f"""MIMIC-IV data preprocessing finished! These intermediate files under {raw_file_path}processed can be deleted:
    - Admissions_processed.csv
    - INPUTS_processed.csv
    - OUTPUTS_processed.csv
    - LAB_processed.csv
    - PRESCRIPTIONS_processed.csv""")

if __name__ == "__main__":
    main()
