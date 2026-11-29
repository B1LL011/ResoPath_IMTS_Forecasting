# Code from: https://github.com/Ladbaby/PyOmniTS
import os
import sys

import numpy as np
import pandas as pd

file_path = os.path.abspath(os.path.expanduser(sys.argv[1]))
module = "hosp" if os.path.isfile(os.path.join(file_path, "hosp", "admissions.csv.gz")) else "core"
fn = os.path.join(module, 'admissions.csv.gz')

adm = pd.read_csv(os.path.join(file_path, fn), compression='gzip')

#keep only patients present in patients data
patients_df=pd.read_csv(os.path.join(file_path, module, 'patients.csv.gz'))
adm_dob=pd.merge(patients_df[["subject_id","anchor_age"]],adm,on="subject_id")

df=adm.groupby("subject_id")["hadm_id"].nunique()
subj_ids=list(df[df==1].index)
adm_1=adm_dob.loc[adm_dob["subject_id"].isin(subj_ids)]
print(f"Patients after subject id filter: {len(adm_1.index)}")


# time of stay in ICU
adm_1=adm_1.copy()
adm_1['admittime']=pd.to_datetime(adm_1["admittime"], format='%Y-%m-%d %H:%M:%S')
adm_1['dischtime']=pd.to_datetime(adm_1["dischtime"], format='%Y-%m-%d %H:%M:%S')

adm_1["elapsed_time"]=adm_1["dischtime"]-adm_1["admittime"]
adm_1["elapsed_days"]=adm_1["elapsed_time"].dt.days 

adm_2=adm_1.loc[(adm_1["elapsed_days"]<30) & (adm_1["elapsed_days"]>2)]
print(f"Patients after time of stay filter: {len(adm_2.index)}")

# only patients older than 15
adm_2_15=adm_2.loc[adm_2["anchor_age"]>15].copy()
print(f"Patients after age filter: {len(adm_2_15.index)}")

# workaround:
ids = set()
for chunk in pd.read_csv(os.path.join(file_path, 'icu', 'chartevents.csv.gz'), usecols=['hadm_id'], chunksize=1000000):
    ids.update(chunk['hadm_id'].dropna().astype('int64').unique())


adm_2_15_chart=adm_2_15.loc[adm_2_15["hadm_id"].isin(ids)].copy()
print(f"Patients after admission id filter: {len(adm_2_15_chart.index)}")

processed_path = os.path.join(file_path, "processed")
os.makedirs(processed_path, exist_ok=True)
output_file = os.path.join(processed_path, "Admissions_processed.csv")
adm_2_15_chart.to_csv(output_file)
print(f'{output_file} saved')
