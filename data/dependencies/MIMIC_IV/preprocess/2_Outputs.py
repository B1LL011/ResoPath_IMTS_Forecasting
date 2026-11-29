# Code from: https://github.com/Ladbaby/PyOmniTS
import sys

import pandas as pd

file_path = sys.argv[1]

adm = pd.read_csv(f"{file_path}processed/Admissions_processed.csv")

# Stream the v3.0 table and retain only the selected admissions. Loading the
# complete table can otherwise require several times the compressed file size.
adm_ids = set(adm["hadm_id"].dropna())
output_columns = ["subject_id", "hadm_id", "charttime", "itemid", "value"]
selected_chunks = []
for chunk in pd.read_csv(
    f"{file_path}icu/outputevents.csv.gz",
    usecols=output_columns,
    chunksize=500_000,
    low_memory=False,
):
    chunk = chunk.loc[chunk["hadm_id"].isin(adm_ids)]
    if not chunk.empty:
        selected_chunks.append(chunk)
outputs = (
    pd.concat(selected_chunks, ignore_index=True)
    if selected_chunks
    else pd.DataFrame(columns=output_columns)
)

print(f'Patients after admission id filter: {outputs["subject_id"].nunique()}')

# get item names
item_id=pd.read_csv(f'{file_path}icu/d_items.csv.gz')
item_id_1=item_id[["itemid","label"]]

outputs_2=pd.merge(outputs,item_id_1,on="itemid")
print(f'Patients after admission id filter: {outputs_2["subject_id"].nunique()}')

# take only the n most used items
n_best=15
pat_for_item=outputs_2.groupby("label")["subject_id"].nunique()
frequent_labels=pat_for_item.sort_values(ascending=False)[:n_best]
outputs_3=outputs_2.loc[outputs_2["label"].isin(list(frequent_labels.index))].copy()

print(f'Patients after high occurence filter: {outputs_3["subject_id"].nunique()}')

outputs_label_list=['Foley', 'Void', 'OR Urine', 'Chest Tube', 'Oral Gastric', 'Pre-Admission', 'TF Residual', 'OR EBL', 'Emesis', 'Nasogastric', 'Stool', 'Jackson Pratt', 'TF Residual Output', 'Fecal Bag', 'Straight Cath']
outputs_bis=outputs_2.loc[outputs_2["label"].isin(outputs_label_list)].copy()

print(f'Patients after label filter: {outputs_bis["subject_id"].nunique()}')

outputs_3=outputs_bis.copy()

outputs_3.to_csv(f"{file_path}processed/OUTPUTS_processed.csv")
print(f'{file_path}processed/OUTPUTS_processed.csv saved')
