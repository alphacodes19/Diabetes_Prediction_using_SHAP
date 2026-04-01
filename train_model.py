import pandas as pd

# Step 1: Load file (it's actually CSV)
df = pd.read_csv('E:/College_Project/nhanes_diabetes_clean.xls', header=None)

# Step 2: Split the single column into multiple columns
df = df[0].str.split(',', expand=True)

# Step 3: Set first row as header
df.columns = df.iloc[0]
df = df[1:].reset_index(drop=True)

# Step 5: Convert to numeric
cols = [
    'RIDAGEYR',
    'RIAGENDR',
    'BMXBMI',
    'SBP_mean',
    'DBP_mean',
    'LBXGLU',
    'LBXGH',
    'diabetes_label'
]
for col in cols:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# Step 6: Check result
print("Shape:", df.shape)
print(df.head())
print(df.columns)