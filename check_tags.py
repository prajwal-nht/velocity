import pandas as pd
csv_path = r"D:\motivision\Elp_Front_Squat_Set_2_2026_03_11_17_46_45_stream2 (1).csv"
df = pd.read_csv(csv_path)
print("Unique Tags found in CSV:")
print(df['Tag'].unique())
