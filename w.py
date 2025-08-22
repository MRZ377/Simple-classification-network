import pandas as pd

df = pd.read_excel('./Test8/dog.xlsx')
df.to_csv('./Test8/dog.csv', index=False, encoding='utf-8')