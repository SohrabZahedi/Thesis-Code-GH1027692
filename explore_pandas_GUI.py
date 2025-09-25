import pandas as pd 
from pandasgui import show

df = pd.read_excel(r'C:/Users/Salar/Desktop/sohrab/Final Model/Extracted Data.xlsx', engine='openpyxl')

df = pd.DataFrame(df)
show(df)