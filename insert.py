import sqlite3
import csv

conn = sqlite3.connect('./Test8/dog.db')

cursor = conn.cursor()

csv_file = './Test8/dog.csv'
with open(csv_file, 'r',encoding='utf-8-sig') as f:
    csvreader = csv.DictReader(f)
    headers = [header.strip() for header in csvreader.fieldnames]
    csvreader.fieldnames = headers
    for row in csvreader:
        clean_row = {key:value.strip() if value and value.strip() else None for key,value in row.items()}
        cursor.execute(
            '''
            INSERT INTO dogs(class_id, class_name, intoduction)
            VALUES(?,?,?)
            ''',(clean_row['class_id'], clean_row['犬类名称'], clean_row['犬类介绍'])
        )
conn.commit()
conn.close()
