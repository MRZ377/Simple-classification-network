import sqlite3

conn = sqlite3.connect('./Test8/dog.db')

cursor = conn.cursor()

cursor.execute(
    '''
    CREATE TABLE IF NOT EXISTS dogs(
    class_id INT PRIMARY KEY,
    class_name VARCHAR(20) NOT NULL,
    intoduction TEXT
    )
    '''
)