import sqlite3

def init_db():
    conn = sqlite3.connect("database/users.db")
    c = conn.cursor()
    c.execute("""
        CREATE TABLE IF NOT EXISTS users (
            username TEXT PRIMARY KEY,
            warnings INTEGER,
            blocked INTEGER
        )
    """)
    conn.commit()
    conn.close()

def get_user(username):
    conn = sqlite3.connect("database/users.db")
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE username=?", (username,))
    user = c.fetchone()
    conn.close()
    return user

def update_user(username, warnings, blocked):
    conn = sqlite3.connect("database/users.db")
    c = conn.cursor()
    c.execute("REPLACE INTO users VALUES (?, ?, ?)",
              (username, warnings, blocked))
    conn.commit()
    conn.close()