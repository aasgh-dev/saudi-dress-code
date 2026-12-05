import sqlite3

connection = sqlite3.connect("saudi_dress_code.db")

cursor=connection.cursor()

sql = """create table if not exists frame(
    frame_id integer primary key autoincrement,
    captured_at text not null default current_timestamp,
    persons_count integer not null,
    compliant_count integer not null,
    compliance_rate rela not null
    )
    """

cursor.execute(sql)

sql = """create table if not exists person(
    person_id     INTEGER PRIMARY KEY AUTOINCREMENT,
    frame_id      INTEGER NOT NULL REFERENCES frame(frame_id),
    thobe_prob    REAL    NOT NULL,
    ghutra_prob   REAL    NOT NULL,
    igal_prob     REAL    NOT NULL,
    is_compliant  INTEGER NOT NULL,
    missing_items TEXT
    )
    """

cursor.execute(sql)






