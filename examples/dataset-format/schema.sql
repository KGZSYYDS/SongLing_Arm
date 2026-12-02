-- Same three tables as the desktop collector; one database per episode.
CREATE TABLE metadata (value TEXT NOT NULL);
CREATE TABLE samples (
    idx INTEGER PRIMARY KEY,
    timestamp REAL NOT NULL,
    value TEXT NOT NULL
);
CREATE TABLE images (
    camera TEXT NOT NULL,
    seq INTEGER NOT NULL,
    jpeg BLOB NOT NULL,
    PRIMARY KEY (camera, seq)
) WITHOUT ROWID;
