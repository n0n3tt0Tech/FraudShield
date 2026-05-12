-- SQLite: rows are unordered unless you ORDER BY. For one user by time (oldest first):
SELECT * FROM transactions
WHERE user_id = 'U1'
ORDER BY (timestamp IS NULL OR trim(COALESCE(timestamp, '')) = ''),
         datetime(timestamp) ASC,
         id ASC;

-- Newest first for the same user:
SELECT * FROM transactions
WHERE user_id = 'U1'
ORDER BY (timestamp IS NULL OR trim(COALESCE(timestamp, '')) = ''),
         datetime(timestamp) DESC,
         id DESC;
