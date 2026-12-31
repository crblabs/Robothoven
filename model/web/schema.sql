-- session: new at each visit. device: kept on the visitor's device, NULL without their agreement (and before 31 December 2026, 10:20 Paris time).
-- One row per vote. notes: [onset, duration (both in 10 ms steps), pitch, velocity]. owner: 1 for the votes of the site's owner.
CREATE TABLE IF NOT EXISTS votes (id TEXT PRIMARY KEY, vote INTEGER NOT NULL, owner INTEGER NOT NULL, model TEXT NOT NULL, composer INTEGER NOT NULL, seed INTEGER NOT NULL, temperature REAL NOT NULL, notes TEXT NOT NULL, created TEXT NOT NULL, session TEXT, device TEXT);
