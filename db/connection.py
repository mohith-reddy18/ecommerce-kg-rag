"""SQLite database connection helpers."""

import sqlite3
from pathlib import Path

# Store the SQLite database inside a dedicated data/ folder in the project root.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_DB_PATH = PROJECT_ROOT / "data" / "ecommerce.db"


def get_connection(db_path: Path | str = DEFAULT_DB_PATH) -> sqlite3.Connection:
    """Create and return a SQLite connection with foreign key enforcement enabled.

    Args:
        db_path: Path to the SQLite database file. Defaults to ``data/ecommerce.db``.

    Returns:
        An open ``sqlite3.Connection`` configured with ``sqlite3.Row`` row_factory
        and ``PRAGMA foreign_keys = ON``.
    """
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)

    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    # SQLite disables foreign key checks per connection by default; enable it explicitly.
    conn.execute("PRAGMA foreign_keys = ON;")
    return conn

