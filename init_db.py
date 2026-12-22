"""Initialize and populate the SQLite e-commerce database."""

from pathlib import Path

from db.connection import DEFAULT_DB_PATH, get_connection
from db.schema import create_tables, drop_all_tables
from db.seed import seed_database


def initialize_database(db_path: Path | str = DEFAULT_DB_PATH, reset: bool = True) -> dict[str, int]:
    """Create the e-commerce schema and insert sample records.

    Args:
        db_path: Target SQLite file path.
        reset: When True, existing tables are dropped first so the script can be
            re-run cleanly without duplicate-key errors.

    Returns:
        Dictionary mapping each table name to the number of inserted rows.
    """
    conn = get_connection(db_path)
    try:
        if reset:
            drop_all_tables(conn)
        create_tables(conn)
        row_counts = seed_database(conn)
        return row_counts
    finally:
        conn.close()


if __name__ == "__main__":
    counts = initialize_database()
    print(f"Database initialized at: {DEFAULT_DB_PATH}")
    print(f"Tables populated ({len(counts)}):")
    for table_name, count in counts.items():
        print(f"  - {table_name}: {count} rows")

