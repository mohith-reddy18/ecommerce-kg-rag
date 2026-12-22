"""Verification and JOIN-query test suite for the SQLite e-commerce database."""

import sqlite3
from pathlib import Path

from db.connection import DEFAULT_DB_PATH, get_connection

EXPECTED_TABLES = {
    "customers",
    "addresses",
    "categories",
    "products",
    "suppliers",
    "inventory",
    "orders",
    "order_items",
    "payments",
    "shipments",
    "reviews",
    "carts",
    "cart_items",
    "coupons",
    "order_coupons",
}


def verify_database(db_path: Path | str = DEFAULT_DB_PATH) -> None:
    """Run schema, foreign-key, row-count, and JOIN verification checks."""
    conn = get_connection(db_path)
    try:
        fk_enabled = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
        assert fk_enabled == 1, "Expected PRAGMA foreign_keys to be enabled (1)."
        print(f"PRAGMA foreign_keys: {fk_enabled} (ENABLED)")

        # 1 & 2. Verify exactly 15 tables exist and display table names.
        rows = conn.execute(
            """
            SELECT name
            FROM sqlite_master
            WHERE type = 'table' AND name NOT LIKE 'sqlite_%'
            ORDER BY name;
            """
        ).fetchall()
        table_names = [row["name"] for row in rows]

        print(f"\n[1 & 2] Found {len(table_names)} tables:")
        for idx, name in enumerate(table_names, start=1):
            print(f"  {idx:2d}. {name}")

        assert len(table_names) == 15, f"Expected 15 tables, found {len(table_names)}"
        assert set(table_names) == EXPECTED_TABLES, (
            f"Table mismatch. Missing: {EXPECTED_TABLES - set(table_names)}, "
            f"Unexpected: {set(table_names) - EXPECTED_TABLES}"
        )

        # 3. Inspect foreign key relationships on each table.
        print("\n[3] Foreign key relationships:")
        total_fks = 0
        for name in table_names:
            fks = conn.execute(f"PRAGMA foreign_key_list({name});").fetchall()
            for fk in fks:
                total_fks += 1
                print(
                    f"  - {name}.{fk['from']} -> {fk['table']}.{fk['to']} "
                    f"(ON DELETE {fk['on_delete']})"
                )
        assert total_fks > 0, "Expected foreign keys to be defined."
        print(f"Total foreign keys verified: {total_fks}")

        # 4. Verify every table contains sample records.
        print("\n[4] Row counts per table:")
        for name in table_names:
            count = conn.execute(f"SELECT COUNT(*) FROM {name};").fetchone()[0]
            print(f"  - {name}: {count} rows")
            assert count > 0, f"Table '{name}' is empty!"

        # 5. Run PRAGMA foreign_key_check.
        fk_violations = conn.execute("PRAGMA foreign_key_check;").fetchall()
        print(f"\n[5] PRAGMA foreign_key_check violations: {len(fk_violations)}")
        assert len(fk_violations) == 0, f"Foreign key violations found: {fk_violations}"

        # 6. Run multi-table JOIN queries.
        print("\n[6] Testing multi-table JOIN queries:")
        _run_join_queries(conn)

        print("\nALL DATABASE VERIFICATION CHECKS PASSED.")
    finally:
        conn.close()


def _run_join_queries(conn: sqlite3.Connection) -> None:
    """Execute representative multi-table JOIN queries and print results."""
    # Query A: Customer -> Orders -> Order Items -> Products -> Categories -> Suppliers
    print("\n  Query A: Order item breakdown with customer, category, and supplier")
    query_a = """
        SELECT
            o.order_id,
            c.first_name || ' ' || c.last_name AS customer_name,
            p.name AS product_name,
            cat.name AS category_name,
            s.company_name AS supplier_name,
            oi.quantity,
            oi.line_total
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN order_items oi ON o.order_id = oi.order_id
        JOIN products p ON oi.product_id = p.product_id
        JOIN categories cat ON p.category_id = cat.category_id
        JOIN suppliers s ON p.supplier_id = s.supplier_id
        ORDER BY o.order_id, oi.order_item_id;
    """
    rows_a = conn.execute(query_a).fetchall()
    assert len(rows_a) > 0
    for row in rows_a:
        print(
            f"    Order #{row['order_id']} | {row['customer_name']} | "
            f"{row['product_name']} ({row['category_name']}, {row['supplier_name']}) | "
            f"qty={row['quantity']} | ${row['line_total']:.2f}"
        )

    # Query B: Orders -> Order Coupons -> Coupons -> Payments -> Shipments -> Addresses
    print("\n  Query B: Orders with coupons, payment status, shipment carrier, and destination")
    query_b = """
        SELECT
            o.order_id,
            c.first_name || ' ' || c.last_name AS customer_name,
            cp.code AS coupon_code,
            oc.discount_applied,
            pay.payment_method,
            pay.payment_status,
            sh.carrier,
            sh.shipment_status,
            a.city || ', ' || a.state AS destination
        FROM orders o
        JOIN customers c ON o.customer_id = c.customer_id
        JOIN order_coupons oc ON o.order_id = oc.order_id
        JOIN coupons cp ON oc.coupon_id = cp.coupon_id
        JOIN payments pay ON o.order_id = pay.order_id
        LEFT JOIN shipments sh ON o.order_id = sh.order_id
        JOIN addresses a ON o.shipping_address_id = a.address_id
        ORDER BY o.order_id;
    """
    rows_b = conn.execute(query_b).fetchall()
    assert len(rows_b) > 0
    for row in rows_b:
        print(
            f"    Order #{row['order_id']} | {row['customer_name']} | "
            f"coupon={row['coupon_code']} (-${row['discount_applied']:.2f}) | "
            f"pay={row['payment_method']} ({row['payment_status']}) | "
            f"ship={row['carrier']} ({row['shipment_status']}) -> {row['destination']}"
        )

    # Query C: Active carts -> Cart Items -> Products -> Inventory
    print("\n  Query C: Customer shopping carts with live inventory availability")
    query_c = """
        SELECT
            c.first_name || ' ' || c.last_name AS customer_name,
            ca.status AS cart_status,
            p.name AS product_name,
            ci.quantity AS requested_qty,
            (inv.quantity_on_hand - inv.reserved_quantity) AS available_stock
        FROM carts ca
        JOIN customers c ON ca.customer_id = c.customer_id
        JOIN cart_items ci ON ca.cart_id = ci.cart_id
        JOIN products p ON ci.product_id = p.product_id
        JOIN inventory inv ON p.product_id = inv.product_id
        ORDER BY c.customer_id, ci.cart_item_id;
    """
    rows_c = conn.execute(query_c).fetchall()
    assert len(rows_c) > 0
    for row in rows_c:
        print(
            f"    {row['customer_name']} (cart: {row['cart_status']}) | "
            f"{row['product_name']} | qty={row['requested_qty']} | "
            f"available_stock={row['available_stock']}"
        )

    # Query D: Product reviews joined with products, categories, and customers
    print("\n  Query D: Product reviews with reviewer and category")
    query_d = """
        SELECT
            p.name AS product_name,
            cat.name AS category_name,
            c.first_name || ' ' || c.last_name AS reviewer,
            r.rating,
            r.title,
            r.is_verified_purchase
        FROM reviews r
        JOIN products p ON r.product_id = p.product_id
        JOIN categories cat ON p.category_id = cat.category_id
        JOIN customers c ON r.customer_id = c.customer_id
        ORDER BY r.rating DESC, r.review_id;
    """
    rows_d = conn.execute(query_d).fetchall()
    assert len(rows_d) > 0
    for row in rows_d:
        verified = "verified" if row["is_verified_purchase"] else "unverified"
        print(
            f"    {row['product_name']} [{row['category_name']}] | "
            f"{row['rating']}/5 '{row['title']}' by {row['reviewer']} ({verified})"
        )


if __name__ == "__main__":
    verify_database()

