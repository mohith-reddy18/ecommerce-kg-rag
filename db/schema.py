"""SQLite schema definition for the 15 e-commerce tables and indexes."""

import sqlite3

# Ordered so parent tables are created before child tables that reference them.
TABLE_CREATION_STATEMENTS: list[str] = [
    """
    CREATE TABLE IF NOT EXISTS customers (
        customer_id INTEGER PRIMARY KEY,
        first_name TEXT NOT NULL,
        last_name TEXT NOT NULL,
        email TEXT NOT NULL UNIQUE,
        phone TEXT,
        account_status TEXT NOT NULL DEFAULT 'active'
            CHECK (account_status IN ('active', 'inactive', 'suspended')),
        created_at TEXT NOT NULL DEFAULT (datetime('now'))
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS addresses (
        address_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL,
        address_type TEXT NOT NULL CHECK (address_type IN ('shipping', 'billing')),
        street_line1 TEXT NOT NULL,
        street_line2 TEXT,
        city TEXT NOT NULL,
        state TEXT NOT NULL,
        postal_code TEXT NOT NULL,
        country TEXT NOT NULL DEFAULT 'USA',
        is_default INTEGER NOT NULL DEFAULT 0 CHECK (is_default IN (0, 1)),
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS categories (
        category_id INTEGER PRIMARY KEY,
        name TEXT NOT NULL UNIQUE,
        description TEXT,
        parent_category_id INTEGER,
        FOREIGN KEY (parent_category_id) REFERENCES categories(category_id) ON DELETE SET NULL
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS suppliers (
        supplier_id INTEGER PRIMARY KEY,
        company_name TEXT NOT NULL UNIQUE,
        contact_name TEXT NOT NULL,
        contact_email TEXT NOT NULL UNIQUE,
        phone TEXT,
        country TEXT NOT NULL,
        rating REAL CHECK (rating >= 1.0 AND rating <= 5.0)
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS products (
        product_id INTEGER PRIMARY KEY,
        sku TEXT NOT NULL UNIQUE,
        name TEXT NOT NULL,
        description TEXT,
        category_id INTEGER NOT NULL,
        supplier_id INTEGER NOT NULL,
        price REAL NOT NULL CHECK (price > 0),
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        FOREIGN KEY (category_id) REFERENCES categories(category_id) ON DELETE RESTRICT,
        FOREIGN KEY (supplier_id) REFERENCES suppliers(supplier_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS inventory (
        inventory_id INTEGER PRIMARY KEY,
        product_id INTEGER NOT NULL UNIQUE,
        warehouse_location TEXT NOT NULL,
        quantity_on_hand INTEGER NOT NULL DEFAULT 0 CHECK (quantity_on_hand >= 0),
        reserved_quantity INTEGER NOT NULL DEFAULT 0 CHECK (reserved_quantity >= 0),
        reorder_level INTEGER NOT NULL DEFAULT 10 CHECK (reorder_level >= 0),
        last_restocked_at TEXT,
        CHECK (reserved_quantity <= quantity_on_hand),
        FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS orders (
        order_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL,
        shipping_address_id INTEGER NOT NULL,
        billing_address_id INTEGER NOT NULL,
        order_date TEXT NOT NULL DEFAULT (datetime('now')),
        status TEXT NOT NULL DEFAULT 'pending'
            CHECK (status IN ('pending', 'confirmed', 'shipped', 'delivered', 'cancelled', 'refunded')),
        subtotal_amount REAL NOT NULL CHECK (subtotal_amount >= 0),
        discount_amount REAL NOT NULL DEFAULT 0 CHECK (discount_amount >= 0),
        shipping_cost REAL NOT NULL DEFAULT 0 CHECK (shipping_cost >= 0),
        total_amount REAL NOT NULL CHECK (total_amount >= 0),
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE RESTRICT,
        FOREIGN KEY (shipping_address_id) REFERENCES addresses(address_id) ON DELETE RESTRICT,
        FOREIGN KEY (billing_address_id) REFERENCES addresses(address_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS order_items (
        order_item_id INTEGER PRIMARY KEY,
        order_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        quantity INTEGER NOT NULL CHECK (quantity > 0),
        unit_price REAL NOT NULL CHECK (unit_price > 0),
        line_total REAL NOT NULL CHECK (line_total > 0),
        UNIQUE (order_id, product_id),
        FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE,
        FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS payments (
        payment_id INTEGER PRIMARY KEY,
        order_id INTEGER NOT NULL,
        payment_method TEXT NOT NULL
            CHECK (payment_method IN ('credit_card', 'debit_card', 'upi', 'paypal', 'net_banking')),
        payment_status TEXT NOT NULL
            CHECK (payment_status IN ('pending', 'completed', 'failed', 'refunded')),
        amount REAL NOT NULL CHECK (amount >= 0),
        transaction_reference TEXT NOT NULL UNIQUE,
        paid_at TEXT,
        FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS shipments (
        shipment_id INTEGER PRIMARY KEY,
        order_id INTEGER NOT NULL,
        shipping_address_id INTEGER NOT NULL,
        carrier TEXT NOT NULL,
        tracking_number TEXT NOT NULL UNIQUE,
        shipment_status TEXT NOT NULL
            CHECK (shipment_status IN ('preparing', 'in_transit', 'out_for_delivery', 'delivered', 'returned')),
        shipped_at TEXT,
        delivered_at TEXT,
        FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE,
        FOREIGN KEY (shipping_address_id) REFERENCES addresses(address_id) ON DELETE RESTRICT
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS reviews (
        review_id INTEGER PRIMARY KEY,
        product_id INTEGER NOT NULL,
        customer_id INTEGER NOT NULL,
        rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
        title TEXT NOT NULL,
        comment TEXT,
        is_verified_purchase INTEGER NOT NULL DEFAULT 0 CHECK (is_verified_purchase IN (0, 1)),
        created_at TEXT NOT NULL DEFAULT (datetime('now')),
        UNIQUE (product_id, customer_id),
        FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE,
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS carts (
        cart_id INTEGER PRIMARY KEY,
        customer_id INTEGER NOT NULL UNIQUE,
        status TEXT NOT NULL DEFAULT 'active'
            CHECK (status IN ('active', 'abandoned', 'converted')),
        updated_at TEXT NOT NULL DEFAULT (datetime('now')),
        FOREIGN KEY (customer_id) REFERENCES customers(customer_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS cart_items (
        cart_item_id INTEGER PRIMARY KEY,
        cart_id INTEGER NOT NULL,
        product_id INTEGER NOT NULL,
        quantity INTEGER NOT NULL CHECK (quantity > 0),
        added_at TEXT NOT NULL DEFAULT (datetime('now')),
        UNIQUE (cart_id, product_id),
        FOREIGN KEY (cart_id) REFERENCES carts(cart_id) ON DELETE CASCADE,
        FOREIGN KEY (product_id) REFERENCES products(product_id) ON DELETE CASCADE
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS coupons (
        coupon_id INTEGER PRIMARY KEY,
        code TEXT NOT NULL UNIQUE,
        description TEXT,
        discount_type TEXT NOT NULL CHECK (discount_type IN ('percentage', 'fixed')),
        discount_value REAL NOT NULL CHECK (discount_value > 0),
        min_order_amount REAL NOT NULL DEFAULT 0 CHECK (min_order_amount >= 0),
        valid_from TEXT NOT NULL,
        valid_until TEXT NOT NULL,
        is_active INTEGER NOT NULL DEFAULT 1 CHECK (is_active IN (0, 1))
    );
    """,
    """
    CREATE TABLE IF NOT EXISTS order_coupons (
        order_coupon_id INTEGER PRIMARY KEY,
        order_id INTEGER NOT NULL,
        coupon_id INTEGER NOT NULL,
        discount_applied REAL NOT NULL CHECK (discount_applied >= 0),
        UNIQUE (order_id, coupon_id),
        FOREIGN KEY (order_id) REFERENCES orders(order_id) ON DELETE CASCADE,
        FOREIGN KEY (coupon_id) REFERENCES coupons(coupon_id) ON DELETE RESTRICT
    );
    """,
]

INDEX_CREATION_STATEMENTS: list[str] = [
    "CREATE INDEX IF NOT EXISTS idx_addresses_customer_id ON addresses(customer_id);",
    "CREATE INDEX IF NOT EXISTS idx_categories_parent_id ON categories(parent_category_id);",
    "CREATE INDEX IF NOT EXISTS idx_products_category_id ON products(category_id);",
    "CREATE INDEX IF NOT EXISTS idx_products_supplier_id ON products(supplier_id);",
    "CREATE INDEX IF NOT EXISTS idx_orders_customer_id ON orders(customer_id);",
    "CREATE INDEX IF NOT EXISTS idx_orders_status ON orders(status);",
    "CREATE INDEX IF NOT EXISTS idx_order_items_order_id ON order_items(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_order_items_product_id ON order_items(product_id);",
    "CREATE INDEX IF NOT EXISTS idx_payments_order_id ON payments(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_shipments_order_id ON shipments(order_id);",
    "CREATE INDEX IF NOT EXISTS idx_reviews_product_id ON reviews(product_id);",
    "CREATE INDEX IF NOT EXISTS idx_reviews_customer_id ON reviews(customer_id);",
    "CREATE INDEX IF NOT EXISTS idx_cart_items_cart_id ON cart_items(cart_id);",
    "CREATE INDEX IF NOT EXISTS idx_order_coupons_order_id ON order_coupons(order_id);",
]

# Reverse dependency order for clean table resets.
DROP_ORDER: list[str] = [
    "order_coupons",
    "coupons",
    "cart_items",
    "carts",
    "reviews",
    "shipments",
    "payments",
    "order_items",
    "orders",
    "inventory",
    "products",
    "suppliers",
    "categories",
    "addresses",
    "customers",
]


def drop_all_tables(conn: sqlite3.Connection) -> None:
    """Drop all 15 e-commerce tables in child-to-parent order."""
    with conn:
        for table_name in DROP_ORDER:
            conn.execute(f"DROP TABLE IF EXISTS {table_name};")


def create_tables(conn: sqlite3.Connection) -> None:
    """Create all 15 e-commerce tables and their supporting indexes."""
    with conn:
        for ddl in TABLE_CREATION_STATEMENTS:
            conn.execute(ddl)
        for index_sql in INDEX_CREATION_STATEMENTS:
            conn.execute(index_sql)

