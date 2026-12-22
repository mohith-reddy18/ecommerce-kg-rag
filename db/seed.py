"""Realistic sample data seeder for all 15 e-commerce tables."""

import sqlite3


def seed_database(conn: sqlite3.Connection) -> dict[str, int]:
    """Populate every e-commerce table with consistent, realistic sample records.

    Records are inserted in parent-to-child order so every foreign key reference
    points to an existing row.

    Args:
        conn: An open SQLite connection with the schema already created.

    Returns:
        A mapping of table name to the number of rows inserted.
    """
    counts: dict[str, int] = {}

    with conn:
        # 1. Customers
        customers = [
            (1, "Priya", "Sharma", "priya.sharma@example.com", "+1-555-0101", "active", "2026-01-10 09:15:00"),
            (2, "Liam", "O'Connor", "liam.oconnor@example.com", "+1-555-0102", "active", "2026-01-14 14:22:00"),
            (3, "Sofia", "Martinez", "sofia.martinez@example.com", "+1-555-0103", "active", "2026-01-20 11:05:00"),
            (4, "Aarav", "Patel", "aarav.patel@example.com", "+1-555-0104", "active", "2026-02-02 16:40:00"),
            (5, "Noah", "Kim", "noah.kim@example.com", "+1-555-0105", "active", "2026-02-11 08:50:00"),
            (6, "Elena", "Rostova", "elena.rostova@example.com", "+1-555-0106", "inactive", "2026-02-18 19:10:00"),
        ]
        conn.executemany(
            """
            INSERT INTO customers (customer_id, first_name, last_name, email, phone, account_status, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            customers,
        )
        counts["customers"] = len(customers)

        # 2. Addresses
        addresses = [
            (1, 1, "shipping", "420 Oakwood Ave", "Apt 4B", "Austin", "TX", "78701", "USA", 1),
            (2, 1, "billing", "420 Oakwood Ave", "Apt 4B", "Austin", "TX", "78701", "USA", 1),
            (3, 2, "shipping", "89 Harbor St", None, "Seattle", "WA", "98101", "USA", 1),
            (4, 2, "billing", "1200 Pine St", "Suite 300", "Seattle", "WA", "98101", "USA", 0),
            (5, 3, "shipping", "755 Maple Blvd", None, "Denver", "CO", "80202", "USA", 1),
            (6, 4, "shipping", "310 Cedar Ln", "Unit 12", "Chicago", "IL", "60601", "USA", 1),
            (7, 5, "shipping", "902 Sunset Dr", None, "San Diego", "CA", "92101", "USA", 1),
            (8, 6, "billing", "18 Birch Rd", None, "Boston", "MA", "02108", "USA", 1),
        ]
        conn.executemany(
            """
            INSERT INTO addresses (
                address_id, customer_id, address_type, street_line1, street_line2,
                city, state, postal_code, country, is_default
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            addresses,
        )
        counts["addresses"] = len(addresses)

        # 3. Categories (with parent -> child hierarchy)
        categories = [
            (1, "Electronics", "Consumer electronics, computers, and audio devices", None),
            (2, "Audio", "Headphones, earbuds, and portable speakers", 1),
            (3, "Computers & Accessories", "Laptops, keyboards, mice, and USB hubs", 1),
            (4, "Home & Kitchen", "Smart appliances and everyday kitchen gear", None),
            (5, "Fitness & Outdoors", "Wearables, hydration, and active lifestyle gear", None),
        ]
        conn.executemany(
            """
            INSERT INTO categories (category_id, name, description, parent_category_id)
            VALUES (?, ?, ?, ?);
            """,
            categories,
        )
        counts["categories"] = len(categories)

        # 4. Suppliers
        suppliers = [
            (1, "SoundWave Acoustics Inc.", "Maya Lin", "orders@soundwave-acoustics.example.com", "+1-800-555-2001", "USA", 4.8),
            (2, "Apex Compute Hardware", "David Vance", "supply@apexcompute.example.com", "+1-800-555-2002", "Taiwan", 4.7),
            (3, "Nordic Home Essentials", "Soren Lindqvist", "b2b@nordichome.example.com", "+46-8-555-2003", "Sweden", 4.6),
            (4, "TrailPeak Gear Co.", "Hannah Brooks", "wholesale@trailpeak.example.com", "+1-800-555-2004", "Canada", 4.5),
        ]
        conn.executemany(
            """
            INSERT INTO suppliers (supplier_id, company_name, contact_name, contact_email, phone, country, rating)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            suppliers,
        )
        counts["suppliers"] = len(suppliers)

        # 5. Products
        products = [
            (1, "SKU-AUD-001", "AeroBass ANC Headphones", "Wireless over-ear headphones with active noise cancellation and 35-hour battery.", 2, 1, 149.99, 1, "2026-01-05 10:00:00"),
            (2, "SKU-CMP-001", "ApexBook 14 Ultrabook", "14-inch lightweight laptop with 16GB RAM and 512GB NVMe SSD.", 3, 2, 899.00, 1, "2026-01-06 10:00:00"),
            (3, "SKU-CMP-002", "TactilePro Mechanical Keyboard", "Hot-swappable wireless mechanical keyboard with aluminum frame.", 3, 2, 129.00, 1, "2026-01-07 10:00:00"),
            (4, "SKU-CMP-003", "PrecisionFlow Wireless Mouse", "Ergonomic rechargeable mouse with multi-device Bluetooth support.", 3, 2, 39.99, 1, "2026-01-08 10:00:00"),
            (5, "SKU-HOM-001", "BrewMaster Pour-Over Kettle", "Temperature-controlled electric gooseneck kettle in matte black.", 4, 3, 64.50, 1, "2026-01-09 10:00:00"),
            (6, "SKU-HOM-002", "AirPure Compact Desk Purifier", "HEPA-13 air purifier ideal for bedrooms and home offices.", 4, 3, 45.00, 1, "2026-01-10 10:00:00"),
            (7, "SKU-FIT-001", "TrailPeak Insulated Bottle 1L", "Double-wall vacuum stainless steel bottle keeping drinks cold 24h.", 5, 4, 29.99, 1, "2026-01-11 10:00:00"),
            (8, "SKU-AUD-002", "PulseMini Waterproof Speaker", "IPX7 portable Bluetooth speaker with 12-hour playtime.", 2, 1, 54.00, 1, "2026-01-12 10:00:00"),
            (9, "SKU-FIT-002", "StrideSync GPS Fitness Watch", "AMOLED multisport smartwatch with heart-rate and sleep tracking.", 5, 4, 199.99, 1, "2026-01-13 10:00:00"),
            (10, "SKU-CMP-004", "USB-C 7-in-1 Travel Hub", "Aluminum USB-C hub with 4K HDMI, SD card reader, and 100W PD.", 3, 2, 24.99, 1, "2026-01-14 10:00:00"),
        ]
        conn.executemany(
            """
            INSERT INTO products (product_id, sku, name, description, category_id, supplier_id, price, is_active, created_at)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            products,
        )
        counts["products"] = len(products)

        # 6. Inventory (1-to-1 with products)
        inventory = [
            (1, 1, "WH-WEST-A1", 85, 3, 15, "2026-02-20 08:00:00"),
            (2, 2, "WH-WEST-B2", 24, 2, 5, "2026-02-15 09:30:00"),
            (3, 3, "WH-EAST-A3", 60, 1, 10, "2026-02-18 11:00:00"),
            (4, 4, "WH-EAST-A4", 140, 4, 20, "2026-02-22 14:15:00"),
            (5, 5, "WH-CENTRAL-C1", 52, 0, 10, "2026-02-10 10:45:00"),
            (6, 6, "WH-CENTRAL-C2", 38, 1, 10, "2026-02-12 13:20:00"),
            (7, 7, "WH-WEST-D1", 210, 2, 30, "2026-02-25 07:50:00"),
            (8, 8, "WH-WEST-A2", 74, 1, 15, "2026-02-19 16:00:00"),
            (9, 9, "WH-EAST-D2", 33, 2, 8, "2026-02-21 12:10:00"),
            (10, 10, "WH-EAST-A5", 165, 3, 25, "2026-02-24 15:30:00"),
        ]
        conn.executemany(
            """
            INSERT INTO inventory (
                inventory_id, product_id, warehouse_location, quantity_on_hand,
                reserved_quantity, reorder_level, last_restocked_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            inventory,
        )
        counts["inventory"] = len(inventory)

        # 7. Orders
        orders = [
            (1, 1, 1, 2, "2026-02-01 10:30:00", "delivered", 229.97, 23.00, 0.00, 206.97),
            (2, 2, 3, 4, "2026-02-05 15:45:00", "delivered", 899.00, 50.00, 15.00, 864.00),
            (3, 3, 5, 5, "2026-02-10 09:20:00", "shipped", 124.48, 0.00, 8.99, 133.47),
            (4, 4, 6, 6, "2026-02-14 18:05:00", "confirmed", 174.00, 20.00, 9.99, 163.99),
            (5, 1, 1, 2, "2026-02-20 12:10:00", "pending", 54.00, 0.00, 5.99, 59.99),
            (6, 5, 7, 7, "2026-02-22 17:30:00", "shipped", 224.98, 33.75, 0.00, 191.23),
        ]
        conn.executemany(
            """
            INSERT INTO orders (
                order_id, customer_id, shipping_address_id, billing_address_id,
                order_date, status, subtotal_amount, discount_amount, shipping_cost, total_amount
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            orders,
        )
        counts["orders"] = len(orders)

        # 8. Order Items
        order_items = [
            (1, 1, 1, 1, 149.99, 149.99),
            (2, 1, 4, 2, 39.99, 79.98),
            (3, 2, 2, 1, 899.00, 899.00),
            (4, 3, 5, 1, 64.50, 64.50),
            (5, 3, 7, 2, 29.99, 59.98),
            (6, 4, 3, 1, 129.00, 129.00),
            (7, 4, 6, 1, 45.00, 45.00),
            (8, 5, 8, 1, 54.00, 54.00),
            (9, 6, 9, 1, 199.99, 199.99),
            (10, 6, 10, 1, 24.99, 24.99),
        ]
        conn.executemany(
            """
            INSERT INTO order_items (order_item_id, order_id, product_id, quantity, unit_price, line_total)
            VALUES (?, ?, ?, ?, ?, ?);
            """,
            order_items,
        )
        counts["order_items"] = len(order_items)

        # 9. Payments
        payments = [
            (1, 1, "credit_card", "completed", 206.97, "TXN-20260201-0001", "2026-02-01 10:31:00"),
            (2, 2, "paypal", "completed", 864.00, "TXN-20260205-0002", "2026-02-05 15:46:00"),
            (3, 3, "debit_card", "completed", 133.47, "TXN-20260210-0003", "2026-02-10 09:21:00"),
            (4, 4, "upi", "completed", 163.99, "TXN-20260214-0004", "2026-02-14 18:06:00"),
            (5, 5, "credit_card", "pending", 59.99, "TXN-20260220-0005", None),
            (6, 6, "net_banking", "completed", 191.23, "TXN-20260222-0006", "2026-02-22 17:32:00"),
        ]
        conn.executemany(
            """
            INSERT INTO payments (
                payment_id, order_id, payment_method, payment_status,
                amount, transaction_reference, paid_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            payments,
        )
        counts["payments"] = len(payments)

        # 10. Shipments
        shipments = [
            (1, 1, 1, "UPS", "1Z999AA10123456784", "delivered", "2026-02-02 08:00:00", "2026-02-04 14:20:00"),
            (2, 2, 3, "FedEx", "774981234567", "delivered", "2026-02-06 09:15:00", "2026-02-08 11:45:00"),
            (3, 3, 5, "USPS", "9400111899223344556677", "in_transit", "2026-02-11 10:30:00", None),
            (4, 4, 6, "DHL", "JD0146000039485712", "preparing", None, None),
            (5, 6, 7, "FedEx", "774989988776", "out_for_delivery", "2026-02-23 07:45:00", None),
        ]
        conn.executemany(
            """
            INSERT INTO shipments (
                shipment_id, order_id, shipping_address_id, carrier,
                tracking_number, shipment_status, shipped_at, delivered_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            shipments,
        )
        counts["shipments"] = len(shipments)

        # 11. Reviews
        reviews = [
            (1, 1, 1, 5, "Crystal clear ANC", "Blocks out office noise effortlessly and stays comfortable for hours.", 1, "2026-02-06 11:00:00"),
            (2, 4, 1, 4, "Great everyday mouse", "Smooth tracking and easy switching between laptop and tablet.", 1, "2026-02-07 09:30:00"),
            (3, 2, 2, 5, "Fast and super light", "Battery easily lasts a full workday and build quality feels solid.", 1, "2026-02-11 16:20:00"),
            (4, 5, 3, 5, "Precision pour-over", "Heats quickly and holds the exact brewing temperature.", 1, "2026-02-15 10:15:00"),
            (5, 3, 4, 4, "Tactile and sturdy", "Love the key feel; slightly heavier than expected for travel.", 1, "2026-02-19 13:45:00"),
            (6, 9, 5, 5, "Accurate GPS tracking", "Locks onto satellites fast during morning runs.", 0, "2026-02-24 08:10:00"),
        ]
        conn.executemany(
            """
            INSERT INTO reviews (
                review_id, product_id, customer_id, rating, title, comment, is_verified_purchase, created_at
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?);
            """,
            reviews,
        )
        counts["reviews"] = len(reviews)

        # 12. Carts
        carts = [
            (1, 1, "active", "2026-02-25 10:00:00"),
            (2, 2, "converted", "2026-02-05 15:45:00"),
            (3, 3, "active", "2026-02-24 18:20:00"),
            (4, 4, "abandoned", "2026-02-12 21:05:00"),
            (5, 5, "active", "2026-02-26 09:10:00"),
        ]
        conn.executemany(
            """
            INSERT INTO carts (cart_id, customer_id, status, updated_at)
            VALUES (?, ?, ?, ?);
            """,
            carts,
        )
        counts["carts"] = len(carts)

        # 13. Cart Items
        cart_items = [
            (1, 1, 3, 1, "2026-02-25 09:55:00"),
            (2, 1, 10, 2, "2026-02-25 10:00:00"),
            (3, 3, 6, 1, "2026-02-24 18:20:00"),
            (4, 4, 2, 1, "2026-02-12 21:00:00"),
            (5, 5, 1, 1, "2026-02-26 09:05:00"),
            (6, 5, 7, 1, "2026-02-26 09:10:00"),
        ]
        conn.executemany(
            """
            INSERT INTO cart_items (cart_item_id, cart_id, product_id, quantity, added_at)
            VALUES (?, ?, ?, ?, ?);
            """,
            cart_items,
        )
        counts["cart_items"] = len(cart_items)

        # 14. Coupons
        coupons = [
            (1, "WELCOME10", "10% off on orders above $100", "percentage", 10.0, 100.0, "2026-01-01", "2026-12-31", 1),
            (2, "TECH50", "$50 off laptops and electronics above $500", "fixed", 50.0, 500.0, "2026-01-15", "2026-06-30", 1),
            (3, "SAVE20", "$20 flat discount on orders above $150", "fixed", 20.0, 150.0, "2026-02-01", "2026-04-30", 1),
            (4, "LOYAL15", "15% off for returning shoppers above $200", "percentage", 15.0, 200.0, "2026-02-01", "2026-12-31", 1),
        ]
        conn.executemany(
            """
            INSERT INTO coupons (
                coupon_id, code, description, discount_type, discount_value,
                min_order_amount, valid_from, valid_until, is_active
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            coupons,
        )
        counts["coupons"] = len(coupons)

        # 15. Order Coupons
        order_coupons = [
            (1, 1, 1, 23.00),
            (2, 2, 2, 50.00),
            (3, 4, 3, 20.00),
            (4, 6, 4, 33.75),
        ]
        conn.executemany(
            """
            INSERT INTO order_coupons (order_coupon_id, order_id, coupon_id, discount_applied)
            VALUES (?, ?, ?, ?);
            """,
            order_coupons,
        )
        counts["order_coupons"] = len(order_coupons)

    return counts

