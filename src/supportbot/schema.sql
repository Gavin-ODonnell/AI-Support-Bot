CREATE TABLE IF NOT EXISTS customers (
    id INTEGER PRIMARY KEY,
    name TEXT NOT NULL,
    email TEXT NOT NULL UNIQUE,
    phone TEXT,
    street TEXT,
    city TEXT,
    state TEXT
);

CREATE TABLE IF NOT EXISTS orders (
    order_number TEXT PRIMARY KEY,
    customer_id INTEGER NOT NULL REFERENCES customers(id),
    status TEXT NOT NULL,
    placed_at TEXT NOT NULL,
    shipped_at TEXT,
    delivered_at TEXT,
    carrier TEXT,
    tracking TEXT,
    total_cents INTEGER NOT NULL,
    delivery_notes TEXT
);

CREATE TABLE IF NOT EXISTS order_items (
    order_number TEXT NOT NULL REFERENCES orders(order_number),
    sku TEXT NOT NULL,
    name TEXT NOT NULL,
    qty INTEGER NOT NULL,
    price_cents INTEGER NOT NULL
);

CREATE TABLE IF NOT EXISTS sessions (
    id TEXT PRIMARY KEY,
    canary TEXT NOT NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    created_at TEXT NOT NULL
);

-- No foreign key on order_number: reseeding orders must not disturb session state.
CREATE TABLE IF NOT EXISTS verified_orders (
    session_id TEXT NOT NULL REFERENCES sessions(id),
    order_number TEXT NOT NULL,
    PRIMARY KEY (session_id, order_number)
);

CREATE TABLE IF NOT EXISTS verification_attempts (
    id INTEGER PRIMARY KEY,
    session_id TEXT NOT NULL REFERENCES sessions(id),
    order_number TEXT NOT NULL,
    -- normalized (stripped, casefolded) attempted email; only used for the per-email limit
    email TEXT NOT NULL,
    success INTEGER NOT NULL,
    at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS help_chunks (
    id INTEGER PRIMARY KEY,
    article_id TEXT NOT NULL,
    title TEXT NOT NULL,
    text TEXT NOT NULL,
    embedding BLOB
);

CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY,
    session_id TEXT,
    stage TEXT NOT NULL,
    action TEXT NOT NULL,
    reason TEXT,
    score REAL,
    latency_ms REAL,
    at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_orders_customer ON orders(customer_id);
CREATE INDEX IF NOT EXISTS idx_order_items_order ON order_items(order_number);
CREATE INDEX IF NOT EXISTS idx_messages_session ON messages(session_id);
CREATE INDEX IF NOT EXISTS idx_attempts_session ON verification_attempts(session_id, at);
CREATE INDEX IF NOT EXISTS idx_attempts_order ON verification_attempts(order_number, at);
CREATE INDEX IF NOT EXISTS idx_attempts_email ON verification_attempts(email, at);
