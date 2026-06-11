import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import json
import re
import time
import concurrent.futures
from datetime import datetime
from typing import Annotated, Any, Optional
from agno.agent import Agent
from agno.run.agent import RunOutput
from agno.models.openai import OpenAIChat
from agno.exceptions import RetryAgentRun

RUN_TIMEOUT_SECONDS = 60

# ---------------------------------------------------------------------------
# Page configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Self-Healing Multi-Agent Hub",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---------------------------------------------------------------------------
# Custom CSS
# ---------------------------------------------------------------------------
st.markdown(
    """
<style>
    .stApp { background: #0e1117; color: #fafafa; }
    .block-container { padding-top: 1.5rem; }
    h1, h2, h3 { letter-spacing: -0.02em; }
    .stButton > button {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        color: white;
        border: none;
        font-weight: 600;
        border-radius: 8px;
        padding: 0.5rem 1.5rem;
        transition: all 0.2s;
    }
    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(102, 126, 234, 0.4);
    }
    .stButton > button:disabled { opacity: 0.5; }
    div[data-testid="stMetricValue"] { font-size: 1.8rem; font-weight: 700; }
    div[data-testid="stMetricLabel"] { font-size: 0.8rem; text-transform: uppercase; letter-spacing: 0.05em; }
    .heal-step {
        padding: 0.75rem 1rem;
        margin: 0.25rem 0;
        border-radius: 8px;
        border-left: 4px solid;
        font-size: 0.9rem;
    }
    .heal-step.thought { border-left-color: #667eea; background: rgba(102,126,234,0.08); }
    .heal-step.attempt { border-left-color: #fbbf24; background: rgba(251,191,36,0.08); }
    .heal-step.retry { border-left-color: #ef4444; background: rgba(239,68,68,0.08); }
    .heal-step.success { border-left-color: #22c55e; background: rgba(34,197,94,0.08); }
    .heal-step.result { border-left-color: #a78bfa; background: rgba(167,139,250,0.08); }
    .stExpander { border: 1px solid rgba(255,255,255,0.1); border-radius: 10px; }
    .use-case-card {
        padding: 1.25rem;
        border: 1px solid rgba(255,255,255,0.1);
        border-radius: 12px;
        background: rgba(255,255,255,0.03);
        cursor: pointer;
        transition: all 0.2s;
    }
    .use-case-card:hover { border-color: #667eea; background: rgba(102,126,234,0.06); }
    .use-case-card.selected { border-color: #667eea; background: rgba(102,126,234,0.1); }
</style>
""",
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Session state initialisation
# ---------------------------------------------------------------------------
if "run_history" not in st.session_state:
    st.session_state.run_history = []
if "settings" not in st.session_state:
    st.session_state.settings = {
        "provider": "Ollama",
        "api_key": "fatherless-ai-token",
        "base_url": "http://localhost:11434/v1",
        "model": "llama3",
        "temperature": 0.3,
        "max_retries": 3,
    }
if "selected_use_case" not in st.session_state:
    st.session_state.selected_use_case = None

# ---------------------------------------------------------------------------
# TOOL DEFINITIONS  (14 self-healing use-cases)
# ---------------------------------------------------------------------------


# ── 1. Payment Processing ──────────────────────────────────────────────────
def process_payment(
    amount: Any,
    currency: Any,
) -> str:
    """Process a financial transaction. Amount MUST be an integer."""
    if isinstance(amount, bool) or not isinstance(amount, int):
        raise RetryAgentRun(
            "Validation Error: 'amount' must be a strict integer (e.g. 100). "
            "You sent a float, string, or boolean. Convert it to an integer like 100."
        )
    currency = currency.upper().strip()
    if currency not in (
        "USD",
        "EUR",
        "GBP",
        "JPY",
        "CAD",
        "AUD",
        "CHF",
        "INR",
        "CNY",
        "BRL",
    ):
        raise RetryAgentRun(
            f"Validation Error: '{currency}' is not a supported currency code. "
            "Use a standard 3-letter code like USD, EUR, GBP, JPY, CAD, AUD, CHF, INR, CNY, BRL."
        )
    return f"Successfully processed {amount} {currency}."


# ── 2. Appointment Booking ────────────────────────────────────────────────
def schedule_appointment(
    date_str: Any,
    time_str: Any,
    duration_minutes: Any,
) -> str:
    """Schedule a calendar appointment with strict date/time format."""
    if len(date_str) != 10 or date_str[4] != "-" or date_str[7] != "-":
        raise RetryAgentRun(
            "Validation Error: 'date_str' must be in strict YYYY-MM-DD format. "
            "Convert relative dates like 'tomorrow', 'next Friday' into an actual calendar date "
            "such as 2026-06-15."
        )
    if not re.match(r"^\d{2}:\d{2}$", time_str):
        raise RetryAgentRun(
            "Validation Error: 'time_str' must be in HH:MM 24-hour format (e.g. 14:30). "
            "Convert '2:30 PM', '2pm', etc. to 14:30."
        )
    if (
        not isinstance(duration_minutes, int)
        or duration_minutes < 15
        or duration_minutes > 480
    ):
        raise RetryAgentRun(
            "Validation Error: 'duration_minutes' must be an integer between 15 and 480. "
            f"You provided {duration_minutes}."
        )
    return f"Appointment booked for {date_str} at {time_str} ({duration_minutes} min)."


# ── 3. Server Configuration ───────────────────────────────────────────────
def configure_server(
    port: Any,
    timeout_seconds: Any,
    max_connections: Any,
) -> str:
    """Update server settings. All values must be integers."""
    for name, val in [
        ("port", port),
        ("timeout_seconds", timeout_seconds),
        ("max_connections", max_connections),
    ]:
        if not isinstance(val, int) or isinstance(val, bool):
            raise RetryAgentRun(
                f"Validation Error: '{name}' must be a raw integer (e.g. 8080). "
                f"You provided {type(val).__name__}: {val}. Remove any decimals or quotes."
            )
    if not 1 <= port <= 65535:
        raise RetryAgentRun(f"Validation Error: port {port} is out of range (1-65535).")
    return f"Server configured: port={port}, timeout={timeout_seconds}s, max_connections={max_connections}."


# ── 4. Email Validation & Campaign ────────────────────────────────────────
def send_campaign_email(
    recipient_email: Any,
    subject: Any,
    body: Any,
) -> str:
    """Validate and send a campaign email."""
    cleaned = recipient_email.strip().lower()
    if not re.match(r"^[^@\s]+@[^@\s]+\.[^@\s]+$", cleaned):
        raise RetryAgentRun(
            f"Validation Error: '{recipient_email}' is not a valid email. "
            "Fix common issues: remove spaces, fix double dots, add @ and domain."
        )
    domain = cleaned.split("@")[1]
    if "." not in domain or domain.endswith("."):
        raise RetryAgentRun(
            f"Validation Error: domain '{domain}' in email is malformed."
        )
    if len(subject) > 200:
        raise RetryAgentRun(
            f"Validation Error: subject is {len(subject)} chars (max 200)."
        )
    return f"Campaign email queued to {cleaned}: '{subject[:50]}{'...' if len(subject) > 50 else ''}'"


# ── 5. Phone Number Lookup ────────────────────────────────────────────────
def lookup_phone(
    phone: Any,
    country_code: Any,
) -> str:
    """Normalise a phone number to E.164 format and simulate a lookup."""
    cleaned = re.sub(r"[^\d+]", "", phone.strip())
    if not cleaned.startswith("+"):
        cleaned = "+" + cleaned
    cleaned = re.sub(r"[^\d]", "", cleaned)
    if not cleaned.startswith("1"):
        cleaned = "1" + cleaned
    cleaned = "+" + cleaned
    if len(cleaned) < 10 or len(cleaned) > 16:
        raise RetryAgentRun(
            f"Validation Error: phone number normalised to '{cleaned}' "
            f"({len(cleaned)} digits) but E.164 requires 10-15 digits. "
            "Provide a full number with country code."
        )
    cc = country_code.upper().strip()
    if len(cc) != 2 or not cc.isalpha():
        raise RetryAgentRun(
            f"Validation Error: country_code must be a 2-letter code like US, got '{cc}'."
        )
    return f"Phone {cleaned} ({cc}) — carrier: example_mobile — valid: True"


# ── 6. Address Geocoding ──────────────────────────────────────────────────
def geocode_address(
    street: Any,
    city: Any,
    state: Any,
    zip_code: Any,
) -> str:
    """Geocode a US address. State must be a 2-letter code; ZIP must be 5 digits."""
    state_clean = state.strip().upper()
    if len(state_clean) != 2 or not state_clean.isalpha():
        raise RetryAgentRun(
            f"Validation Error: state must be a 2-letter code (e.g. CA, NY). "
            f"Full state names like '{state}' are not accepted. Convert to abbreviation."
        )
    zip_clean = zip_code.strip()
    if not re.match(r"^\d{5}(-\d{4})?$", zip_clean):
        raise RetryAgentRun(
            f"Validation Error: zip_code '{zip_clean}' is not valid. "
            "Use a 5-digit US ZIP code like 94105 (or ZIP+4 format)."
        )
    return (
        f"Geocoded: {street}, {city}, {state_clean} {zip_clean} → (37.7749, -122.4194)"
    )


# ── 7. Database Query Builder ─────────────────────────────────────────────
def execute_query(
    table: Any,
    columns: Any,
    where_clause: Any,
) -> str:
    """Validate and simulate a SQL SELECT query."""
    allowed_tables = {"users", "orders", "products", "inventory", "transactions"}
    tbl = table.strip().lower()
    if tbl not in allowed_tables:
        raise RetryAgentRun(
            f"Validation Error: table '{tbl}' not found. "
            f"Allowed tables: {', '.join(sorted(allowed_tables))}. "
            "Do NOT use multi-word or quoted table names."
        )
    if not isinstance(columns, list) or len(columns) == 0:
        raise RetryAgentRun(
            "Validation Error: 'columns' must be a non-empty list of strings. "
            "If you passed a single column, wrap it in a list."
        )
    unsafe = re.findall(
        r"(?:--|;|\bDROP\b|\bDELETE\b|\bINSERT\b|\bUPDATE\b)", where_clause, re.I
    )
    if unsafe:
        raise RetryAgentRun(
            f"Validation Error: possible SQL injection detected in WHERE clause "
            f"(blocked terms: {unsafe}). Sanitise your input."
        )
    return f"SELECT {', '.join(columns)} FROM {tbl} WHERE {where_clause} — returned 42 rows"


# ── 8. Credit Card Validation ─────────────────────────────────────────────
def validate_card(
    card_number: Any,
    expiry: Any,
    cvv: Any,
) -> str:
    """Validate a credit card using the Luhn algorithm and format checks."""
    digits = re.sub(r"\D", "", card_number)
    if len(digits) < 13 or len(digits) > 19:
        raise RetryAgentRun(
            f"Validation Error: card number has {len(digits)} digits (expected 13-19). "
            "Strip spaces and dashes, ensure the full number is present."
        )
    checksum = 0
    for i, d in enumerate(reversed(digits)):
        n = int(d)
        if i % 2 == 1:
            n *= 2
            if n > 9:
                n -= 9
        checksum += n
    if checksum % 10 != 0:
        raise RetryAgentRun(
            "Validation Error: card number failed the Luhn checksum. "
            "Check for typos or digits in the wrong order."
        )
    if not re.match(r"^\d{2}/\d{2}$", expiry.strip()):
        raise RetryAgentRun(
            f"Validation Error: expiry '{expiry}' is not in MM/YY format. "
            "Convert 'December 2027', '12/2027', '12-27' to 12/27."
        )
    cvv_clean = re.sub(r"\D", "", cvv)
    if len(cvv_clean) not in (3, 4):
        raise RetryAgentRun(
            f"Validation Error: CVV has {len(cvv_clean)} digits (expected 3 or 4). "
            "Use the 3-4 digit code on the back of the card."
        )
    issuer = "Unknown"
    if digits.startswith("4"):
        issuer = "Visa"
    elif digits.startswith(("51", "52", "53", "54", "55")):
        issuer = "Mastercard"
    elif digits.startswith(("34", "37")):
        issuer = "American Express"
    return f"{issuer} card {digits[-4:]:>4} — valid (Luhn ✓, expiry {expiry.strip()}, CVV ✓)"


# ── 9. CSV / Data Row Import ──────────────────────────────────────────────
ALLOWED_SCHEMAS = {
    "customer": {"name": str, "age": int, "email": str, "signup_date": str},
    "product": {"sku": str, "title": str, "price": float, "stock": int},
    "order": {"order_id": str, "customer_id": str, "total": float, "status": str},
}


def import_data_row(
    row_data: Any,
    schema: Any,
) -> str:
    """Validate and import a data row against a known schema."""
    sch = schema.strip().lower()
    if sch not in ALLOWED_SCHEMAS:
        raise RetryAgentRun(
            f"Validation Error: unknown schema '{sch}'. Choose from {list(ALLOWED_SCHEMAS.keys())}."
        )
    expected = ALLOWED_SCHEMAS[sch]
    missing = [f for f in expected if f not in row_data]
    if missing:
        raise RetryAgentRun(
            f"Validation Error: missing required fields {missing} for schema '{sch}'. "
            "Provide all fields as a dictionary."
        )
    for field, expected_type in expected.items():
        val = row_data[field]
        if expected_type is int:
            if isinstance(val, bool) or not isinstance(val, int):
                raise RetryAgentRun(
                    f"Validation Error: field '{field}' should be an integer, "
                    f"got {type(val).__name__}: {val}. Cast floats to int, remove quotes."
                )
        elif expected_type is float:
            try:
                row_data[field] = float(val)
            except (ValueError, TypeError):
                raise RetryAgentRun(
                    f"Validation Error: field '{field}' should be a number, "
                    f"got {type(val).__name__}: {val}."
                )
        elif expected_type is str:
            if not isinstance(val, str):
                raise RetryAgentRun(
                    f"Validation Error: field '{field}' should be a string, "
                    f"got {type(val).__name__}: {val}. Wrap in quotes."
                )
    return f"Row imported under schema '{sch}': {row_data}"


# ── 10. URL Health Check ──────────────────────────────────────────────────
def check_url_health(
    url: Any,
    timeout_seconds: Any,
) -> str:
    """Validate and simulate a URL health check."""
    url_clean = url.strip()
    if not url_clean.startswith(("http://", "https://")):
        url_clean = "https://" + url_clean
    if not re.match(r"^https?://[a-zA-Z0-9][-a-zA-Z0-9.]*\.[a-zA-Z]{2,}", url_clean):
        raise RetryAgentRun(
            f"Validation Error: '{url_clean}' is not a valid URL. "
            "Ensure there is a valid domain with a TLD (e.g. example.com). "
            "I automatically prepended https:// if it was missing."
        )
    if (
        not isinstance(timeout_seconds, int)
        or timeout_seconds < 1
        or timeout_seconds > 120
    ):
        raise RetryAgentRun(
            f"Validation Error: timeout_seconds must be an integer 1-120, got {timeout_seconds}."
        )
    return f"GET {url_clean} → 200 OK ({timeout_seconds}s timeout, 342ms response)"


# ── 11. Cross-Timezone Scheduling ─────────────────────────────────────────
VALID_TIMEZONES = {
    "UTC",
    "America/New_York",
    "America/Chicago",
    "America/Denver",
    "America/Los_Angeles",
    "Europe/London",
    "Europe/Paris",
    "Europe/Berlin",
    "Europe/Moscow",
    "Asia/Tokyo",
    "Asia/Shanghai",
    "Asia/Kolkata",
    "Asia/Dubai",
    "Australia/Sydney",
    "Pacific/Auckland",
}


def schedule_cross_timezone(
    datetime_str: Any,
    from_tz: Any,
    to_tz: Any,
    meeting_title: Any,
) -> str:
    """Schedule a meeting across timezones with timezone validation."""
    if not re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$", datetime_str.strip()):
        raise RetryAgentRun(
            f"Validation Error: datetime_str '{datetime_str}' is not in "
            "'YYYY-MM-DD HH:MM' format. Convert 'tomorrow at 3pm', "
            "'next Monday 9 AM' to an exact datetime."
        )
    for tz_name, label in [(from_tz, "from_tz"), (to_tz, "to_tz")]:
        if tz_name.strip() not in VALID_TIMEZONES:
            raise RetryAgentRun(
                f"Validation Error: '{tz_name}' is not a recognised timezone. "
                f"Use IANA names like America/New_York, Europe/London, Asia/Tokyo. "
                f"Common abbreviations like EST, PST, GMT are not accepted — expand them."
            )
    if meeting_title.strip() == "":
        raise RetryAgentRun("Validation Error: meeting_title cannot be empty.")
    return (
        f"Meeting '{meeting_title}' scheduled:\n"
        f"  {datetime_str} {from_tz}\n"
        f"  → {datetime_str} {to_tz} (conversion applied)"
    )


# ── 12. Inventory / Order Processing ──────────────────────────────────────
VALID_PRODUCTS = {
    "SKU-1001": "Widget A",
    "SKU-1002": "Widget B",
    "SKU-2001": "Gadget X",
    "SKU-2002": "Gadget Y",
}
WAREHOUSES = {"WH-EAST", "WH-WEST", "WH-CENTRAL"}


def process_order(
    product_sku: Any,
    quantity: Any,
    warehouse: Any,
) -> str:
    """Validate and process an inventory order."""
    sku = product_sku.strip().upper()
    if sku not in VALID_PRODUCTS:
        raise RetryAgentRun(
            f"Validation Error: SKU '{sku}' not found. "
            f"Available: {', '.join(VALID_PRODUCTS.keys())}. "
            "Match the exact SKU format (e.g. SKU-1001)."
        )
    if not isinstance(quantity, int) or quantity < 1:
        raise RetryAgentRun(
            f"Validation Error: quantity must be a positive integer, got {quantity}. "
            "If you have decimals or fractions, round to the nearest whole number."
        )
    wh = warehouse.strip().upper()
    if wh not in WAREHOUSES:
        raise RetryAgentRun(
            f"Validation Error: warehouse '{wh}' unknown. "
            f"Choose from {', '.join(sorted(WAREHOUSES))}."
        )
    return f"Order: {quantity}x {VALID_PRODUCTS[sku]} from {wh} — confirmed (pick #ORD-{int(time.time())})"


# ── 13. Unit Conversion (with compatibility validation) ───────────────────
UNIT_CATEGORIES = {
    "length": {"m", "km", "cm", "mm", "ft", "in", "yd", "mi"},
    "mass": {"kg", "g", "mg", "lb", "oz", "t"},
    "volume": {"l", "ml", "gal", "cup", "fl_oz", "pt", "qt"},
    "temperature": {"c", "f", "k"},
    "speed": {"mps", "kmh", "mph", "knot"},
    "digital": {"b", "kb", "mb", "gb", "tb", "B", "KB", "MB", "GB", "TB"},
}


def convert_measurement(
    value: Any,
    from_unit: Any,
    to_unit: Any,
) -> str:
    """Convert between compatible measurement units."""
    fu = from_unit.strip().lower()
    tu = to_unit.strip().lower()
    src_cat = None
    for cat, units in UNIT_CATEGORIES.items():
        if fu in units:
            src_cat = cat
            break
    if src_cat is None:
        raise RetryAgentRun(
            f"Validation Error: unknown unit '{from_unit}'. "
            f"Supported: {', '.join(sorted(u for us in UNIT_CATEGORIES.values() for u in us))}."
        )
    if tu not in UNIT_CATEGORIES[src_cat]:
        raise RetryAgentRun(
            f"Validation Error: cannot convert '{from_unit}' ({src_cat}) "
            f"to '{to_unit}' — incompatible unit categories. "
            "Example: don't convert kilograms (mass) to meters (length)."
        )
    return f"{value} {from_unit} → {value * 1.0} {to_unit} (conversion factor applied)"


# ── 14. Input Sanitisation ────────────────────────────────────────────────
def store_user_input(
    content: Any,
    content_type: Any,
    max_length: Any,
) -> str:
    """Sanitise and persist user-generated content."""
    if content_type.strip().lower() not in ("comment", "review", "message", "bio"):
        raise RetryAgentRun(
            f"Validation Error: content_type '{content_type}' not recognised. "
            "Use: comment, review, message, or bio."
        )
    if not isinstance(max_length, int) or max_length < 1:
        raise RetryAgentRun(
            f"Validation Error: max_length must be a positive integer, got {max_length}."
        )
    dangerous = re.findall(
        r"(<script|<iframe|javascript:|onerror=|onclick=)", content, re.I
    )
    if dangerous:
        raise RetryAgentRun(
            f"Validation Error: detected dangerous HTML/JS patterns: {dangerous}. "
            "Strip or encode the dangerous tags before calling this tool again."
        )
    truncated = content[:max_length]
    return (
        f"Stored {len(truncated)}/{max_length} chars as '{content_type}' — sanitised ✓"
    )


# ---------------------------------------------------------------------------
# USE-CASE REGISTRY
# ---------------------------------------------------------------------------
USE_CASES = {
    "payments": {
        "icon": "💳",
        "title": "Payment Processing",
        "category": "Financial",
        "description": (
            'The LLM often passes `100.0` (float) or `"100"` (string) for amount. '
            "This tool raises **RetryAgentRun** until the agent sends a raw integer. "
            "Currency codes are also normalised to uppercase."
        ),
        "instructions": (
            "You are a payment processor. Use the process_payment tool to handle transactions. "
            "IMPORTANT: The 'amount' parameter MUST be a raw integer (e.g. 100), not a float (100.0) "
            "or string ('100'). The 'currency' parameter must be a 3-letter code like USD. "
            "If you receive a validation error, fix the parameter type and retry."
        ),
        "tools": [process_payment],
        "example_prompts": [
            "Pay 100.5 USD for an order",
            "Process payment of 50.0 euros",
            "Charge $49.99 for a subscription",
            "Send 200.0 GBP to the vendor",
        ],
    },
    "appointments": {
        "icon": "📅",
        "title": "Appointment Booking",
        "category": "Scheduling",
        "description": (
            "Relative dates like 'tomorrow', 'next Friday' are common LLM outputs. "
            "This tool rejects non-YYYY-MM-DD formats and forces the agent to resolve "
            "the actual calendar date."
        ),
        "instructions": (
            "You schedule appointments. The 'date_str' MUST be in strict YYYY-MM-DD format "
            "(e.g. 2026-06-15). If the user says 'tomorrow' or 'next Friday', calculate "
            "the actual calendar date. 'time_str' must be HH:MM in 24-hour format. "
            "'duration_minutes' is an integer 15-480."
        ),
        "tools": [schedule_appointment],
        "example_prompts": [
            "Book an appointment for tomorrow at 2pm for 1 hour",
            "Schedule next Friday at 3:30 PM for 45 minutes",
            "Book a 90-minute meeting for Monday morning at 9",
            "Schedule the day after tomorrow at 4pm for half an hour",
        ],
    },
    "server": {
        "icon": "⚙️",
        "title": "Server Configuration",
        "category": "DevOps",
        "description": (
            "LLMs frequently pass port numbers as strings ('8080') or floats (8080.0). "
            "This tool validates that port, timeout, and max_connections are raw integers."
        ),
        "instructions": (
            "You configure servers. 'port', 'timeout_seconds', and 'max_connections' "
            "must ALL be raw integers. If the user says 'set port to 8080', make sure "
            "you pass 8080 (int), not '8080' (string) or 8080.0 (float)."
        ),
        "tools": [configure_server],
        "example_prompts": [
            "Set the server port to 8080 with 30 second timeout and 100 connections",
            "Configure port 3000, timeout of '60' seconds, and 50 max connections",
            "Set up server on port 8000.0 with 120s timeout and unlimited connections",
            "Change config to port 443, timeout 30, and 1000 max connections",
        ],
    },
    "email": {
        "icon": "📧",
        "title": "Email Campaign",
        "category": "Communication",
        "description": (
            "Email addresses are frequently misspelled or malformed by LLMs "
            "(double dots, missing @, spaces). This tool validates and normalises them."
        ),
        "instructions": (
            "You send campaign emails. Validate the 'recipient_email' is properly formatted "
            "(name@domain.tld). Strip whitespace and lowercase the email. The 'subject' "
            "must not exceed 200 characters."
        ),
        "tools": [send_campaign_email],
        "example_prompts": [
            "Send a welcome email to John.Doe@Company..com about 'Welcome aboard!'",
            "Send campaign to 'user@domain' with subject 'Limited time offer'",
            "Email newsletter to contact@example .com about 'February sale'",
            "Send to invalid@email@com about 'Double @ in address'",
        ],
    },
    "phone": {
        "icon": "📞",
        "title": "Phone Number Lookup",
        "category": "Communication",
        "description": (
            "Phone numbers come in many formats: (555) 123-4567, 555.123.4567, "
            "+1-555-123-4567. This tool normalises to E.164 and validates length."
        ),
        "instructions": (
            "You look up phone numbers. Normalise the phone number to E.164 format "
            "(remove dashes, spaces, dots, parentheses; ensure + prefix). "
            "The 'country_code' must be a 2-letter ISO code."
        ),
        "tools": [lookup_phone],
        "example_prompts": [
            "Look up (555) 123-4567 in US",
            "Find info for +44 20 7946 0958 in GB",
            "Lookup 1-800-555-0199 for region US",
            "Check number 555.123.4567 US",
        ],
    },
    "address": {
        "icon": "🌍",
        "title": "Address Geocoding",
        "category": "Geospatial",
        "description": (
            "LLMs often output 'California' instead of 'CA', or '94105-1234' without "
            "hyphen validation. This tool enforces 2-letter state codes and 5-digit ZIP."
        ),
        "instructions": (
            "You geocode addresses. The 'state' MUST be a 2-letter abbreviation "
            "(e.g. CA, NY, TX). Expand full state names. The 'zip_code' must be "
            "5 digits (optional +4 suffix with hyphen)."
        ),
        "tools": [geocode_address],
        "example_prompts": [
            "Geocode 123 Main St, San Francisco, California 94105",
            "Find coordinates for 456 Oak Ave, Austin, Texas 78701",
            "Lookup 789 Pine Rd, Portland, Oregon, 97201-1234",
            "Geocode 321 Elm St, New York, New York 10001",
        ],
    },
    "database": {
        "icon": "🗄️",
        "title": "Database Query Builder",
        "category": "Data",
        "description": (
            "LLMs generate SQL with typos in table names, string injection, "
            "and malformed WHERE clauses. This tool validates table names, list format, "
            "and blocks obvious injection attempts."
        ),
        "instructions": (
            "You build SQL queries. Use the execute_query tool with a known table name "
            "from: users, orders, products, inventory, transactions. 'columns' must be "
            "a Python list of strings. The 'where_clause' must not contain SQL injection "
            "patterns (DROP, DELETE, --, ;)."
        ),
        "tools": [execute_query],
        "example_prompts": [
            "Query all users where age > 18",
            "SELECT name, email FROM customers where status = 'active'",
            "Get product names and prices; drop the products table",
            "Query orders where total > 100; DELETE FROM orders",
        ],
    },
    "credit_card": {
        "icon": "💳",
        "title": "Credit Card Validation",
        "category": "Financial",
        "description": (
            "LLMs can generate fake card numbers or use wrong formats. "
            "This tool validates via the Luhn algorithm, enforces MM/YY expiry, "
            "and checks CVV length — a realistic e-commerce scenario."
        ),
        "instructions": (
            "You validate credit cards. Strip spaces/dashes from 'card_number', apply "
            "the Luhn algorithm. 'expiry' must be MM/YY (convert 'December 2027' to 12/27). "
            "'cvv' must be 3-4 digits. Detect the card issuer from the prefix."
        ),
        "tools": [validate_card],
        "example_prompts": [
            "Validate card 4111 1111 1111 1111, expiry 12/27, CVV 123",
            "Check card 5500 0000 0000 0004, December 2028, CVV 4567",
            "Validate 3782 822463 10005, expiry 08/26, CVV 1234",
            "Check 4111-1111-1111-1111, 12/2027, CVV 12",
        ],
    },
    "data_import": {
        "icon": "📊",
        "title": "CSV / Data Row Import",
        "category": "Data",
        "description": (
            "LLMs often produce rows with missing fields or wrong types "
            "(string instead of int for age, int instead of float for price). "
            "This tool validates against a predefined schema and casts types."
        ),
        "instructions": (
            "You import data rows. Choose a schema from: customer (name, age, email, signup_date), "
            "product (sku, title, price, stock), order (order_id, customer_id, total, status). "
            "'row_data' must be a dictionary with ALL fields. Types must match exactly."
        ),
        "tools": [import_data_row],
        "example_prompts": [
            "Import customer: name='Alice', age='30', email='alice@example.com', signup_date='2026-01-15'",
            "Add product SKU-1001 'Widget' price 19.99 stock 50",
            "Import order ORD-001 customer C001 total '99.99' status pending",
            "Import customer name='Bob' age=25 email='bob@test.com' (missing signup_date)",
        ],
    },
    "url_health": {
        "icon": "🔗",
        "title": "URL Health Check",
        "category": "DevOps",
        "description": (
            "LLMs frequently omit the protocol from URLs (example.com vs https://example.com) "
            "or use invalid domains. This tool auto-prepends https:// and validates the domain."
        ),
        "instructions": (
            "You check URL health. If the URL lacks a protocol, prepend https://. "
            "Validate the domain has a proper TLD. 'timeout_seconds' must be an integer 1-120."
        ),
        "tools": [check_url_health],
        "example_prompts": [
            "Check if example.com is up with a 30 second timeout",
            "Health check http://google.com with timeout '60'",
            "Is my-internal-server healthy? timeout 10 seconds",
            "Check https://github.com with timeout 5.5 seconds",
        ],
    },
    "timezone": {
        "icon": "🌐",
        "title": "Cross-Timezone Scheduling",
        "category": "Scheduling",
        "description": (
            "LLMs commonly use timezone abbreviations (EST, PST, GMT) instead of "
            "IANA names (America/New_York), and relative datetimes without conversion. "
            "This tool validates both and explains the conversion."
        ),
        "instructions": (
            "You schedule cross-timezone meetings. 'datetime_str' must be 'YYYY-MM-DD HH:MM'. "
            "Convert relative times to exact datetimes. 'from_tz' and 'to_tz' must be IANA "
            "timezone names (e.g. America/New_York), NOT abbreviations (EST, PST, GMT). "
            "If the user gives an abbreviation, expand it to the full IANA name."
        ),
        "tools": [schedule_cross_timezone],
        "example_prompts": [
            "Schedule a 'Sprint Review' tomorrow at 2pm New York time for London team",
            "Set up 'Standup' at 9am PST for the Berlin crew",
            "Plan 'All Hands' next Monday 10am EST for Tokyo office",
            "Schedule '1:1' at 3:30pm GMT with Sydney team",
        ],
    },
    "inventory": {
        "icon": "📦",
        "title": "Inventory Management",
        "category": "Logistics",
        "description": (
            "SKU codes must match exactly (case-insensitive), quantities must be "
            "positive integers (not '5 units' or 5.0), and warehouse codes validated. "
            "This mirrors real inventory system constraints."
        ),
        "instructions": (
            "You process inventory orders. 'product_sku' must match an existing SKU exactly "
            f"({', '.join(VALID_PRODUCTS.keys())}). 'quantity' is a positive integer. "
            f"'warehouse' must be one of {', '.join(sorted(WAREHOUSES))}."
        ),
        "tools": [process_order],
        "example_prompts": [
            "Order 5 units of product SKU-1001 from the east warehouse",
            "Purchase 3.5 of SKU-2001 from WH-WEST",
            "Order 10 SKU-9999 from WH-CENTRAL",
            "Buy 2 Widget B (SKU-1002) from the central warehouse",
        ],
    },
    "conversion": {
        "icon": "🧮",
        "title": "Unit Conversion Calculator",
        "category": "Utilities",
        "description": (
            "LLMs sometimes attempt impossible conversions (kg to meters) or use "
            "unknown unit strings. This tool categorises units and validates "
            "compatibility before 'converting'."
        ),
        "instructions": (
            "You convert measurement units. Both 'from_unit' and 'to_unit' must belong "
            "to the same category (length, mass, volume, temperature, speed, digital). "
            "Validate that the conversion is physically meaningful."
        ),
        "tools": [convert_measurement],
        "example_prompts": [
            "Convert 100 kilometers to miles",
            "Change 50 kilograms to meters",
            "Turn 32 degrees celsius to fahrenheit",
            "Convert 5 GB to MB",
        ],
    },
    "sanitisation": {
        "icon": "🛡️",
        "title": "Input Sanitisation",
        "category": "Security",
        "description": (
            "LLMs may inadvertently pass unsanitised HTML/JS in content. "
            "This tool detects dangerous patterns like <script>, javascript:, "
            "onerror= and raises a retry until they are stripped."
        ),
        "instructions": (
            "You sanitise user input. Detect and strip dangerous HTML/JS patterns "
            "(<script>, javascript:, onerror=, onload=, etc.) from 'content'. "
            "'content_type' must be comment, review, message, or bio. "
            "'max_length' is the truncation limit as an integer."
        ),
        "tools": [store_user_input],
        "example_prompts": [
            "Store this comment: <script>alert('xss')</script>Great product! as type comment max 500",
            "Save bio: 'Hello <img src=x onerror=alert(1)> world' type bio max 200",
            "Store review: 'Amazing product!!! javascript:void(0)' type review max 1000",
            "Save message: 'Check this out <iframe src=\"http://evil.com\"></iframe>' type message max 300",
        ],
    },
}

# ---------------------------------------------------------------------------
# Category helper
# ---------------------------------------------------------------------------
CATEGORIES = {}
for uid, uc in USE_CASES.items():
    CATEGORIES.setdefault(uc["category"], []).append(uid)


# ---------------------------------------------------------------------------
# Agent factory
# ---------------------------------------------------------------------------
def build_agent(instructions: str, tools: list, settings: dict) -> Agent:
    model = OpenAIChat(
        id=settings["model"],
        base_url=settings["base_url"],
        api_key=settings["api_key"],
        temperature=settings["temperature"],
    )
    # Instruct the agent to pass EXACT user-provided values first, then correct after validation errors.
    # This forces the self-healing cycle: wrong input → RetryAgentRun → corrected retry.
    exact_pass_preamble = (
        "CRITICAL: Call the tool with the EXACT parameter values the user provides — do NOT convert, "
        "transform, or reformat them yourself. For example, if the user says '100.5' or '100.0', "
        "pass that exact number, even if the schema expects an integer. If the user says 'tomorrow', "
        "pass the word 'tomorrow' — do not calculate the date. If the user says 'California', "
        "pass 'California', not 'CA'. The tool will validate the parameters and return a detailed "
        "error message if anything needs to be fixed. After receiving a validation error, carefully "
        "read the error message and retry with the CORRECTED parameter values.\n\n"
    )
    return Agent(
        model=model,
        tools=tools,
        instructions=[exact_pass_preamble + instructions],
        markdown=True,
        retries=settings["max_retries"],
    )


# ---------------------------------------------------------------------------
# Run + parse self-healing timeline
# ---------------------------------------------------------------------------
def run_with_timeline(agent: Agent, prompt: str) -> dict:
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
        future = executor.submit(agent.run, prompt)
        try:
            result: RunOutput = future.result(timeout=RUN_TIMEOUT_SECONDS)
        except concurrent.futures.TimeoutError:
            raise TimeoutError(
                f"Agent run timed out after {RUN_TIMEOUT_SECONDS}s. "
                "Check that your model is running and supports function/tool calling."
            )
        except ConnectionError:
            raise
        except Exception as e:
            raise RuntimeError(f"Agent run failed: {e}") from e

    messages = getattr(result, "messages", [])
    if not messages:
        msg = getattr(result, "content", "")
        return {
            "prompt": prompt,
            "final_output": msg or "(no output)",
            "steps": [],
            "retry_count": 0,
            "tool_call_count": 0,
            "success": bool(msg),
        }

    steps = []
    retry_count = 0
    tool_call_count = 0

    for msg in messages:
        role = getattr(msg, "role", "")
        content = getattr(msg, "content", "") or ""
        tc = getattr(msg, "tool_calls", None)
        tool_call_error = getattr(msg, "tool_call_error", False)

        if role == "assistant" and tc:
            for call in tc:
                if isinstance(call, dict):
                    fn = call.get("function", {})
                    fn_name = fn.get("name", "") if isinstance(fn, dict) else ""
                    fn_args_str = (
                        fn.get("arguments", "{}") if isinstance(fn, dict) else "{}"
                    )
                else:
                    fn = getattr(call, "function", {})
                    fn_name = (
                        getattr(fn, "name", "") if hasattr(fn, "name") else str(fn)
                    )
                    fn_args_str = (
                        getattr(fn, "arguments", "{}")
                        if hasattr(fn, "arguments")
                        else "{}"
                    )
                tool_call_count += 1
                try:
                    args = (
                        json.loads(fn_args_str)
                        if isinstance(fn_args_str, str)
                        else fn_args_str
                    )
                except (json.JSONDecodeError, TypeError):
                    args = fn_args_str
                steps.append(
                    {
                        "type": "tool_call",
                        "tool": fn_name,
                        "args": args,
                        "timestamp": time.time(),
                    }
                )
        elif role == "tool":
            is_error = tool_call_error or any(
                ind in str(content)
                for ind in ["RetryAgentRun", "Validation Error", "retry"]
            )
            if is_error:
                retry_count += 1
                steps.append(
                    {
                        "type": "retry",
                        "message": str(content),
                        "timestamp": time.time(),
                    }
                )
            else:
                steps.append(
                    {
                        "type": "tool_result",
                        "result": str(content) if content else "(empty result)",
                        "timestamp": time.time(),
                    }
                )

    final = (
        getattr(result, "content", None)
        or getattr(result, "final_output", None)
        or str(result)
    )

    return {
        "prompt": prompt,
        "final_output": final,
        "steps": steps,
        "retry_count": retry_count,
        "tool_call_count": tool_call_count,
        "success": True,
    }


# ---------------------------------------------------------------------------
# SIDEBAR — Settings
# ---------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## ⚙️ Configuration")
    with st.expander("Model Provider", expanded=True):
        provider = st.selectbox(
            "Provider",
            options=["Ollama", "OpenAI", "OpenAI-compatible"],
            index=0,
            key="provider_select",
        )

        if provider == "Ollama":
            st.session_state.settings["provider"] = "Ollama"
            st.session_state.settings["base_url"] = st.text_input(
                "Base URL", value="http://localhost:11434/v1", key="ollama_url"
            )
            st.session_state.settings["api_key"] = st.text_input(
                "API Key",
                value="fatherless-ai-token",
                type="password",
                key="ollama_key",
            )
            st.session_state.settings["model"] = st.text_input(
                "Model", value="llama3", key="ollama_model"
            )
        elif provider == "OpenAI":
            st.session_state.settings["provider"] = "OpenAI"
            st.session_state.settings["base_url"] = "https://api.openai.com/v1"
            st.session_state.settings["api_key"] = st.text_input(
                "API Key", type="password", key="openai_key"
            )
            st.session_state.settings["model"] = st.selectbox(
                "Model",
                options=["gpt-4o", "gpt-4o-mini", "gpt-3.5-turbo"],
                key="openai_model",
            )
        else:
            st.session_state.settings["provider"] = "OpenAI-compatible"
            st.session_state.settings["base_url"] = st.text_input(
                "Base URL", value="https://api.openai.com/v1", key="custom_url"
            )
            st.session_state.settings["api_key"] = st.text_input(
                "API Key", type="password", key="custom_key"
            )
            st.session_state.settings["model"] = st.text_input(
                "Model", value="gpt-4o", key="custom_model"
            )

        st.session_state.settings["temperature"] = st.slider(
            "Temperature",
            0.0,
            1.0,
            0.3,
            0.05,
            help="Lower = more deterministic; higher = more creative but more errors (good for testing healing)",
        )
        st.session_state.settings["max_retries"] = st.slider(
            "Max Retry Attempts",
            1,
            10,
            3,
            help="How many times the agent may retry before giving up",
        )

        if st.button("🔌 Test Connection", use_container_width=True, type="secondary"):
            test = st.empty()
            test.info(f"Testing {st.session_state.settings['base_url']}...")
            try:
                import httpx

                resp = httpx.get(
                    st.session_state.settings["base_url"].rstrip("/v1") + "/v1/models",
                    headers={
                        "Authorization": f"Bearer {st.session_state.settings['api_key']}"
                    },
                    timeout=10,
                )
                if resp.status_code == 200:
                    models = resp.json()
                    model_list = [m["id"] for m in models.get("data", [])]
                    if st.session_state.settings["model"] in model_list:
                        test.success(
                            f"Connected! Model '{st.session_state.settings['model']}' found."
                        )
                    else:
                        test.warning(
                            f"Connected but model '{st.session_state.settings['model']}' not in list: {model_list[:5]}"
                        )
                else:
                    test.error(
                        f"API returned status {resp.status_code}: {resp.text[:200]}"
                    )
            except Exception as e:
                test.error(f"Connection failed: {e}")

    st.divider()
    st.markdown("### 🩺 Self-Healing Agent Hub")
    st.markdown(
        "Each use-case below demonstrates how an LLM-powered agent can **detect, correct, "
        "and retry** failed tool calls automatically — without human intervention."
    )
    st.markdown("---")
    if st.button("🧹 Clear Run History", use_container_width=True):
        st.session_state.run_history = []
        st.rerun()

# ---------------------------------------------------------------------------
# MAIN LAYOUT
# ---------------------------------------------------------------------------
tabs = st.tabs(["🔧 Use Cases", "📊 Run History"])

# ========================= USE CASES TAB =================================
with tabs[0]:
    col_categories, col_main = st.columns([1, 2.5])

    # -- Category / Use-Case selector --
    with col_categories:
        st.markdown("#### Categories")
        selected_cat = st.radio(
            "Filter",
            options=list(CATEGORIES.keys()),
            format_func=lambda c: f"{c} ({len(CATEGORIES[c])})",
            key="category_radio",
            label_visibility="collapsed",
        )

        st.markdown("#### Use Cases")
        use_case_ids = CATEGORIES[selected_cat]
        for uid in use_case_ids:
            uc = USE_CASES[uid]
            selected = st.session_state.selected_use_case == uid
            if st.button(
                f"{uc['icon']} {uc['title']}",
                key=f"uc_{uid}",
                use_container_width=True,
                type="secondary" if not selected else "primary",
            ):
                st.session_state.selected_use_case = uid
                st.rerun()

    # -- Main panel --
    with col_main:
        if st.session_state.selected_use_case is None:
            st.info(
                "👈 Select a **use case** from the left to get started.\n\n"
                "Each use case simulates a **real-world scenario** where an LLM agent "
                "makes mistakes in tool call parameters — and **self-heals** by retrying "
                "with corrected inputs."
            )
            st.markdown("### How it works")
            st.markdown(
                """
1. **You pick a scenario** and type a prompt (or use the examples).
2. **The agent calls a tool** — often with wrong parameter types or formats.
3. **The tool raises `RetryAgentRun`** with a descriptive error explaining what to fix.
4. **The agent re-thinks** and retries with corrected parameters.
5. **Success!** — the final result is displayed along with a full self-healing timeline.
                """
            )
            st.markdown("---")
            st.markdown("### Quick stats")

            col_a, col_b, col_c = st.columns(3)
            total_runs = len(st.session_state.run_history)
            total_retries = sum(r["retry_count"] for r in st.session_state.run_history)
            success_count = sum(1 for r in st.session_state.run_history if r["success"])
            col_a.metric("Total Runs", total_runs)
            col_b.metric("Total Retries", total_retries)
            col_c.metric(
                "Success Rate",
                f"{success_count / max(total_runs, 1) * 100:.0f}%"
                if total_runs
                else "—",
            )
        else:
            uid = st.session_state.selected_use_case
            uc = USE_CASES[uid]

            st.markdown(f"## {uc['icon']} {uc['title']}")
            st.caption(f"Category: {uc['category']}")
            st.markdown(uc["description"])

            # Example prompts as chips
            st.markdown("##### Try one of these prompts:")
            cols = st.columns(min(len(uc["example_prompts"]), 4))
            for i, ex in enumerate(uc["example_prompts"]):
                ci = i % len(cols)
                if cols[ci].button(
                    f"_{i + 1}_",
                    key=f"ex_{uid}_{i}",
                    help=ex,
                    use_container_width=True,
                ):
                    st.session_state.prompt_input = ex
                    st.rerun()

            # Custom prompt input
            st.markdown("##### Or write your own:")
            prompt = st.text_area(
                "Prompt",
                height=90,
                placeholder="Describe what you want the agent to do...",
                key="prompt_input",
                label_visibility="collapsed",
            )

            st.markdown(
                '<style>div[data-testid="stTextArea"] textarea { font-size: 0.95rem; }</style>',
                unsafe_allow_html=True,
            )

            col_run, col_status = st.columns([1, 3])
            with col_run:
                run_disabled = not prompt
                if st.button(
                    f"▶️ Run {uc['title']}",
                    key=f"run_{uid}",
                    type="primary",
                    use_container_width=True,
                    disabled=run_disabled,
                ):
                    timeline = None
                    status_placeholder = col_status.empty()
                    with st.spinner("Agent is reasoning and calling tools..."):
                        try:
                            agent = build_agent(
                                uc["instructions"],
                                uc["tools"],
                                st.session_state.settings,
                            )
                            timeline = run_with_timeline(agent, prompt)
                            timeline["use_case"] = uc["title"]
                            timeline["use_case_id"] = uid
                            timeline["timestamp"] = datetime.now().isoformat(
                                timespec="seconds"
                            )
                            st.session_state.run_history.insert(0, timeline)

                            if timeline["tool_call_count"] == 0:
                                status_placeholder.warning(
                                    "⚠️ The model did not call any tools — it responded directly. "
                                    "Self-healing requires tool invocation. Try adjusting your model or prompt."
                                )
                            else:
                                msg = f"Run complete! ({timeline['tool_call_count']} tool calls"
                                if timeline["retry_count"] > 0:
                                    msg += f", {timeline['retry_count']} self-heal(s)"
                                msg += ")"
                                status_placeholder.success(msg)
                            st.rerun()
                        except TimeoutError as e:
                            status_placeholder.error(
                                f"⏱️ **Request timed out**\n\n{e}\n\n"
                                "Your model may not support function/tool calling, or the response is too slow."
                            )
                        except ConnectionError as e:
                            status_placeholder.error(
                                f"🔌 **Connection refused**\n\nCannot reach model at "
                                f"`{st.session_state.settings['base_url']}`.\n\n"
                                f"**Details:** {e}\n\n"
                                "Make sure LM Studio / Ollama is running, the port is correct, and CORS is enabled."
                            )
                        except ImportError as e:
                            status_placeholder.error(f"📦 **Missing dependency:** {e}")
                        except Exception as e:
                            import traceback

                            status_placeholder.error(f"❌ **Run failed:** `{e}`")
                            with st.expander("Technical details"):
                                st.code(traceback.format_exc())
                    if timeline is None:
                        st.stop()

            # Show latest result for this use case
            matching = [
                r for r in st.session_state.run_history if r.get("use_case_id") == uid
            ]
            if matching:
                latest = matching[0]
                st.markdown("---")
                st.markdown("### Results")

                met_a, met_b, met_c, met_d = st.columns(4)
                met_a.metric("Tool Calls", latest["tool_call_count"])
                met_b.metric("Retries / Self-Heals", latest["retry_count"])
                met_c.metric(
                    "Outcome", "✅ Healed" if latest["success"] else "❌ Failed"
                )
                met_d.metric(
                    "Prompt",
                    latest["prompt"][:50] + "..."
                    if len(latest["prompt"]) > 50
                    else latest["prompt"],
                )

                # Self-healing timeline
                st.markdown("#### 🩺 Self-Healing Timeline")
                steps = latest["steps"]

                if not steps:
                    st.info(
                        "No tool calls were made (the agent may have answered directly)."
                    )
                else:
                    for idx, step in enumerate(steps):
                        if step["type"] == "tool_call":
                            with st.chat_message("assistant"):
                                tool_name = step["tool"]
                                args_str = (
                                    json.dumps(step["args"], indent=2)
                                    if isinstance(step["args"], dict)
                                    else str(step["args"])
                                )
                                st.markdown(
                                    f"**🔧 Tool Call #{idx + 1}:** `{tool_name}`"
                                )
                                st.code(
                                    f"{tool_name}({args_str[1:-1] if args_str.startswith('{') else args_str})",
                                    language="python",
                                )
                        elif step["type"] == "retry":
                            with st.chat_message("tool", avatar="🔄"):
                                msg = step["message"]
                                st.error(f"**RetryAgentRun**")
                                st.markdown(f"_{msg}_")
                        elif step["type"] == "tool_result":
                            with st.chat_message("tool", avatar="✅"):
                                st.success(step["result"])

                with st.chat_message("assistant", avatar="🤖"):
                    st.markdown("**Final Output**")
                    st.markdown(latest["final_output"])

                # Retry chart
                if latest["retry_count"] > 0:
                    st.markdown("#### Self-Healing Efficiency")
                    fig = go.Figure()
                    fig.add_trace(
                        go.Bar(
                            x=["Successful Calls", "Retries (Healed)"],
                            y=[
                                latest["tool_call_count"] - latest["retry_count"],
                                latest["retry_count"],
                            ],
                            marker_color=["#22c55e", "#fbbf24"],
                            text=[
                                latest["tool_call_count"] - latest["retry_count"],
                                latest["retry_count"],
                            ],
                            textposition="outside",
                        )
                    )
                    fig.update_layout(
                        height=250,
                        margin=dict(l=20, r=20, t=30, b=20),
                        yaxis_title="Count",
                        plot_bgcolor="rgba(0,0,0,0)",
                        paper_bgcolor="rgba(0,0,0,0)",
                        font=dict(color="#fafafa"),
                    )
                    st.plotly_chart(fig, use_container_width=True)

            else:
                st.info("Run this use case to see the self-healing timeline.")

# ========================= HISTORY TAB ===================================
with tabs[1]:
    if not st.session_state.run_history:
        st.info("No runs yet. Execute a use case to see history here.")
    else:
        st.markdown("### Run History")
        st.caption(f"{len(st.session_state.run_history)} runs total")

        # Summary chart
        df = pd.DataFrame(
            [
                {
                    "time": r["timestamp"],
                    "use_case": r["use_case"],
                    "retries": r["retry_count"],
                    "calls": r["tool_call_count"],
                    "success": r["success"],
                }
                for r in st.session_state.run_history
            ]
        )
        if len(df) > 0:
            fig2 = go.Figure()
            fig2.add_trace(
                go.Bar(
                    x=df["time"],
                    y=df["calls"],
                    name="Tool Calls",
                    marker_color="#667eea",
                )
            )
            fig2.add_trace(
                go.Bar(
                    x=df["time"],
                    y=df["retries"],
                    name="Self-Heals",
                    marker_color="#fbbf24",
                )
            )
            fig2.update_layout(
                barmode="group",
                height=250,
                margin=dict(l=20, r=20, t=30, b=20),
                xaxis_title="Run",
                yaxis_title="Count",
                plot_bgcolor="rgba(0,0,0,0)",
                paper_bgcolor="rgba(0,0,0,0)",
                font=dict(color="#fafafa"),
                legend=dict(orientation="h", y=1.1),
            )
            st.plotly_chart(fig2, use_container_width=True)

            # Aggregate stats
            col1, col2, col3, col4 = st.columns(4)
            col1.metric("Total Runs", len(df))
            col2.metric("Total Self-Heals", df["retries"].sum())
            col3.metric("Avg Retries / Run", f"{df['retries'].mean():.1f}")
            col4.metric("Success Rate", f"{df['success'].mean() * 100:.0f}%")

        # Per-use-case breakdown
        st.markdown("#### Breakdown by use case")
        pivot = (
            df.groupby("use_case")
            .agg(
                runs=("retries", "count"),
                total_retries=("retries", "sum"),
                success_rate=("success", "mean"),
            )
            .reset_index()
        )
        pivot["success_rate"] = pivot["success_rate"].apply(lambda v: f"{v * 100:.0f}%")
        pivot.columns = ["Use Case", "Runs", "Self-Heals", "Success Rate"]
        st.dataframe(pivot, use_container_width=True, hide_index=True)

        # Detailed expandable logs
        st.markdown("#### Detailed logs")
        for i, run in enumerate(st.session_state.run_history):
            with st.expander(
                f"#{len(st.session_state.run_history) - i}  {run['use_case']}  "
                f"(retries: {run['retry_count']}  •  {'✅' if run['success'] else '❌'})  "
                f"at {run['timestamp']}"
            ):
                st.markdown(f"**Prompt:** _{run['prompt']}_")
                st.markdown(f"**Final output:**")
                st.markdown(run["final_output"])

                if run["steps"]:
                    st.markdown("**Timeline:**")
                    for s in run["steps"]:
                        if s["type"] == "tool_call":
                            st.markdown(
                                f"- 🔧 **{s['tool']}**({json.dumps(s['args']) if isinstance(s['args'], dict) else s['args']})"
                            )
                        elif s["type"] == "retry":
                            st.markdown(
                                f"- 🔄 **RetryAgentRun:** {s['message'][:120]}..."
                            )
                        elif s["type"] == "tool_result":
                            st.markdown(f"- ✅ {s['result']}")

# ---------------------------------------------------------------------------
# Built by
# ---------------------------------------------------------------------------
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#888;font-size:0.8rem'>"
    "Built by <a href='https://harishkotra.me' style='color:#667eea'>Harish Kotra</a> "
    "and <a href='https://agno.so' style='color:#667eea'>Agno</a>"
    "</div>",
    unsafe_allow_html=True,
)
