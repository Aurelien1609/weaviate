# 02_mcp_server.py
"""
============================================================
MCP SERVER — Email Assistant
============================================================
This is the "bridge" between the AI agent and the data.

MCP (Model Context Protocol) standardizes how AI agents talk
to external tools and data sources. Think of it like a USB-C
port for AI — one universal interface.

This server exposes 4 TOOLS that the agent can call:
  🔧 list_emails      → Get a summary of all inbox emails
  🔧 read_email       → Get the full content of one email
  🔧 search_templates → Semantic search in Weaviate for reply templates
  🔧 save_draft       → Save a draft reply to disk (with template trace)

The server communicates with the agent via STDIO (standard input/output),
using JSON-RPC messages. The MCP SDK handles all the protocol details.

NOTE: You do NOT need to run this file manually.
The agent (03_agent.py) launches it automatically as a subprocess.
============================================================
"""

from mcp.server.fastmcp import FastMCP
import weaviate
# MetadataQuery is needed to request distance scores from Weaviate.
# Without it, obj.metadata.distance would be None.
from weaviate.classes.query import MetadataQuery
import json
import os
import glob

# ── Initialize the MCP server ────────────────────────────
mcp = FastMCP(
    name="email-assistant",
    instructions=(
        "MCP server for email management. Provides tools to "
        "list, read, and reply to emails, with semantic template "
        "search powered by Weaviate."
    )
)

# Paths to our email directories
INBOX_DIR = "emails/inbox"
DRAFTS_DIR = "emails/drafts"


# ══════════════════════════════════════════════════════════
#  TOOL 1: LIST EMAILS
# ══════════════════════════════════════════════════════════

@mcp.tool()
def list_emails() -> str:
    """
    Lists all emails in the inbox folder.
    Returns a summary of each email (id, sender, subject, date).
    This is typically the first tool the agent calls to see
    what needs to be processed.
    """
    emails = []

    # Read all JSON files from the inbox directory, sorted by filename
    for filepath in sorted(glob.glob(f"{INBOX_DIR}/*.json")):
        with open(filepath, "r", encoding="utf-8") as f:
            email = json.load(f)
            # Only return summary fields, not the full body
            emails.append({
                "id": email["id"],
                "from": email["from"],
                "subject": email["subject"],
                "date": email["date"],
                "read": email.get("read", False)
            })

    return json.dumps(emails, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════
#  TOOL 2: READ A SPECIFIC EMAIL
# ══════════════════════════════════════════════════════════

@mcp.tool()
def read_email(email_id: str) -> str:
    """
    Reads the full content of a specific email by its ID.
    Returns all fields including the complete body text.

    Args:
        email_id: The email identifier (e.g., "email_001")
    """
    filepath = f"{INBOX_DIR}/{email_id}.json"

    if not os.path.exists(filepath):
        return json.dumps({
            "error": f"Email '{email_id}' not found in inbox"
        })

    with open(filepath, "r", encoding="utf-8") as f:
        email = json.load(f)

    return json.dumps(email, ensure_ascii=False, indent=2)


# ══════════════════════════════════════════════════════════
#  TOOL 3: SEARCH REPLY TEMPLATES IN WEAVIATE
# ══════════════════════════════════════════════════════════

@mcp.tool()
def search_templates(query: str, limit: int = 2) -> str:
    """
    Performs a semantic search in Weaviate to find the most
    relevant email reply templates.

    Args:
        query: Natural language description or email content
        limit: Maximum number of results (default: 2)
    """
    client = weaviate.connect_to_local()
    try:
        collection = client.collections.get("EmailTemplate")

        results = collection.query.near_text(
            query=query,
            limit=limit,
            return_metadata=MetadataQuery(distance=True)
        )

        templates = []
        for obj in results.objects:
            templates.append({
                "category": obj.properties.get("category", ""),
                "title": obj.properties.get("title", ""),
                "template": obj.properties.get("template", ""),
                "tone": obj.properties.get("tone", ""),
                "distance": obj.metadata.distance
            })

        return json.dumps(templates, ensure_ascii=False, indent=2)

    finally:
        client.close()


# ══════════════════════════════════════════════════════════
#  TOOL 4: SAVE A DRAFT REPLY (with template traceability)
# ══════════════════════════════════════════════════════════

@mcp.tool()
def save_draft(
    email_id: str,
    to: str,
    subject: str,
    body: str,
    template_category: str = "",
    template_title: str = "",
    template_tone: str = "",
    template_distance: float = -1.0,
    template_body: str = ""
) -> str:
    """
    Saves a draft reply as a JSON file, including full traceability
    of which Weaviate template was used to generate it.

    This is important for:
    - Auditing: knowing WHY the agent replied a certain way
    - Debugging: checking if Weaviate found the right template
    - Improving: adjusting templates if replies aren't good enough

    Args:
        email_id: The ID of the original email being replied to
        to: The recipient's email address
        subject: The reply subject line
        body: The full reply body text
        template_category: Category of the matched template (e.g., "complaint")
        template_title: Title of the matched template
        template_tone: Recommended tone from the template
        template_distance: Semantic distance (lower = better match)
        template_body: The original template text used as inspiration
    """
    os.makedirs(DRAFTS_DIR, exist_ok=True)

    # ── Build the draft with full traceability ────────────
    draft = {
        # The reply itself
        "reply": {
            "in_reply_to": email_id,
            "to": to,
            "subject": subject,
            "body": body
        },

        # Which template was used and why
        # This lets you trace exactly how the reply was generated
        "template_used": {
            "category": template_category,
            "title": template_title,
            "tone": template_tone,
            "distance": template_distance,
            "template_text": template_body
        }
    }

    filepath = f"{DRAFTS_DIR}/reply_{email_id}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(draft, f, ensure_ascii=False, indent=2)

    return json.dumps({
        "status": "success",
        "message": f"Draft saved to {filepath}",
        "template_used": template_title
    }, ensure_ascii=False)


# ══════════════════════════════════════════════════════════
#  MCP RESOURCE: Inbox statistics
# ══════════════════════════════════════════════════════════

@mcp.resource("email://stats")
def get_stats() -> str:
    """Returns statistics about the inbox and drafts folders."""
    inbox_count = len(glob.glob(f"{INBOX_DIR}/*.json"))
    drafts_count = len(glob.glob(f"{DRAFTS_DIR}/*.json"))
    return json.dumps({
        "inbox_emails": inbox_count,
        "draft_replies": drafts_count
    })


if __name__ == "__main__":
    mcp.run()