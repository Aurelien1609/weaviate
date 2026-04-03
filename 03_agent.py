# 03_agent.py
"""
============================================================
AI EMAIL AGENT — 100% Offline
============================================================
This is the "brain" of the system. It orchestrates everything:

  1. Connects to the MCP server (launched automatically as subprocess)
  2. Lists all unread emails using the MCP list_emails tool
  3. For each email:
     a. Reads the full email content (MCP: read_email)
     b. Searches Weaviate for the best reply template
        (MCP: search_templates → Weaviate semantic search)
     c. Sends the email + template to Ollama (local LLM)
        to generate a personalized, context-aware reply
     d. Saves the draft reply WITH the template used (MCP: save_draft)
  4. Prints a summary of all processed emails

USAGE:
  Just run:  python 03_agent.py
============================================================
"""

import asyncio
import json
import glob
import ollama
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client

# ══════════════════════════════════════════════════════════
#  CONFIGURATION
# ══════════════════════════════════════════════════════════

OLLAMA_MODEL = "mistral"

SYSTEM_PROMPT = """You are a professional email assistant that drafts replies to incoming emails.

RULES:
- Always write in clear, professional English
- Adapt the tone to match the context (empathetic for complaints, 
  warm for sales leads, professional for applications, etc.)
- Personalize the reply using the sender's name and specific details 
  from their email
- Keep replies between 5-15 lines — concise but thorough
- Sign off with an appropriate team name (Sales Team, Support Team, 
  HR Team, etc.)
- Do NOT use placeholders like {name} or [xxx] — write the final text
- Do NOT include the subject line in your response — just the body

You will receive:
1. The original email (full content)
2. A suggested reply template (found via semantic search)

Your job: Write the final personalized reply, inspired by the template 
but customized for the specific email. Return ONLY the reply text."""

# The agent will launch 02_mcp_server.py automatically
SERVER_PARAMS = StdioServerParameters(
    command="python",
    args=["02_mcp_server.py"]
)


# ══════════════════════════════════════════════════════════
#  HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════

async def call_tool(session: ClientSession, name: str, args: dict = None):
    """
    Helper to call an MCP tool and parse the JSON response.
    """
    result = await session.call_tool(name, args or {})
    return json.loads(result.content[0].text)


def generate_reply(email: dict, templates: list) -> str:
    """
    Uses the local Ollama LLM to generate a personalized email reply.

    The email provides CONTEXT, the template provides STRUCTURE,
    and the LLM combines both into a natural, personalized reply.
    """

    # Build the template context section
    template_section = ""
    if templates:
        best = templates[0]
        template_section = f"""
── SUGGESTED REPLY TEMPLATE ──
Category: {best['category']}
Recommended tone: {best['tone']}
Template:
{best['template']}
"""

    user_prompt = f"""
── ORIGINAL EMAIL TO REPLY TO ──
From: {email['from']}
Subject: {email['subject']}
Date: {email['date']}

Body:
{email['body']}

{template_section}

── YOUR TASK ──
Write a professional, personalized reply to this email.
Use the template as inspiration but adapt it to the specific content.
"""

    # Call Ollama — 100% local, no internet needed
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        options={
            "temperature": 0.7,
            "num_predict": 500
        }
    )

    return response["message"]["content"]


# ══════════════════════════════════════════════════════════
#  MAIN AGENT LOOP
# ══════════════════════════════════════════════════════════

async def run_agent():
    """
    The main agent workflow.
    Processes each email and saves drafts with full template traceability.
    """

    print("=" * 70)
    print("🤖  AI EMAIL AGENT — 100% OFFLINE")
    print(f"    LLM: Ollama ({OLLAMA_MODEL}) | DB: Weaviate | Protocol: MCP")
    print("=" * 70)

    async with stdio_client(SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:
            await session.initialize()

            # ── Discover available tools ──────────────────
            tools_response = await session.list_tools()
            tool_names = [t.name for t in tools_response.tools]
            print(f"\n🔧 MCP tools available: {', '.join(tool_names)}")

            # ── Step 1: List all emails ───────────────────
            print("\n📬 Fetching inbox...")
            emails = await call_tool(session, "list_emails")
            print(f"   → {len(emails)} emails found\n")

            # ── Step 2: Process each email ────────────────
            for i, email_summary in enumerate(emails, 1):
                eid = email_summary["id"]

                print("─" * 70)
                print(f"📧 EMAIL {i}/{len(emails)}: {email_summary['subject']}")
                print(f"   From: {email_summary['from']}")
                print(f"   Date: {email_summary['date']}")
                print("─" * 70)

                # ── 2a: Read the full email ───────────────
                print("   📖 Reading full email...")
                full_email = await call_tool(
                    session, "read_email", {"email_id": eid}
                )

                # ── 2b: Search Weaviate for templates ─────
                search_query = (
                    full_email["subject"] + " " +
                    full_email["body"][:200]
                )
                print("   🔍 Searching Weaviate for reply templates...")
                templates = await call_tool(
                    session,
                    "search_templates",
                    {"query": search_query, "limit": 2}
                )

                # Display which template was matched
                # We also store the best template info for later
                best_template = None
                if templates:
                    best_template = templates[0]
                    dist = best_template.get("distance")
                    dist_str = f"{dist:.4f}" if dist is not None else "N/A"
                    print(
                        f"   📋 Best match: \"{best_template['title']}\" "
                        f"(category: {best_template['category']}, "
                        f"distance: {dist_str})"
                    )

                # ── 2c: Generate reply with Ollama ────────
                print(f"   🧠 Generating reply with {OLLAMA_MODEL}...")
                reply_text = generate_reply(full_email, templates)

                # ── 2d: Save the draft WITH template info ─
                # This is the key change: we now pass all the
                # template metadata to save_draft so it gets
                # stored in the JSON file for traceability.
                print("   💾 Saving draft (with template trace)...")

                # Build the save_draft arguments
                # Include template info if Weaviate found a match
                save_args = {
                    "email_id": eid,
                    "to": full_email["from"],
                    "subject": f"Re: {full_email['subject']}",
                    "body": reply_text,
                }

                # Add template traceability if we found one
                if best_template:
                    save_args["template_category"] = best_template.get("category", "")
                    save_args["template_title"] = best_template.get("title", "")
                    save_args["template_tone"] = best_template.get("tone", "")
                    save_args["template_distance"] = best_template.get("distance", -1.0)
                    save_args["template_body"] = best_template.get("template", "")

                save_result = await call_tool(session, "save_draft", save_args)

                # ── 2e: Display the results ───────────────
                print(f"\n   ✅ {save_result['message']}")

                # Show which template was used
                if best_template:
                    print(f"\n   ┌─── TEMPLATE USED {'─' * 47}")
                    print(f"   │ 📂 Category: {best_template['category']}")
                    print(f"   │ 📄 Title:    {best_template['title']}")
                    print(f"   │ 🎭 Tone:     {best_template['tone']}")
                    dist = best_template.get('distance')
                    dist_str = f"{dist:.4f}" if dist is not None else "N/A"
                    print(f"   │ 🎯 Distance: {dist_str}")
                    print(f"   └{'─' * 65}")

                # Show the generated reply
                print(f"\n   ┌─── GENERATED REPLY {'─' * 45}")
                for line in reply_text.split('\n'):
                    print(f"   │ {line}")
                print(f"   └{'─' * 65}\n")

            # ── Summary ───────────────────────────────────
            print("=" * 70)
            print(f"🎉 DONE — {len(emails)} emails processed")
            print(f"📁 Draft replies saved in: emails/drafts/")
            print("=" * 70)

            print("\n📂 Generated files:")
            for f in sorted(glob.glob("emails/drafts/*.json")):
                print(f"   → {f}")


# ══════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":

    # Pre-flight check: verify Ollama is running
    try:
        models = ollama.list()
        available = [m.model for m in models.models]

        if not any(OLLAMA_MODEL in m for m in available):
            print(f"❌ Model '{OLLAMA_MODEL}' not found in Ollama.")
            print(f"   Available models: {available}")
            print(f"   → Run: ollama pull {OLLAMA_MODEL}")
            exit(1)

        print(f"✅ Ollama OK — model '{OLLAMA_MODEL}' is available")
    except Exception as e:
        print(f"❌ Cannot connect to Ollama: {e}")
        print("   → Make sure Ollama is running: ollama serve")
        exit(1)

    asyncio.run(run_agent())