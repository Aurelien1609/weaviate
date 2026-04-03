# 03_agent.py
"""
============================================================
AI EMAIL AGENT — 100% Offline
============================================================
This is the "brain" of the system. It orchestrates everything:

  1. Connects to the MCP server (which provides the tools)
     → The MCP server (02_mcp_server.py) is launched AUTOMATICALLY
       as a subprocess — you don't need to start it yourself.

  2. Lists all unread emails using the MCP list_emails tool

  3. For each email:
     a. Reads the full email content (MCP: read_email)
     b. Searches Weaviate for the best reply template
        (MCP: search_templates → Weaviate semantic search)
     c. Sends the email + template to Ollama (local LLM)
        to generate a personalized, context-aware reply
     d. Saves the draft reply (MCP: save_draft)

  4. Prints a summary of all processed emails

USAGE:
  Just run:  python 03_agent.py
  (Make sure Weaviate is running and 01_setup.py has been executed)

KEY DESIGN DECISIONS:
- Ollama (local) instead of OpenAI → 100% offline, \$0 cost
- MCP decouples the agent from the tools → swappable components
- Weaviate for template search → semantic matching, not keywords
- The LLM generates the final reply → natural, personalized language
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

# The local LLM model to use.
# "mistral" is a good default — 7B parameters, strong English,
# fast enough on most modern laptops (even without GPU).
# Alternatives you can try: "llama3", "phi3", "gemma2"
OLLAMA_MODEL = "mistral"

# System prompt that defines the agent's behavior and personality.
# This is sent to the LLM with every request.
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

# MCP server configuration.
# This tells the MCP client HOW to start the server process.
# The client will spawn "python 02_mcp_server.py" as a subprocess
# and communicate with it over stdin/stdout using JSON-RPC.
# You do NOT need to run 02_mcp_server.py manually!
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

    The MCP protocol returns results as a list of content objects.
    For our text-based tools, the result is always in
    content[0].text as a JSON string, so we parse it here.

    Args:
        session: The active MCP client session
        name: The name of the tool to call (e.g., "list_emails")
        args: Dictionary of arguments to pass to the tool

    Returns:
        The parsed JSON response (usually a dict or list)
    """
    result = await session.call_tool(name, args or {})
    return json.loads(result.content[0].text)


def generate_reply(email: dict, templates: list) -> str:
    """
    Uses the local Ollama LLM to generate a personalized email reply.

    This is where the magic happens:
    - The email provides the CONTEXT (who wrote, what they want)
    - The template provides the STRUCTURE (how to reply to this type)
    - The LLM combines both to produce a natural, personalized reply

    Args:
        email: The full email dict (from, subject, body, etc.)
        templates: List of matching templates from Weaviate

    Returns:
        The generated reply text as a string
    """

    # Build the template context section.
    # Only included if Weaviate found a matching template.
    template_section = ""
    if templates:
        best = templates[0]  # Use the closest semantic match
        template_section = f"""
── SUGGESTED REPLY TEMPLATE ──
Category: {best['category']}
Recommended tone: {best['tone']}
Template:
{best['template']}
"""

    # Build the full prompt for the LLM.
    # We give it the original email + the best matching template
    # and ask it to write a personalized reply.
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

    # Call Ollama — this runs 100% locally, no internet needed.
    # The model processes the prompt and generates a response.
    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt}
        ],
        options={
            "temperature": 0.7,  # Some creativity, but not too wild
            "num_predict": 500  # Max tokens to generate
        }
    )

    # Extract the generated text from Ollama's response
    return response["message"]["content"]


# ══════════════════════════════════════════════════════════
#  MAIN AGENT LOOP
# ══════════════════════════════════════════════════════════

async def run_agent():
    """
    The main agent workflow.

    This function:
    1. Connects to the MCP server (starts it as a subprocess)
    2. Discovers available tools via MCP protocol
    3. Processes each email through the full pipeline
    4. Saves draft replies for human review
    """

    print("=" * 70)
    print("🤖  AI EMAIL AGENT — 100% OFFLINE")
    print(f"    LLM: Ollama ({OLLAMA_MODEL}) | DB: Weaviate | Protocol: MCP")
    print("=" * 70)

    # ── Connect to the MCP server ─────────────────────────
    # stdio_client() starts 02_mcp_server.py as a subprocess
    # and creates a bidirectional communication channel.
    # The "async with" ensures clean shutdown when we're done.
    async with stdio_client(SERVER_PARAMS) as (read, write):
        async with ClientSession(read, write) as session:

            # Initialize the MCP session (protocol handshake).
            # This is where the client and server agree on
            # capabilities and protocol version.
            await session.initialize()

            # ── Discover available tools ──────────────────
            # The agent asks the server "what tools do you offer?"
            # This is a key MCP concept: dynamic tool discovery.
            # The agent doesn't need to know in advance what tools exist.
            tools_response = await session.list_tools()
            tool_names = [t.name for t in tools_response.tools]
            print(f"\n🔧 MCP tools available: {', '.join(tool_names)}")

            # ── Step 1: List all emails ───────────────────
            # First, we get an overview of what's in the inbox.
            print("\n📬 Fetching inbox...")
            emails = await call_tool(session, "list_emails")
            print(f"   → {len(emails)} emails found\n")

            # ── Step 2: Process each email ────────────────
            # For each email, we go through the full pipeline:
            # read → search template → generate reply → save draft
            for i, email_summary in enumerate(emails, 1):
                eid = email_summary["id"]

                # Print a header for this email
                print("─" * 70)
                print(f"📧 EMAIL {i}/{len(emails)}: {email_summary['subject']}")
                print(f"   From: {email_summary['from']}")
                print(f"   Date: {email_summary['date']}")
                print("─" * 70)

                # ── 2a: Read the full email content ───────
                # We need the complete body to understand what
                # the sender is asking for.
                print("   📖 Reading full email...")
                full_email = await call_tool(
                    session,
                    "read_email",
                    {"email_id": eid}
                )

                # ── 2b: Search for matching templates ─────
                # We send the subject + first 200 chars of the body
                # to Weaviate as a semantic search query.
                # Weaviate converts this to a vector and finds the
                # template whose meaning is closest.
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

                # Show which template was found.
                # We handle the case where distance might be None
                # (defensive programming — should not happen with
                # our fixed server, but better safe than sorry).
                if templates:
                    best = templates[0]
                    dist = best.get("distance")
                    dist_str = f"{dist:.4f}" if dist is not None else "N/A"
                    print(
                        f"   📋 Best match: \"{best['title']}\" "
                        f"(category: {best['category']}, "
                        f"distance: {dist_str})"
                    )

                # ── 2c: Generate reply with Ollama ────────
                # This is where the LLM takes over.
                # It reads the email, looks at the template,
                # and writes a natural, personalized response.
                # This runs 100% locally via Ollama.
                print(f"   🧠 Generating reply with {OLLAMA_MODEL}...")
                reply_text = generate_reply(full_email, templates)

                # ── 2d: Save the draft ────────────────────
                # The agent saves the reply as a draft file.
                # A human can review and edit it before sending.
                # In production, this could save to Gmail drafts, etc.
                print("   💾 Saving draft...")
                save_result = await call_tool(
                    session,
                    "save_draft",
                    {
                        "email_id": eid,
                        "to": full_email["from"],
                        "subject": f"Re: {full_email['subject']}",
                        "body": reply_text
                    }
                )

                # ── 2e: Display the generated reply ───────
                print(f"\n   ✅ {save_result['message']}")
                print(f"\n   ┌─── GENERATED REPLY {'─' * 45}")
                for line in reply_text.split('\n'):
                    print(f"   │ {line}")
                print(f"   └{'─' * 65}\n")

            # ── Summary ───────────────────────────────────
            print("=" * 70)
            print(f"🎉 DONE — {len(emails)} emails processed")
            print(f"📁 Draft replies saved in: emails/drafts/")
            print("=" * 70)

            # Show all generated draft files
            print("\n📂 Generated files:")
            for f in sorted(glob.glob("emails/drafts/*.json")):
                print(f"   → {f}")


# ══════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════

if __name__ == "__main__":

    # ── Pre-flight check: verify Ollama is running ────────
    # Before starting the agent, we make sure:
    #   1. Ollama is running (ollama serve)
    #   2. The required model is downloaded (ollama pull mistral)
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

    # ── Launch the agent ──────────────────────────────────
    # asyncio.run() starts the async event loop and runs
    # our agent until all emails are processed.
    asyncio.run(run_agent())