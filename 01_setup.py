# 01_setup.py
"""
============================================================
SETUP SCRIPT
============================================================
This script does two things:
  1. Creates realistic test emails as JSON files in emails/inbox/
  2. Populates Weaviate with email reply templates that the AI
     agent will later retrieve using semantic search.

Run this ONCE before starting the agent.
============================================================
"""

import json
import os
import weaviate
from weaviate.classes.config import Configure, Property, DataType
# We need MetadataQuery to request distance scores from Weaviate.
# By default, the Weaviate v4 client does NOT return metadata
# like distance — you must explicitly ask for it.
from weaviate.classes.query import MetadataQuery


# ══════════════════════════════════════════════════════════
#  PART 1: CREATE TEST EMAILS
# ══════════════════════════════════════════════════════════
# We simulate a realistic inbox with 5 different types of emails:
#   - A pricing/quote request (sales lead)
#   - A technical support issue (bug report)
#   - A job application (HR/recruitment)
#   - A partnership proposal (business development)
#   - An angry customer complaint (customer service)

EMAILS = [
    {
        "id": "email_001",
        "from": "john.smith@techplus.com",
        "to": "sales@company.com",
        "subject": "Request for pricing on your SaaS platform",
        "body": """Hi there,

My name is John Smith, CTO at TechPlus Inc. We're a mid-size company 
with about 200 employees, and we're currently evaluating document 
management solutions for our engineering team.

Could you please send me your pricing details for:
- An enterprise license for 50 users
- Onboarding and team training
- Annual maintenance and support plan

We're looking to kick off the project in Q2 2025, so timing is 
fairly flexible at this point.

I'd also appreciate any case studies you might have from similar 
companies in the tech sector.

Best regards,
John Smith
CTO - TechPlus Inc.""",
        "date": "2025-01-15T09:30:00",
        "read": False
    },
    {
        "id": "email_002",
        "from": "mary.jones@datacorp.io",
        "to": "support@company.com",
        "subject": "Cannot log in - 403 Forbidden error",
        "body": """Hello Support Team,

Since this morning, I've been unable to access your platform.
Every time I try to log in with my usual credentials, I get a 
"403 - Access Forbidden" error message.

Here's what I've already tried:
- Resetting my password via the "Forgot password" link
- Clearing my browser cache and cookies
- Using a different browser (Chrome, Firefox, Edge)
- Trying from a different network (home WiFi + mobile hotspot)

None of these worked. This is quite urgent because I have a client 
presentation tomorrow morning and all my reports are stored on 
your platform.

My account email is: mary.jones@datacorp.io
Company: DataCorp
Plan: Enterprise

Please help ASAP.

Thanks,
Mary Jones
Project Manager - DataCorp""",
        "date": "2025-01-15T10:45:00",
        "read": False
    },
    {
        "id": "email_003",
        "from": "peter.wilson@gmail.com",
        "to": "careers@company.com",
        "subject": "Application for Senior Python Developer position",
        "body": """Dear Hiring Manager,

I'm writing to express my interest in the Senior Python Developer 
position posted on your careers page last week.

I'm a software engineer with 6 years of experience specializing in 
Python backend development and machine learning infrastructure.

Key qualifications:
- MSc in Computer Science from MIT (2018)
- 6 years of professional Python experience
- Strong background in FastAPI, Django, and Flask
- Experience with PostgreSQL, MongoDB, Redis, and Weaviate
- Proficient with Docker, Kubernetes, and AWS/GCP
- Published 2 papers on applied NLP at ACL conferences

I'm currently based in San Francisco and open to both remote and 
hybrid work arrangements. I'm available to start within 2 weeks 
of an offer.

My resume and portfolio are attached. I'd welcome the opportunity 
to discuss how my skills align with your team's needs.

Best regards,
Peter Wilson""",
        "date": "2025-01-15T14:20:00",
        "read": False
    },
    {
        "id": "email_004",
        "from": "sophie.chen@innovatai.com",
        "to": "partnerships@company.com",
        "subject": "Strategic partnership opportunity in AI",
        "body": """Hello,

I'm Sophie Chen, VP of Business Development at InnovatAI.

We've been following your company's work in the document management 
space, and we believe there are strong synergies between our AI 
capabilities and your platform.

Specifically, we'd like to explore:
1. Integrating our AI summarization engine into your platform
2. Joint go-to-market for enterprise clients
3. Shared R&D on retrieval-augmented generation (RAG)

We've already partnered with 3 companies in adjacent markets and 
seen 40% revenue uplift within the first year.

Would you be available for a 45-minute call the week of January 27th?
I'm flexible on timing — we can do video call or meet in person 
if you're in the New York area.

Looking forward to connecting.

Best,
Sophie Chen
VP Business Development - InnovatAI""",
        "date": "2025-01-15T16:00:00",
        "read": False
    },
    {
        "id": "email_005",
        "from": "angry.customer@example.com",
        "to": "complaints@company.com",
        "subject": "URGENT - Extremely disappointed with your service",
        "body": """To whom it may concern,

I am writing to express my EXTREME dissatisfaction with your service.

It has now been THREE WEEKS since I placed order #ORD-2024-5678, 
and I have yet to receive my delivery. This is completely unacceptable.

Here's a timeline of my frustrating experience:
- Jan 2: Placed order, received confirmation email
- Jan 8: No shipping notification, contacted support via chat
- Jan 10: Called support, was put on hold for 45 minutes
- Jan 12: Sent email to support, got an auto-reply
- Jan 15: Still nothing. No tracking number. No update.

I have called your customer service FOUR times, and each time I get 
transferred from one department to another with zero resolution.

If I don't receive a satisfactory response within 48 hours, I will:
1. Demand a full refund plus compensation for wasted time
2. File a complaint with the Better Business Bureau
3. Leave detailed negative reviews on every platform I can find
4. Dispute the charge with my credit card company

I expect an IMMEDIATE response with a concrete resolution plan.

Thomas Brown
Order #ORD-2024-5678""",
        "date": "2025-01-15T17:30:00",
        "read": False
    }
]

# ── Create the directory structure ────────────────────────
# We store emails as simple JSON files to keep things easy.
# In a real app, this could be an IMAP connection or Gmail API.
os.makedirs("emails/inbox", exist_ok=True)
os.makedirs("emails/drafts", exist_ok=True)

# ── Write each email to a JSON file ──────────────────────
for email in EMAILS:
    filepath = f"emails/inbox/{email['id']}.json"
    with open(filepath, "w", encoding="utf-8") as f:
        json.dump(email, f, ensure_ascii=False, indent=2)

print(f"📨 {len(EMAILS)} test emails created in emails/inbox/")


# ══════════════════════════════════════════════════════════
#  PART 2: POPULATE WEAVIATE WITH REPLY TEMPLATES
# ══════════════════════════════════════════════════════════
# These templates serve as a "knowledge base" for the agent.
# When the agent reads an email, it will search Weaviate to find
# the most semantically similar template, then use it as a
# starting point to generate a personalized reply.
#
# WHY WEAVIATE?
# Instead of hard-coding "if subject contains 'price' → use template X",
# we use semantic search. This means the agent can find the right
# template even if the email uses unexpected wording.

TEMPLATES = [
    {
        "category": "pricing_request",
        "title": "Reply to a pricing or quote request",
        "template": """Dear {name},

Thank you for your interest in our services.

I'd be happy to provide you with detailed pricing information tailored 
to your specific needs. We offer several plans designed for teams of 
various sizes.

I'd love to schedule a quick call to better understand your requirements 
and put together a customized proposal for you.

Could you share a few time slots that work for you this week?

Best regards,
The Sales Team""",
        "tone": "professional, warm, and commercial",
        "keywords": "pricing price quote cost license subscription plan enterprise"
    },
    {
        "category": "technical_support",
        "title": "Reply to a technical issue or bug report",
        "template": """Hi {name},

Thank you for reporting this issue. I completely understand how frustrating 
this must be, especially when you're on a deadline.

Our technical team has been notified and is actively investigating.
In the meantime, here are a few things you can try:
- [Suggested workaround steps]

I'll personally keep you updated on the progress. You should hear back 
from us within 24 hours at most.

If the issue persists, don't hesitate to reply directly to this email.

Best regards,
The Support Team""",
        "tone": "empathetic, reassuring, and technical",
        "keywords": "error bug issue login access crash problem broken 403 500 password"
    },
    {
        "category": "job_application",
        "title": "Acknowledgment of a job application",
        "template": """Dear {name},

Thank you for applying for the {position} role at our company. We truly 
appreciate your interest in joining our team.

We've received your application and our hiring team will carefully review 
your qualifications. We'll be in touch within the next two weeks with 
an update on next steps.

In the meantime, feel free to reach out if you have any questions.

Best regards,
The Human Resources Team""",
        "tone": "professional, warm, and encouraging",
        "keywords": "application resume CV job position hire candidate experience developer engineer"
    },
    {
        "category": "partnership",
        "title": "Reply to a partnership or meeting proposal",
        "template": """Dear {name},

Thank you for reaching out. We're always excited to explore collaborations 
that create mutual value.

Your proposal is very interesting and aligns well with our strategic 
direction. I'd love to set up an initial call to discuss this further.

Here are a few slots that work on our end: [available times]

Looking forward to the conversation.

Best regards,
The Management Team""",
        "tone": "professional, open, and enthusiastic",
        "keywords": "partnership collaboration meeting synergy joint venture alliance proposal"
    },
    {
        "category": "complaint",
        "title": "Reply to an angry customer complaint",
        "template": """Dear {name},

I want to sincerely apologize for the experience you've described. 
This falls well below the standard of service we strive to provide, 
and I completely understand your frustration.

I have personally taken ownership of your case (Reference: {ref}) 
and here are the immediate actions we're taking:

1. [Immediate corrective action]
2. [Proposed compensation]
3. [Preventive measure to ensure this doesn't happen again]

You will hear back from me directly within 24 hours with a full resolution.

Again, I am truly sorry for the inconvenience.

Sincerely,
Head of Customer Experience""",
        "tone": "deeply empathetic, apologetic, and solution-oriented",
        "keywords": "complaint angry disappointed frustrated refund unacceptable urgent delay shipping order"
    },
    {
        "category": "general_inquiry",
        "title": "General reply to an information request",
        "template": """Dear {name},

Thank you for reaching out to us.

Regarding your inquiry, here is the information I can share:
[Relevant details]

Please don't hesitate to contact us if you have any further questions.
We're happy to help.

Best regards,
The Team""",
        "tone": "professional and informative",
        "keywords": "information question inquiry request details help"
    }
]


# ── Connect to Weaviate ──────────────────────────────────
# connect_to_local() connects to localhost:8080 by default.
# This is where our Docker container is running.
client = weaviate.connect_to_local()
print(f"\n✅ Connected to Weaviate | ready={client.is_ready()}")

# ── Clean up: delete the collection if it already exists ─
# This lets us re-run the setup script without errors.
if client.collections.exists("EmailTemplate"):
    client.collections.delete("EmailTemplate")
    print("🗑️  Existing 'EmailTemplate' collection deleted")

# ── Create the collection ────────────────────────────────
# A "collection" in Weaviate is like a table in SQL.
# We configure it to use our local transformer model for
# automatic vectorization — every object we insert will
# be converted to a vector embedding automatically.
collection = client.collections.create(
    name="EmailTemplate",
    # This tells Weaviate to use the local transformer container
    # to generate embeddings (no API key needed!)
    vectorizer_config=Configure.Vectorizer.text2vec_transformers(),
    properties=[
        Property(name="category",  data_type=DataType.TEXT),
        Property(name="title",     data_type=DataType.TEXT),
        Property(name="template",  data_type=DataType.TEXT),
        Property(name="tone",      data_type=DataType.TEXT),
        Property(name="keywords",  data_type=DataType.TEXT),
    ]
)
print("📦 Collection 'EmailTemplate' created")

# ── Insert the templates ─────────────────────────────────
# When we insert each template, Weaviate automatically:
#   1. Concatenates all text properties
#   2. Sends the text to the transformer model
#   3. Gets back a vector embedding (384 dimensions)
#   4. Stores both the original data AND the vector
templates_collection = client.collections.get("EmailTemplate")

for tpl in TEMPLATES:
    templates_collection.data.insert(tpl)

print(f"📝 {len(TEMPLATES)} reply templates inserted into Weaviate")

# ── Quick test: semantic search ──────────────────────────
# Let's verify that Weaviate can find the right template
# using natural language (not keyword matching!)
# We pass return_metadata=MetadataQuery(distance=True) to get
# the distance score back — without this, distance is None.
print("\n🔍 Test search: 'angry customer shipping delay'")
results = templates_collection.query.near_text(
    query="angry customer shipping delay",
    limit=2,
    return_metadata=MetadataQuery(distance=True)
)
for obj in results.objects:
    dist = obj.metadata.distance
    print(f"   → {obj.properties['title']} ({obj.properties['category']}) "
          f"[distance: {dist:.4f}]")

print("\n🔍 Test search: 'cannot access the platform error message'")
results = templates_collection.query.near_text(
    query="cannot access the platform error message",
    limit=2,
    return_metadata=MetadataQuery(distance=True)
)
for obj in results.objects:
    dist = obj.metadata.distance
    print(f"   → {obj.properties['title']} ({obj.properties['category']}) "
          f"[distance: {dist:.4f}]")

# ── Close the connection ─────────────────────────────────
client.close()
print("\n✅ Setup complete! You can now run the agent with: python 03_agent.py")