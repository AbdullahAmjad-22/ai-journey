import numpy as np
from sentence_transformers import SentenceTransformer
from math_primitives import cosine_similarity

model = SentenceTransformer("all-MiniLM-L6-v2")

faqs = [
    # Account & Login (1-10)
    "To reset your password, click 'Forgot Password' on the login screen and follow the email link.",
    "Two-factor authentication adds a 6-digit authenticator app code whenever you sign in from a new device.",
    "You can change your registered email address under Account Settings > Security > Contact Info.",
    "Accounts lock automatically for 15 minutes after five consecutive failed sign-in attempts.",
    "To permanently delete your profile and personal data, submit a request in the Privacy tab.",
    "Active login sessions can be viewed and signed out remotely from the Devices page.",
    "Usernames must be between 4 and 20 characters and cannot contain spaces or special symbols.",
    "If you did not receive the verification email, check your spam folder or whitelist our domain.",
    "Single Sign-On (SSO) is supported via Google, GitHub, and Microsoft accounts.",
    "Profile avatars accept PNG or JPG images up to 5 MB in size.",

    # Billing, Refunds & Subscriptions (11-20)
    "Refunds take 5 to 7 business days to appear on your original bank or card statement.",
    "You can cancel your monthly subscription anytime; access continues until the current billing cycle ends.",
    "Annual plans include a 20% discount compared to paying month-to-month.",
    "Download PDF tax invoices for past payments from the Billing History section.",
    "We accept Visa, Mastercard, American Express, and PayPal for recurring plans.",
    "Upgrading your tier takes effect immediately and charges only the prorated difference.",
    "Failed recurring payments are retried three times over seven days before pausing the plan.",
    "Promo codes must be applied at checkout and cannot be retroactively added to paid invoices.",
    "Educational discounts give verified university students 50% off the Pro plan.",
    "Team workspaces bill per active seat and automatically adjust when members are added or removed.",

    # Orders, Shipping & Returns (21-30)
    "Standard domestic shipping arrives within 3 to 5 business days after dispatch.",
    "Express overnight delivery is available for orders placed before 2:00 PM local time.",
    "International shipments may incur customs duties collected by your local postal carrier.",
    "Track your parcel in real time using the tracking link sent in your shipping confirmation email.",
    "Unopened items can be returned within 30 days of delivery for a full refund.",
    "If your package arrives damaged, upload photos within 48 hours for a free replacement.",
    "Shipping addresses can only be modified within one hour of placing an order.",
    "Orders over $50 qualify for free standard shipping automatically at checkout.",
    "Digital software licenses are delivered instantly to your email and dashboard upon payment.",
    "Lost packages are investigated with the courier after 7 business days past the expected delivery date.",

    # Python, Git & Local AI Development (31-40)
    "Create an isolated Python virtual environment with 'uv venv' so project dependencies never collide.",
    "Add '.env' and '.venv/' to your .gitignore file before pushing code to GitHub.",
    "If an API key is accidentally committed to Git, revoke it immediately in the provider dashboard.",
    "Run local large language models offline using Ollama and connect via localhost port 11434.",
    "Cosine similarity measures the angle between two embedding vectors rather than their raw length.",
    "Lowering softmax temperature near zero makes model token selection deterministic and focused.",
    "Cross-entropy loss penalizes confident wrong predictions logarithmically during neural network training.",
    "Use 'git switch -c branch-name' to isolate new features before opening a pull request.",
    "CPU-only PyTorch wheels save gigabytes of disk space on laptops without dedicated NVIDIA GPUs.",
    "Pre-computing document embeddings once avoids re-encoding your entire knowledge base on every query.",

    # Troubleshooting & Support (41-50)
    "Clear your browser cache and cookies if the dashboard fails to load updated data.",
    "HTTP 429 errors indicate rate limiting; wait 60 seconds or add exponential backoff to your requests.",
    "Check our real-time system status page to verify if scheduled maintenance is underway.",
    "Live chat support operates Monday through Friday from 9:00 AM to 6:00 PM.",
    "Include your request ID and operating system version when reporting a bug to engineering.",
    "Export all your workspace records as a compressed JSON or CSV archive from Data Management.",
    "API tokens expire after 90 days by default unless configured with a custom rotation policy.",
    "Webhook payloads are signed with HMAC-SHA256 so your server can verify authenticity.",
    "Dark mode follows your operating system theme automatically or can be toggled in Appearance.",
    "Offline mode caches your recent documents locally and syncs changes once internet returns."
]

print("Embedding 50 FAQ answers...")
faq_embeddings = model.encode(faqs)  # Shape: (50, 384)
print(f"Indexed {len(faqs)} FAQs ({faq_embeddings.shape}). Ready!\n")

def search(query: str, top_k: int = 3):
    query_emb = model.encode(query)
    scored = []
    for idx, faq_emb in enumerate(faq_embeddings):
        score = cosine_similarity(query_emb, faq_emb)
        scored.append((score, faqs[idx]))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored[:top_k]

# Built-in check: query shares ZERO words with FAQ #11 ("Refunds take 5 to 7 business days...")
test_query = "When will my money come back?"
print(f"--- Zero-Word-Overlap Test Query: '{test_query}' ---")
for rank, (score, answer) in enumerate(search(test_query), start=1):
    print(f"  {rank}. [{score:.3f}] {answer}")
print("-" * 55)

# Interactive query box
while True:
    user_query = input("\nAsk a question (or type 'exit'): ").strip()
    if not user_query:
        continue
    if user_query.lower() in {"exit", "quit"}:
        break

    results = search(user_query, top_k=3)
    print("\nTop 3 matches:")
    for rank, (score, answer) in enumerate(results, start=1):
        print(f"  {rank}. [{score:.3f}] {answer}")