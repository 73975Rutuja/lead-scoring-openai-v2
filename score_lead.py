# score_lead.py

import os
import json
from openai import OpenAI

def main():
    # 1. Initialize client with provided OPENAI_API_KEY
    api_key = os.environ.get("OPENAI_API_KEY")
    if not api_key:
        raise RuntimeError("OPENAI_API_KEY environment variable is not set.")
    client = OpenAI(api_key=api_key)

    # 2. Define dummy lead JSON
    lead = {
        "id": "lead_12345",
        "name": "Jane Doe",
        "email": "jane.doe@example.com",
        "company": "Acme Corp",
        "company_size": 120,
        "industry": "SaaS",
        "job_title": "VP of Marketing",
        "country": "United States",
        "annual_revenue": 25000000,
        "lead_source": "Website Demo Request",
        "pages_viewed": 7,
        "time_on_site_seconds": 430,
        "emails_opened": 3,
        "emails_clicked": 1,
        "last_activity": "2026-01-15T10:23:00Z",
        "product_interest": "AI email personalization",
        "budget": "20000-50000",
        "buying_timeline": "1-3 months",
        "notes": "Very interested in piloting AI for outbound campaigns this quarter."
    }

    lead_json_str = json.dumps(lead)

    # 3. Call OpenAI with JSON mode
    response = client.chat.completions.create(
        model="gpt-4o",  # or "gpt-4-turbo"
        response_format={"type": "json_object"},
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a B2B lead scoring engine for a SaaS company that sells "
                    "AI systems for email personalization, lead scoring, and chatbot intelligence. "
                    "Score the quality and readiness of the lead on a 0-100 scale, where 0 is a very poor lead "
                    "and 100 is an extremely high-intent, ideal customer profile. "
                    "Consider: company size, industry fit, role/title, engagement (pages viewed, time on site, "
                    "emails opened/clicked), budget, buying timeline, and any notes. "
                    "Return ONLY a valid JSON object with this exact schema and nothing else: "
                    "{ \"score\": <integer between 0 and 100>, "
                    "\"reasoning\": \"<short explanation of why you gave this score>\" }."
                ),
            },
            {
                "role": "user",
                "content": (
                    "Here is the lead JSON object. Analyze it and respond with the JSON score object only:\n\n"
                    f"{lead_json_str}"
                ),
            },
        ],
        temperature=0.2,
    )

    # 4. Extract and print the JSON response
    content = response.choices[0].message.content

    # content should be a JSON string; parse to validate
    result = json.loads(content)

    # Ensure it has the required fields
    score = result.get("score")
    reasoning = result.get("reasoning")

    # Basic validation
    if not isinstance(score, int) or not (0 <= score <= 100):
        raise ValueError("Model returned an invalid score (must be 0-100 integer).")

    if not isinstance(reasoning, str):
        raise ValueError("Model returned an invalid reasoning string.")

    # Print strict JSON to stdout
    print(json.dumps({"score": score, "reasoning": reasoning}, ensure_ascii=False))

if __name__ == "__main__":
    main()
