"""Extract structured fields (problem/solution/industry/customer) from each company via LLM."""

import json
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

import os
from openai import AzureOpenAI

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
SAVE_EVERY = 200

EXTRACT_PROMPT = """\
Given this company:
Name: {name}
Summary: {one_liner}
Description: {long_description}

Extract and return ONLY valid JSON with these four keys:
{{
  "problem": "one sentence — what problem does this company solve",
  "solution": "one sentence — what is the product or technology",
  "industry": "2-4 words — domain or vertical (e.g. Fintech, Healthcare AI, Developer Tools)",
  "customer": "one sentence — who uses this (e.g. SMBs, enterprise hospitals, developers)"
}}

If a field cannot be determined, use an empty string. Output ONLY the JSON object."""


def main():
    companies_path = DATA_DIR / "companies.json"
    if not companies_path.exists():
        print(f"No {companies_path} found. Run a full ingest first.")
        sys.exit(1)

    with open(companies_path) as f:
        companies: list[dict] = json.load(f)

    already = sum(1 for c in companies if c.get("_problem"))
    remaining = sum(1 for c in companies if not c.get("_problem"))
    print(f"Total: {len(companies)} | Already enriched: {already} | Remaining: {remaining}")

    if remaining == 0:
        print("All companies already enriched. Nothing to do.")
        return

    client = AzureOpenAI(
        api_key=os.environ["AZURE_EXTRACTION_API_KEY"],
        azure_endpoint=os.environ["AZURE_EXTRACTION_ENDPOINT"],
        api_version=os.environ.get("AZURE_EXTRACTION_API_VERSION", "2025-04-01-preview"),
    )
    deployment = os.environ.get("AZURE_EXTRACTION_DEPLOYMENT", "gpt-5.2")

    enriched_count = 0
    errors = 0

    for idx, company in enumerate(companies):
        if company.get("_problem"):
            continue

        name = company.get("name", "Unknown")
        one_liner = company.get("one_liner") or ""
        long_desc = company.get("long_description") or ""

        if not one_liner and not long_desc:
            company["_problem"] = ""
            company["_solution"] = ""
            company["_industry"] = ""
            company["_customer"] = ""
            enriched_count += 1
            continue

        prompt = EXTRACT_PROMPT.format(
            name=name,
            one_liner=one_liner,
            long_description=long_desc[:800],
        )

        try:
            resp = client.chat.completions.create(
                model=deployment,
                messages=[{"role": "user", "content": prompt}],
                response_format={"type": "json_object"},
                max_completion_tokens=250,
            )
            raw = resp.choices[0].message.content.strip()
            parsed = json.loads(raw)
            company["_problem"] = parsed.get("problem", "")
            company["_solution"] = parsed.get("solution", "")
            company["_industry"] = parsed.get("industry", "")
            company["_customer"] = parsed.get("customer", "")
        except Exception as e:
            errors += 1
            print(f"  !! Error on [{idx}] {name}: {e}")
            company["_problem"] = company.get("one_liner", "")
            company["_solution"] = ""
            company["_industry"] = ""
            company["_customer"] = ""

        enriched_count += 1

        if enriched_count % 50 == 0:
            print(f"  Enriched {enriched_count}/{remaining} (errors: {errors})")

        if enriched_count % SAVE_EVERY == 0:
            with open(companies_path, "w") as f:
                json.dump(companies, f, separators=(",", ":"))
            print(f"  [checkpoint] Saved progress at {enriched_count}/{remaining}")

    with open(companies_path, "w") as f:
        json.dump(companies, f, separators=(",", ":"))
    print(f"\nDone! Enriched {enriched_count} companies ({errors} errors)")
    print(f"Saved to {companies_path}")


if __name__ == "__main__":
    main()
