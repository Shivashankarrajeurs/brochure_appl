from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
from bs4 import BeautifulSoup
import json
import google.generativeai as genai
from urllib.parse import urljoin
from dotenv import load_dotenv
import os

app = Flask(__name__)
CORS(app)  


genai.configure(api_key=os.getenv("GEMINI_API_KEY"))
MODEL = "gemini-1.5-flash"

HEADERS = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                  "AppleWebKit/537.36 (KHTML, like Gecko) "
                  "Chrome/115.0 Safari/537.36"
}



class Website:
    def __init__(self, url):
        self.url = url
        try:
            response = requests.get(url, headers=HEADERS, timeout=10)
            response.raise_for_status()
            self.soup = BeautifulSoup(response.text, "html.parser")
        except requests.exceptions.RequestException as e:
            print(f"❌ Failed to fetch {url}: {e}")
            self.soup = BeautifulSoup("", "html.parser")

        # collect and clean links immediately
        self.links = self._extract_links()

    def _extract_links(self):
        links = []
        for a in self.soup.find_all("a", href=True):
            href = a["href"].strip()

            # skip junk links
            if (
                href.startswith("#")
                or href.lower().startswith("javascript:")
                or href.lower().startswith("mailto:")
                or href.lower().startswith("tel:")
            ):
                continue

            # make absolute
            full_url = urljoin(self.url, href)
            if full_url.startswith("http"):
                links.append(full_url)

        return list(set(links))  # remove duplicates

    def get_contents(self, max_links=3):
        """Fetch content from main page + a few child links"""
        content = self.soup.get_text(" ", strip=True) + "\n"

        for link in self.links[:max_links]:  # limit to avoid overload
            try:
                resp = requests.get(link, headers=HEADERS, timeout=10)
                resp.raise_for_status()
                soup = BeautifulSoup(resp.text, "html.parser")
                content += soup.get_text(" ", strip=True) + "\n"
            except requests.exceptions.RequestException as e:
                print(f"⚠️ Skipping {link}: {e}")
                continue

        return content


# ---- Link filtering prompt ----
link_system_prompt = (
    "You are provided with a list of links found on a webpage. "
    "Decide which links are most relevant to include in a brochure about the company, "
    "such as About, Company, or Careers/Jobs pages.\n"
    "Respond ONLY in JSON like this:\n"
    "{\n"
    '    "links": [\n'
    '        {"type": "about page", "url": "https://full.url/about"},\n'
    '        {"type": "careers page", "url": "https://full.url/careers"}\n'
    "    ]\n"
    "}"
)

def get_links_user_prompt(website):
    return (
        f"Here is the list of links on the website of {website.url}.\n"
        "Please decide which of these are relevant for a company brochure.\n"
        "Do not include Terms, Privacy, or email links.\n"
        "Links:\n" + "\n".join(website.links)
    )

def get_links(url):
    website = Website(url)
    if not website.links:
        return {"links": []}

    prompt = f"{link_system_prompt}\n\n{get_links_user_prompt(website)}"
    model = genai.GenerativeModel(MODEL)
    response = model.generate_content(
        prompt,
        generation_config=genai.GenerationConfig(
            response_mime_type="application/json"
        )
    )
    try:
        return json.loads(response.text)
    except json.JSONDecodeError:
        return {"links": []}


def get_all_details(url):
    base_site = Website(url)
    result = "Landing page:\n" + base_site.get_contents()

    links = get_links(url)
    for link in links.get("links", []):
        try:
            result += f"\n\n{link['type']}\n"
            result += Website(link["url"]).get_contents()
        except Exception as e:
            print(f"⚠️ Skipping {link['url']}: {e}")
            continue
    return result


# ---- Brochure prompt ----
system_prompt = (
    "You are an assistant that analyzes company websites and creates a short brochure "
    "for prospective customers, investors, and recruits. "
    "Respond ONLY in well-structured HTML with Bootstrap classes (cards, rows, headings, paragraphs, lists). "
    "Do not include <html>, <head>, or <body> tags, only the inside content."
)

def get_brochure_user_prompt(company_name, url):
    user_prompt = (
        f"You are looking at a company called: {company_name}\n"
        f"Here are the contents of its landing page and other relevant pages:\n"
        f"{get_all_details(url)}"
    )
    return user_prompt[:5000]  # keep under token limit


# ---- Flask endpoint ----
@app.route("/brochure", methods=["POST"])
def brochure():
    data = request.get_json()
    company_name = data.get("company_name")
    url = data.get("url")

    prompt = f"{system_prompt}\n\n{get_brochure_user_prompt(company_name, url)}"
    model = genai.GenerativeModel(MODEL)

    try:
        response = model.generate_content(prompt)
        raw_text = response.text.strip().replace("```html", "").replace("```", "")
        return jsonify({"brochure": raw_text})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
