import os
import re
import requests
from bs4 import BeautifulSoup
import xml.etree.ElementTree as ET
from sqlalchemy.orm import Session
from sentence_transformers import SentenceTransformer
from datetime import datetime
from app.tasks.data_processing.text_processing import clean_text, split_into_chunks, enrich_and_embed
from app.database import Page, SessionLocal, init_db


SITE_URL = os.environ.get("SITE_URL", "")

def parse_sitemap(sitemap_url):
    response = requests.get(sitemap_url)
    sitemap = ET.fromstring(response.content)
    namespace = {'ns': 'http://www.sitemaps.org/schemas/sitemap/0.9'}
    return [url.find('ns:loc', namespace).text for url in sitemap.findall('ns:url', namespace)]

def scrape_and_store(sitemap_url):
    init_db()
    db = SessionLocal()

    try:
        urls = parse_sitemap(sitemap_url)
        for url in urls:
            print(f"Processing: {url}")
            try:
                response = requests.get(url, timeout=10)
                title, description, h1, text = clean_text(response.text)
                if not text.strip():
                    continue

                chunks = list(split_into_chunks(text))
                chunk = chunks[0]
                full_text, embedding = enrich_and_embed(url, title, description, h1, chunk)

                page = Page(
                    url=url,
                    title=title,
                    content=full_text,
                    embedding=embedding,
                    status="parsed",
                    timestamp=datetime.utcnow()
                )
                db.merge(page)
            except Exception as e:
                db.rollback()
                print(f"Error on {url}: {e}")
        db.commit()
    finally:
        db.close()

if __name__ == "__main__":
    print("Script is running...")
    scrape_and_store(SITE_URL)
