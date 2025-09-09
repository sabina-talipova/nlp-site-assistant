import re
from bs4 import BeautifulSoup
from app.embedding.embedding import model

def clean_text(html: str):
    soup = BeautifulSoup(html, 'html.parser')

    for tag in soup(['script', 'style', 'noscript', 'header', 'footer', 'nav', 'form', 'aside']):
        tag.decompose()

    title = soup.title.string.strip() if soup.title and soup.title.string else ""
    description_tag = soup.find("meta", attrs={"name": "description"})
    meta_description = description_tag['content'].strip() if description_tag and description_tag.get('content') else ""

    h1 = soup.find('h1')
    h1_text = h1.get_text(strip=True) if h1 else ""

    text = soup.get_text(separator=' ', strip=True)
    text = re.sub(r'\s+', ' ', text).strip()

    return title, meta_description, h1_text, text

def split_into_chunks(text, max_words=300):
    words = text.split()
    for i in range(0, len(words), max_words):
        chunk = ' '.join(words[i:i + max_words])
        if len(chunk.split()) >= 20:
            yield chunk

def enrich_and_embed(url, title, description, h1, chunk):
    full_text = f"Title: {title}\nDescription: {description}\nH1: {h1}\nContent: {chunk}"
    embedding = model.encode([full_text])[0].tolist()
    return full_text, embedding
