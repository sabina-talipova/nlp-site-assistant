
import re
import random

from fastapi import FastAPI, Depends, Query
from sqlalchemy.orm import Session
from app.database import SessionLocal, Page, get_db
from app.embedding.embedding import model as embedding_model

from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import numpy as np
import torch
import traceback

app = FastAPI()

# tokenizer = AutoTokenizer.from_pretrained("./trained_model")
# llm_model = AutoModelForCausalLM.from_pretrained("./trained_model")
# llm_model = llm_model.to("cuda" if torch.cuda.is_available() else "cpu")
# llm_model.eval()
#
# tokenizer.pad_token = tokenizer.eos_token
# llm_model.config.pad_token_id = tokenizer.eos_token_id
#
# qa_pipeline = pipeline("text-generation", model="gpt2", tokenizer="gpt2")

# --- Получение страниц ---
@app.get("/pages/")
def get_pages(limit: int = 10, db: Session = Depends(get_db)):
    return db.query(Page).limit(limit).all()

# --- Поиск по эмбеддингам ---
@app.get("/search/")
def search_pages(q: str = Query(...), db: Session = Depends(get_db)):
    query_vec = embedding_model.encode([q])[0]
    results = []

    for page in db.query(Page).filter(Page.embedding != None).all():
        score = np.dot(page.embedding, query_vec) / (
            np.linalg.norm(page.embedding) * np.linalg.norm(query_vec)
        )
        results.append({"url": page.url, "title": page.title, "score": round(score, 4)})

    results.sort(key=lambda r: r["score"], reverse=True)
    return results[:5]

# def prepare_prompt_gpt2(context: str, question: str, tokenizer, max_length: int = 1024) -> str:
#     template = "Context: {context}\nQuestion: {question}\nAnswer:"
#     full_prompt = template.format(context=context, question=question)
#
#     tokens = tokenizer(full_prompt, return_tensors="pt")["input_ids"]
#     if tokens.shape[1] > max_length:
#         tokens_question = tokenizer(template.format(context="", question=question), return_tensors="pt")["input_ids"]
#         question_len = tokens_question.shape[1]
#
#         max_context_len = max_length - question_len - 10  # запас токенов для ответа
#         context_tokens = tokenizer(context, return_tensors="pt")["input_ids"][0]
#         truncated_context_tokens = context_tokens[-max_context_len:]
#         truncated_context = tokenizer.decode(truncated_context_tokens, skip_special_tokens=True)
#         truncated_prompt = template.format(context=truncated_context, question=question)
#         return truncated_prompt
#     return full_prompt

# Загружаем один раз при старте
tokenizer = AutoTokenizer.from_pretrained("gpt2")
model = AutoModelForCausalLM.from_pretrained("gpt2")
qa_pipeline = pipeline("text-generation", model=model, tokenizer=tokenizer, device=0 if torch.cuda.is_available() else -1)


def prepare_prompt_gpt2(context: str, question: str, tokenizer) -> str:
    return f"Context:\n{context}\n\nQuestion: {question}\nAnswer:"

@app.get("/ask/")
def ask(q: str = Query(...), db: Session = Depends(get_db)):
    try:
        query_vec = embedding_model.encode([q])[0]
        scored_pages = []

        for page in db.query(Page).filter(Page.embedding != None).all():
            score = np.dot(page.embedding, query_vec) / (
                np.linalg.norm(page.embedding) * np.linalg.norm(query_vec)
            )
            scored_pages.append((score, page))

        scored_pages.sort(key=lambda x: x[0], reverse=True)
        top_pages = scored_pages[:3]

        if not top_pages:
            return {"answer": "Контекст не найден.", "sources": []}

        context = "\n\n".join([page.content[:1000] for _, page in top_pages])
        prompt = prepare_prompt_gpt2(context, q, tokenizer)

        outputs = qa_pipeline(
            prompt,
            max_new_tokens=150,
            do_sample=False,
            top_k=50,
            top_p=0.9,
            temperature=0.7,
            pad_token_id=tokenizer.eos_token_id
        )

        answer = outputs[0]['generated_text'].replace(prompt, "").strip()

        return {
            "answer": answer,
            "sources": [page.url for _, page in top_pages]
        }

    except Exception as e:
        print("❌ Ошибка при генерации ответа:", e)
        traceback.print_exc()
        return {"error": str(e)}

# @app.get("/ask/")
# def ask(q: str = Query(...), db: Session = Depends(get_db)):
#     try:
#         query_vec = embedding_model.encode([q])[0]
#         scored_pages = []
#
#         for page in db.query(Page).filter(Page.embedding != None).all():
#             score = np.dot(page.embedding, query_vec) / (
#                 np.linalg.norm(page.embedding) * np.linalg.norm(query_vec)
#             )
#             scored_pages.append((score, page))
#
#         scored_pages.sort(key=lambda x: x[0], reverse=True)
#         top_pages = scored_pages[:3]
#
#         if not top_pages:
#             return {"answer": "Контекст не найден.", "sources": []}
#
#         context = "\n\n".join([page.content[:1000] for _, page in top_pages])
#
#         # ✅ GPT-2 промпт (если вы обучали на шаблоне "Context: ... Question: ... Answer: ...")
#         prompt = f"Context: {context}\nQuestion: {q}\nAnswer:"
#
#         result = qa_pipeline(prompt, max_new_tokens=100, do_sample=True, temperature=0.7, top_p=0.9)
#
#         # Извлекаем и чистим
#         generated_text = result[0]["generated_text"]
#         answer = generated_text.replace(prompt, "").strip()
#
#         return {
#             "answer": answer,
#             "sources": [page.url for _, page in top_pages]
#         }
#
#     except Exception as e:
#         print("❌ Ошибка при генерации ответа:", e)
#         traceback.print_exc()
#         return {"error": str(e)}


# @app.get("/ask/")
# def ask(q: str = Query(...), db: Session = Depends(get_db)):
#     qa_pipeline = pipeline("text-generation", model="gpt2", tokenizer="gpt2")
#
#     prompt = "What is AI?"
#     outputs = qa_pipeline(prompt, max_length=50, do_sample=True, top_p=0.95, temperature=0.7)
#
#     print(outputs[0]['generated_text'])
#     try:
#         query_vec = embedding_model.encode([q])[0]
#         scored_pages = []
#
#         for page in db.query(Page).filter(Page.embedding != None).all():
#             score = np.dot(page.embedding, query_vec) / (
#                 np.linalg.norm(page.embedding) * np.linalg.norm(query_vec)
#             )
#             scored_pages.append((score, page))
#
#         scored_pages.sort(key=lambda x: x[0], reverse=True)
#         top_pages = scored_pages[:3]
#
#         if not top_pages:
#             return {"answer": "Контекст не найден.", "sources": []}
#
#         context = "\n\n".join([page.content[:1000] for _, page in top_pages])
#
#         prompt = prepare_prompt_gpt2(context, q, tokenizer)
#
#         print(prompt)
#
#         inputs = tokenizer(prompt, return_tensors="pt")
#         inputs = {k: v.to(llm_model.device) for k, v in inputs.items()}
#
#         with torch.no_grad():
#             output = llm_model.generate(
#                 **inputs,
#                 max_new_tokens=150,
#                 do_sample=False,
#                 top_k=50,
#                 top_p=0.9,
#                 temperature=0.7,
#                 no_repeat_ngram_size=3,
#                 pad_token_id=tokenizer.eos_token_id
#             )
#
#         answer = tokenizer.decode(output[0], skip_special_tokens=True).replace(prompt, "").strip()
#
#         return {
#             "answer": answer,
#             "sources": [page.url for _, page in top_pages]
#         }
#
#     except Exception as e:
#         print("❌ Ошибка при генерации ответа:", e)
#         traceback.print_exc()
#         return {"error": str(e)}

