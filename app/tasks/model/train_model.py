from transformers import (
    AutoTokenizer,
    AutoModelForQuestionAnswering,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
)
from torch.utils.data import Dataset
import torch
import os
from app.database import SessionLocal, Page

class QADataset(Dataset):
    def __init__(self, data, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.examples = data
        self.max_length = max_length

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, idx):
        item = self.examples[idx]
        encoding = self.tokenizer(
            item["question"],
            item["context"],
            truncation="only_second",
            padding="max_length",
            max_length=self.max_length,
            return_offsets_mapping=True,
            return_tensors="pt"
        )

        # Простейшее сопоставление ответа
        answer = item["answers"]["text"]
        start_char = item["answers"]["answer_start"]

        offsets = encoding["offset_mapping"][0]
        input_ids = encoding["input_ids"][0]
        cls_index = input_ids.tolist().index(self.tokenizer.cls_token_id)

        start_token = end_token = cls_index
        for idx, (start, end) in enumerate(offsets):
            if start <= start_char < end:
                start_token = idx
            if start < start_char + len(answer) <= end:
                end_token = idx
                break

        encoding = {k: v.squeeze(0) for k, v in encoding.items()}
        encoding["start_positions"] = torch.tensor(start_token)
        encoding["end_positions"] = torch.tensor(end_token)
        del encoding["offset_mapping"]

        return encoding

def load_qa_data_from_db():
    db = SessionLocal()
    pages = db.query(Page).filter(Page.content != None).all()
    db.close()

    dataset = []
    for page in pages:
        context = page.content.strip()
        question = "О чём этот текст?"
        answer_text = context[:50]
        dataset.append({
            "context": context,
            "question": question,
            "answers": {"text": answer_text, "answer_start": 0}
        })

    return dataset

def train_local_qa_model():
    model_dir = "./trained_qa_model"
    if os.path.exists(model_dir):
        print("Trained QA model found. Loading...")
        tokenizer = AutoTokenizer.from_pretrained(model_dir)
        model = AutoModelForQuestionAnswering.from_pretrained(model_dir)
        return tokenizer, model

    print("No QA model found. Starting training...")
    model_name = "distilbert-base-cased-distilled-squad"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForQuestionAnswering.from_pretrained(model_name)

    raw_data = load_qa_data_from_db()
    dataset = QADataset(raw_data, tokenizer)
    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_args = TrainingArguments(
        output_dir="./qa_checkpoints",
        per_device_train_batch_size=2,
        num_train_epochs=2,
        logging_steps=10,
        save_steps=50,
        evaluation_strategy="no",
        report_to="none"
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=dataset,
        tokenizer=tokenizer,
        data_collator=data_collator
    )

    trainer.train()
    model.save_pretrained(model_dir)
    tokenizer.save_pretrained(model_dir)

    return tokenizer, model

if __name__ == "__main__":
    train_local_qa_model()
