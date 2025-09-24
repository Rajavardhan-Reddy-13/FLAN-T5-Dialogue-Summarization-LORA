# 🧠 Dialogue Summarization using FLAN-T5 and Parameter-Efficient Fine-Tuning (LoRA)

This project focuses on training a lightweight and efficient **summarization model** using **FLAN-T5** and **LoRA (Low-Rank Adaptation)**. The goal is to enable a pretrained language model to generate **concise and high-quality summaries of human conversations** from the **DialogSum** dataset — while using minimal computational resources via **PEFT (Parameter-Efficient Fine-Tuning)**.

---

## 📌 Project Goal

To fine-tune a pretrained sequence-to-sequence language model (FLAN-T5) for dialogue summarization using LoRA, which allows us to update only a small subset of model parameters, making training faster and cheaper.

---

## 📚 Dataset

### 🔹 **DialogSum**
- Source: Hugging Face Datasets
- Description: Real-world human dialogues paired with human-written summaries.
- Columns used:
  - `dialogue`: The input conversation
  - `summary`: The expected human-written summary

Example:
```
Dialogue:
A: Hi, I’d like to book a hotel in downtown Chicago for next weekend.  
B: Sure, any budget in mind?  
A: Under $150 would be great.

Summary:
User requests a hotel booking in downtown Chicago for under $150 for next weekend.
```

---

## 🧠 Model Used

- **Model:** `google/flan-t5-small`
- **Type:** Sequence-to-Sequence (encoder-decoder)
- **Tokenizer:** FLAN-T5 tokenizer from Hugging Face
- **Framework:** PyTorch + Hugging Face Transformers

---

## 🔧 Fine-Tuning Method: LoRA (Low-Rank Adaptation)

Instead of updating all the weights of the model (which is expensive), we use **LoRA adapters** to train only small matrices injected into specific attention components.

### 🔹 LoRA Configuration Used:
- `r = 32` → Rank of LoRA matrices
- `alpha = 32` → Scaling factor
- `dropout = 0.05`
- `target_modules = ["q", "v"]` → Applied to attention layers
- `bias = "none"`

---

## 🚀 Implementation Steps

### ✅ 1. Install Required Libraries

```bash
pip install datasets transformers evaluate peft trl
```

### ✅ 2. Load Dataset and Model

- Load `DialogSum` from Hugging Face Datasets
- Load `flan-t5-small` as the base model and tokenizer

### ✅ 3. Preprocess the Dataset

- Format each dialogue as:
  ```
  Summarize the following conversation.

  [dialogue text]

  Summary:
  ```
- Tokenize both the input and the expected summary
- Remove unnecessary columns like ID, topic, etc.

### ✅ 4. Apply LoRA

- Inject LoRA into the FLAN-T5 model using PEFT:
  ```python
  from peft import get_peft_model, LoraConfig, TaskType
  ```

### ✅ 5. Train the Model

- Use Hugging Face’s `Trainer` API
- Configured for 1 epoch and 100 steps (for testing)
- Logs training progress every 5 steps

### ✅ 6. Save the Fine-Tuned Model

- Saves the adapter weights, tokenizer, and base model

### ✅ 7. Evaluate the Model

- Compare summary from:
  - The original model
  - The fine-tuned LoRA model
- Use real test examples from DialogSum

---

## ✅ Example Output

**Prompt:**
```
A: I’m planning to travel next month and need a travel insurance policy.  
B: Certainly! I can help with that. What kind of coverage are you looking for?
```

**Ground Truth Summary:**  
```
User inquires about travel insurance for an upcoming trip.
```

**FLAN-T5 (before fine-tuning):**  
```
User wants to travel.
```

**FLAN-T5 + LoRA (after fine-tuning):**  
```
User is seeking travel insurance for a trip next month.
```

✅ Shows how LoRA improves understanding and summarization without training the entire model.

---

## 🛠️ Technologies Used

- **Python 3.10+**
- **Google Colab** – Development and training environment
- **PyTorch** – Core deep learning framework
- **Hugging Face Libraries:**
  - `transformers` – Pretrained models and tokenizers
  - `datasets` – Easy access to DialogSum
  - `peft` – Parameter-efficient fine-tuning with LoRA
  - `trl` – (Installed, not used in this part)

---

## 📊 Performance Insights

- **Trainable Parameters**: ~0.6% of the model’s total parameters (due to LoRA)
- **Resource Usage**: Can be trained on free-tier Google Colab
- **Training Time**: ~5–10 minutes for 100 steps (demo run)

---

## 📈 Future Improvements

- Train for more epochs for better accuracy
- Use ROUGE or BLEU scores for evaluation
- Try larger models like `flan-t5-base` with GPU support
- Deploy model using Gradio or Hugging Face Spaces

---

## 🧾 References

- 🔗 Hugging Face Transformers: [https://huggingface.co/transformers](https://huggingface.co/transformers)
- 🔗 PEFT LoRA Docs: [https://huggingface.co/docs/peft/index](https://huggingface.co/docs/peft/index)
- 🔗 Dataset: [https://huggingface.co/datasets/knkarthick/dialogsum](https://huggingface.co/datasets/knkarthick/dialogsum)
- 🔗 YouTube Tutorial (PPO Overview): [https://www.youtube.com/watch?v=qGyFrqc34yc](https://www.youtube.com/watch?v=qGyFrqc34yc)
- 🔗 GitHub Starter Code: [https://github.com/hkproj/rlhf-ppo](https://github.com/hkproj/rlhf-ppo)
- 🔗 Hugging Face LoRA Example: [https://github.com/huggingface/trl/blob/main/examples/peft/peft_training_seq2seq.ipynb](https://github.com/huggingface/trl/blob/main/examples/peft/peft_training_seq2seq.ipynb)

---
