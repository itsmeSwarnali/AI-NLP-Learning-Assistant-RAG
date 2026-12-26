from pathlib import Path
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


class IntentClassifier:
    def __init__(self):
        self.model_path = (
            Path(__file__).resolve().parent.parent
            / "models"
            / "intent_classifier"
        )

        self.model = None
        self.tokenizer = None

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

        self.id2label = {
            0: "concept_explanation",
            1: "code_help",
            2: "project_guidance",
            3: "career_cv",
            4: "general_chat",
            5: "unknown"
        }

        # Load trained model if available
        if self.model_path.is_dir():
            try:
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path
                )

                self.model = AutoModelForSequenceClassification.from_pretrained(
                    self.model_path
                )

                self.model.to(self.device)
                self.model.eval()

                labels = getattr(self.model.config, "id2label", None)

                if labels:
                    self.id2label = {
                        int(k): v for k, v in labels.items()
                    }

            except (OSError, ValueError) as e:
                print(f"Model loading failed: {e}")
                self.model = None
                self.tokenizer = None

        if self.model is None:
            print("Using keyword-based intent classification.")

    def fallback_predict(self, text):
        text = text.lower()

        if any(word in text for word in [
            "code", "python", "error", "bug",
            "debug", "traceback"
        ]):
            return "code_help", 0.70

        if any(word in text for word in [
            "project", "build", "app",
            "github", "streamlit"
        ]):
            return "project_guidance", 0.70

        if any(word in text for word in [
            "job", "cv", "resume",
            "career", "internship"
        ]):
            return "career_cv", 0.70

        if text.strip() in [
            "hi", "hello", "hey",
            "good morning", "good night"
        ]:
            return "general_chat", 0.70

        return "concept_explanation", 0.60

    def predict(self, text):

        # Use fallback if trained model is unavailable
        if self.model is None:
            return self.fallback_predict(text)

        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=128
        )

        inputs.pop("token_type_ids", None)

        inputs = {
            key: value.to(self.device)
            for key, value in inputs.items()
        }

        with torch.no_grad():
            outputs = self.model(**inputs)

        probs = torch.softmax(outputs.logits, dim=1)

        confidence_tensor, predicted_class_tensor = torch.max(
            probs, dim=1
        )

        predicted_class = int(predicted_class_tensor.item())
        confidence = float(confidence_tensor.item())

        intent = self.id2label.get(
            predicted_class, "concept_explanation"
        )

        return intent, confidence