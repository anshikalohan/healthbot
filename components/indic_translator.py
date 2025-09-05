# Hindi -> English translator as a custom Rasa NLU component
import re
import torch
from typing import Any, Dict, Text
from rasa.nlu.components import Component
from rasa.nlu.training_data.message import Message
from rasa.shared.nlu.constants import TEXT
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")

class IndicToEnglishTranslator(Component):
    name = "IndicToEnglishTranslator"
    provides = [TEXT]
    requires = []
    defaults = {
        "model_name": "ai4bharat/indictrans2-indic-en-200M"
    }
    language_list = None

    def __init__(self, component_config: Dict[Text, Any] = None) -> None:
        super().__init__(component_config)
        model_name = (component_config or {}).get("model_name", self.defaults["model_name"])
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(model_name, trust_remote_code=True)
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.model.to(self.device)

    def _hi_to_en(self, text: Text) -> Text:
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True, max_length=256).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                forced_bos_token_id=self.tokenizer.get_lang_id("en"),
                max_length=256
            )
        return self.tokenizer.batch_decode(outputs, skip_special_tokens=True)[0]

    def process(self, message: Message, **kwargs: Any) -> None:
        txt = message.get(TEXT)
        if not txt:
            return
        # Only translate if Hindi (Devanagari) characters are present
        if DEVANAGARI_RE.search(txt):
            translated = self._hi_to_en(txt)
            # Replace message text so downstream NLU sees English
            message.set(TEXT, translated, add_to_output=False)
