from pathlib import Path
import json
import tiktoken
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)

TEXTS = {
    "sentence": "Large language models can help businesses automate repetitive tasks.",
    "paragraph": ("A language model processes text as tokens. It uses context to interpret "
                  "the request, predicts likely next tokens, and generates a response. "
                  "Good evaluation is necessary before deploying it in a business."),
    "page": ("Customer support teams receive questions about billing, accounts, refunds, "
             "password resets and technical problems. A support assistant can classify "
             "requests, retrieve approved knowledge and draft responses. It should not "
             "invent policy details or claim that an action was completed when it was not. "
             "Sensitive cases should be escalated to a human agent. " * 18),
    "json": json.dumps({"customer": "Asha", "issue": "payment failed",
                        "amount": 1250, "currency": "INR",
                        "history": ["tried UPI", "bank debited", "order pending"]},
                       ensure_ascii=False),
    "hindi": "कृत्रिम बुद्धिमत्ता व्यवसायों को बेहतर निर्णय लेने में मदद करती है।"
}

MODEL_COMPARISON = [
    {"Family": "GPT", "Owner": "OpenAI", "Weights": "Closed/proprietary",
     "Context window": "Varies by model; e.g. GPT-4.1: about 1.05M",
     "Strengths": "Instruction following, coding, tool use, multimodal capabilities",
     "Source": "https://developers.openai.com/api/docs/models/gpt-4.1"},
    {"Family": "Claude", "Owner": "Anthropic", "Weights": "Closed/proprietary",
     "Context window": "Varies; many current API models 200K, selected models 1M",
     "Strengths": "Long-document analysis, writing, coding and careful instruction following",
     "Source": "https://platform.claude.com/docs/en/build-with-claude/context-windows"},
    {"Family": "Llama", "Owner": "Meta", "Weights": "Open-weight (license conditions apply)",
     "Context window": "Varies by release; Llama 4 Scout advertises up to 10M",
     "Strengths": "Self-hosting, customization, research and multimodal use",
     "Source": "https://ai.meta.com/blog/llama-4-multimodal-intelligence/"},
    {"Family": "Gemini", "Owner": "Google", "Weights": "Closed/proprietary",
     "Context window": "Varies by model; check the selected model's current specification",
     "Strengths": "Multimodal input, long-context workflows and Google ecosystem integration",
     "Source": "https://ai.google.dev/gemini-api/docs/models"}
]

def estimate_cost(input_tokens, output_tokens, price_in, price_out):
    return (input_tokens / 1_000_000) * price_in + (output_tokens / 1_000_000) * price_out

def main():
    enc = tiktoken.get_encoding("cl100k_base")
    rows = []
    for name, text in TEXTS.items():
        tokens = len(enc.encode(text))
        words = len(text.split())
        rows.append({"text_type": name, "words": words, "tokens": tokens,
                     "words_per_token": round(words / tokens, 3) if tokens else 0,
                     "fits_8k": tokens <= 8000, "fits_128k": tokens <= 128000})
    pd.DataFrame(rows).to_csv(OUT / "token_counts.csv", index=False)
    pd.DataFrame(MODEL_COMPARISON).to_csv(OUT / "model_comparison.csv", index=False)

    chats_per_day = 1000
    input_per_chat, output_per_chat = 1500, 400
    monthly_input = chats_per_day * input_per_chat * 30
    monthly_output = chats_per_day * output_per_chat * 30
    # Illustrative GPT-4.1-mini API rates; update rates from official pricing before use.
    monthly_cost = estimate_cost(monthly_input, monthly_output, 0.40, 1.60)
    summary = {
        "chats_per_day": chats_per_day, "days": 30,
        "monthly_input_tokens": monthly_input,
        "monthly_output_tokens": monthly_output,
        "illustrative_prices_usd_per_1m": {"input": 0.40, "output": 1.60},
        "estimated_monthly_cost_usd": round(monthly_cost, 2),
        "estimated_monthly_cost_inr": monthly_cost*92.86,
    }

    (OUT / "cost_calculation.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(pd.DataFrame(rows).to_string(index=False))
    print("\nMonthly estimate:", json.dumps(summary, indent=2))

if __name__ == "__main__":
    main()