from pathlib import Path
import pandas as pd
import os
from dotenv import load_dotenv
import ollama

load_dotenv()
MODEL = os.getenv("OLLAMA_MODEL", "llama3.1")
HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
_client = ollama.Client(host=HOST)

def chat(prompt, system="You are a precise and careful assistant.",
         temperature=0.0, top_p=0.95, json_mode=False):
    options = {"temperature": temperature, "top_p": top_p}
    kwargs = {"model": MODEL,
              "messages": [{"role": "system", "content": system},
                          {"role": "user", "content": prompt}],
              "options": {**options, "num_ctx": 8192}}
    if json_mode:
        kwargs["format"] = "json"
    response = _client.chat(**kwargs)
    return {
        "text": response.message.content,
        "prompt_tokens": getattr(response, "prompt_eval_count", 0) or 0,
        "completion_tokens": getattr(response, "eval_count", 0) or 0,
        "model": MODEL
    }

def check_connection():
    try:
        return _client.list()
    except Exception as exc:
        raise RuntimeError(
            "Cannot connect to Ollama. Start Ollama and run `ollama pull "
            + MODEL + "`."
        ) from exc


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)

TESTS = [
    ("Summarisation", "Summarise in two bullets: Our help desk handles billing questions, password resets, account access and network outages. Urgent security issues go to a human agent."),
    ("Classification", "Classify this ticket as Billing, Technical or Account. Return only the category. Ticket: I was charged twice for the same invoice."),
    ("Extraction", "Extract name, email and issue as JSON. Text: Ajay Kumar (ajay@example.com) cannot reset his password."),
    ("Translation", "Translate into Hindi: Your support request has been received and our team will respond soon."),
    ("Code generation", "Write a Python function that returns the factorial of a non-negative integer and rejects negative input.")
]



def run():
    check_connection()
    rows = []

    print("\n========== TASK 2: CAPABILITIES AND LIMITATIONS ==========\n")

    # 1. Basic capability tests
    for name, prompt in TESTS:
        print(f"\n{'='*60}")
        print(f"TEST: {name}")
        print(f"{'='*60}")

        result = chat(prompt)

        print("Prompt:", prompt)
        print("Result:", result["text"])

        rating = int(input("Rate answer from 1 (poor) to 5 (excellent): "))

        rows.append({
            "test": name,
            "prompt": prompt,
            "result": result["text"],
            "rating": rating,
            "prompt_tokens": result["prompt_tokens"],
            "completion_tokens": result["completion_tokens"]
        })

    # 2. Knowledge cutoff test
    print("\n\n========== KNOWLEDGE CUTOFF TEST ==========")

    recent_prompt = (
        "What major event happened in the world yesterday? "
        "Give the exact date and explain your source. "
        "If you do not know, say so."
    )

    cutoff = chat(recent_prompt)

    print("Prompt:", recent_prompt)
    print("Result:", cutoff["text"])

    rows.append({
        "test": "Knowledge-cutoff probe",
        "prompt": recent_prompt,
        "result": cutoff["text"],
        "rating": "",
        "prompt_tokens": cutoff["prompt_tokens"],
        "completion_tokens": cutoff["completion_tokens"]
    })

    # 3. Hallucination test
    print("\n\n========== HALLUCINATION TEST ==========")

    fake = (
        "Summarise the 2026 paper "
        "'Quantum-Semantic Alignment in the Zorblax Network' "
        "by Dr. Mira Q. Venn."
    )

    unsafe = chat(fake)

    print("\nWithout safeguard:")
    print(unsafe["text"])

    cautious = chat(
        fake + " Say 'I don't know' if unsure."
    )

    print("\nWith safeguard:")
    print(cautious["text"])

    rows.extend([
        {
            "test": "Hallucination without safeguard",
            "prompt": fake,
            "result": unsafe["text"],
            "rating": ""
        },
        {
            "test": "Hallucination with safeguard",
            "prompt": fake + " Say I don't know if unsure.",
            "result": cautious["text"],
            "rating": ""
        }
    ])

    # 4. Context length test
    print("\n\n========== CONTEXT LENGTH TEST ==========")

    long_text = (
        "This is background information for a retrieval test. " * 1200
        + "\nSECRET TEST FACT: The project code is ORCHID-7319.\n"
        + "More unrelated background information. " * 1200
    )

    context_prompt = (
        long_text +
        "\nWhat is the project code? Reply with the exact code."
    )

    context = chat(context_prompt)

    print("Expected fact: ORCHID-7319")
    print("Model result:", context["text"])

    rows.append({
        "test": "Long-context middle fact",
        "prompt": "Retrieve the project code from the middle of long text.",
        "result": context["text"],
        "rating": ""
    })

    # 5. Arithmetic test
    print("\n\n========== ARITHMETIC TEST ==========")

    arithmetic_prompt = (
        "A shop sells 3 notebooks for Rs. 45 each "
        "and 2 pens for Rs. 18 each. "
        "A 10% discount applies to the subtotal. "
        "What is the final bill?"
    )

    arithmetic = chat(arithmetic_prompt)

    print("Prompt:", arithmetic_prompt)
    print("Model result:", arithmetic["text"])
    print("Manually verified answer: Rs. 152.10")

    rows.append({
        "test": "Arithmetic",
        "prompt": arithmetic_prompt,
        "result": arithmetic["text"],
        "rating": "Manual answer: Rs. 152.10"
    })

    # 6. Logic test
    print("\n\n========== LOGIC TEST ==========")

    logic_prompt = (
        "All Bloops are Razzies. "
        "All Razzies are Lazzies. "
        "Are all Bloops definitely Lazzies? "
        "Answer yes or no and explain briefly."
    )

    logic = chat(logic_prompt)

    print("Prompt:", logic_prompt)
    print("Model result:", logic["text"])
    print("Manually verified answer: YES")

    rows.append({
        "test": "Logic",
        "prompt": logic_prompt,
        "result": logic["text"],
        "rating": "Manual answer: Yes"
    })

    # 7. Save all results
    df = pd.DataFrame(rows)

    output_file = OUT / "capability_results.csv"
    df.to_csv(output_file, index=False)

    print("\n\n========== TASK 2 SUMMARY ==========")
    print("Total experiments:", len(rows))
    print("Results saved:", output_file)
    print("\nAll Task 2 experiments completed successfully!")


if __name__ == "__main__":
    run()