from pathlib import Path
import csv
import sys
from contextlib import redirect_stdout
import numpy as np
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "reports"
OUT.mkdir(parents=True, exist_ok=True)


def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    exp = np.exp(x)
    return exp / np.sum(exp, axis=axis, keepdims=True)


def self_attention(x, wq, wk, wv):
    q = x @ wq
    k = x @ wk
    v = x @ wv
    scores = (q @ k.T) / np.sqrt(q.shape[-1])
    weights = softmax(scores, axis=-1)
    output = weights @ v
    return output, weights


def multi_head_attention(x, weights, output_projection):
    heads = []
    matrices = []
    for wq, wk, wv in weights:
        head, attention = self_attention(x, wq, wk, wv)
        heads.append(head)
        matrices.append(attention)
    concatenated = np.concatenate(heads, axis=-1)
    final_output = concatenated @ output_projection
    return final_output, matrices


def positional_encoding(positions=10, dimensions=8):
    pe = np.zeros((positions, dimensions))
    for pos in range(positions):
        for i in range(0, dimensions, 2):
            angle = pos / (10000 ** (i / dimensions))
            pe[pos, i] = np.sin(angle)
            if i + 1 < dimensions:
                pe[pos, i + 1] = np.cos(angle)
    return pe


def save_all_matrices(matrices, filename):
    with open(filename, "w", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            "Matrix_Name",
            "Row",
            "Column",
            "Value"
        ])
        for matrix_name, matrix in matrices.items():
            for row in range(matrix.shape[0]):
                for col in range(matrix.shape[1]):
                    writer.writerow([
                        matrix_name,
                        row,
                        col,
                        round(float(matrix[row, col]), 6)
                    ])


def huggingface_examples():
    from transformers import pipeline
    print("\n========== HUGGING FACE MODELS ==========")
    print("\nLoading BERT model...")
    fill = pipeline(
        "fill-mask",
        model="bert-base-uncased"
    )
    bert_result = fill(
        "The capital of France is [MASK]."
    )
    print("\nBERT Fill-Mask Result:")
    for result in bert_result:
        print(
            f"Word: {result['token_str']}, "
            f"Score: {result['score']:.4f}, "
            f"Sentence: {result['sequence']}"
        )

    print("\nLoading GPT-2 model...")
    gen = pipeline(
        "text-generation",
        model="gpt2"
    )
    gpt_result = gen(
        "Artificial intelligence can",
        max_new_tokens=35,
        do_sample=False,
        pad_token_id=50256
    )
    print("\nGPT-2 Text Generation Result:")
    print(gpt_result[0]["generated_text"])


    with open(
        OUT / "huggingface_models_examples.txt",
        "w",
        encoding="utf-8"
    ) as file:

        file.write("========== BERT FILL-MASK ==========\n\n")
        for result in bert_result:
            file.write(
                f"Word: {result['token_str']}\n"
                f"Score: {result['score']:.4f}\n"
                f"Sentence: {result['sequence']}\n\n"
            )
        file.write("\n========== GPT-2 TEXT GENERATION ==========\n\n")
        file.write(gpt_result[0]["generated_text"])


def main():
    rng = np.random.default_rng(42)
    x = rng.normal(size=(4, 8))
    wq, wk, wv = [
        rng.normal(size=(8, 4))
        for _ in range(3)
    ]

    output, attention = self_attention(
        x, wq, wk, wv
    )

    print("\n========== SINGLE-HEAD ATTENTION ==========")
    print("\nAttention Weights (4x4):")
    print(np.round(attention, 4))
    print("\nRow Sums:")
    print(attention.sum(axis=1))
    assert np.allclose(
        attention.sum(axis=1),
        1.0
    )

    head_weights = [
        [
            rng.normal(size=(8, 4))
            for _ in range(3)
        ]
        for _ in range(2)
    ]
    projection = rng.normal(size=(8, 8))
    multi_output, head_matrices = multi_head_attention(
        x,
        head_weights,
        projection
    )
    print("\n========== MULTI-HEAD ATTENTION ==========")
    print("\nHead 1 Attention:")
    print(np.round(head_matrices[0], 4))
    print("\nHead 2 Attention:")
    print(np.round(head_matrices[1], 4))
    print("\nMulti-Head Output Shape:")
    print(multi_output.shape)
    print("\nHead Row Sums:")

    for i, matrix in enumerate(head_matrices):
        print(
            f"Head {i + 1}:",
            matrix.sum(axis=1)
        )
        assert np.allclose(
            matrix.sum(axis=1),
            1.0
        )

    pe = positional_encoding(
        positions=10,
        dimensions=8
    )
    print("\n========== POSITIONAL ENCODING ==========")
    print("\nPositional Encoding Matrix (10x8):")
    print(np.round(pe, 4))
    plt.figure(figsize=(9, 5))
    plt.imshow(
        pe,
        aspect="auto",
        cmap="viridis"
    )
    plt.xlabel("Embedding Dimension")
    plt.ylabel("Position")
    plt.title(
        "Sinusoidal Positional Encoding "
        "(10 positions x 8 dimensions)"
    )
    plt.colorbar(label="Encoding Value")
    plt.tight_layout()
    graph_path = OUT / "Sinusoidal_positional_encoding.png"
    plt.savefig(
        graph_path,
        dpi=160
    )
    plt.show()
    plt.close()

    all_matrices = {
        "Single_Head_Attention": attention,
        "Multi_Head_1_Attention": head_matrices[0],
        "Multi_Head_2_Attention": head_matrices[1],
        "Multi_Head_Final_Output": multi_output,
        "Positional_Encoding": pe

    }
    save_all_matrices(
        all_matrices,
        OUT / "positional_encoding.csv"
    )

    try:
        huggingface_examples()
    except Exception as exc:
        error_message = (
            "Hugging Face demo could not run.\n"
            "Check internet connection and dependencies.\n\n"
            + repr(exc)
        )
        error_path = OUT / "huggingface_examples_error.txt"
        error_path.write_text(
            error_message,
            encoding="utf-8"
        )

class Tee:
    def __init__(self, *streams):
        self.streams = streams

    def write(self, message):
        for stream in self.streams:
            stream.write(message)
            stream.flush()

    def flush(self):
        for stream in self.streams:
            stream.flush()

    def isatty(self):
        return sys.__stdout__.isatty()


if __name__ == "__main__":
    output_file = OUT / "Execution_output.txt"

    with open(
        output_file,
        "w",
        encoding="utf-8"
    ) as file:

        terminal_output = Tee(
            sys.__stdout__,
            file
        )
        with redirect_stdout(terminal_output):
            print("=" * 65)
            print("TASK 3 - TRANSFORMER CONCEPTS IN CODE")

            print("=" * 65)

            main()


