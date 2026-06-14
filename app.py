import gradio as gr
from src.query import load_vector_store, build_qa_chain, query

vector_store = load_vector_store()
qa_chain = build_qa_chain(vector_store)

def answer_question(question: str) -> str:
    if not question.strip():
        return "Please enter a question."
    result = query(question, qa_chain)
    sources = "\n".join(set(result["sources"]))
    return f"{result['answer']}\n\n---\nSources:\n{sources}"

with gr.Blocks(title="AI Document Intelligence") as demo:
    gr.Markdown("# AI Document Intelligence\nAsk questions about your uploaded documents.")

    with gr.Row():
        question_box = gr.Textbox(
            label="Your question",
            placeholder="e.g. What are the admission requirements?",
            lines=2,
        )

    submit_btn = gr.Button("Ask", variant="primary")
    answer_box = gr.Textbox(label="Answer", lines=6, interactive=False)

    submit_btn.click(fn=answer_question, inputs=question_box, outputs=answer_box)
    question_box.submit(fn=answer_question, inputs=question_box, outputs=answer_box)

if __name__ == "__main__":
    demo.launch()
