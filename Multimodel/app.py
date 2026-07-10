import os
import time
import gradio as gr
from dotenv import load_dotenv
from google import genai
from google.genai import types

# Load variables from .env file into environment
load_dotenv()

client = genai.Client(api_key=os.environ.get("GEMINI_API_KEY"))
MODEL = "gemini-2.5-flash"


def upload_file(path: str):
   
    file_obj = client.files.upload(file=path)
    while file_obj.state.name == "PROCESSING":
        time.sleep(2)
        file_obj = client.files.get(name=file_obj.name)
    if file_obj.state.name == "FAILED":
        raise ValueError(f"File processing failed for {path}")
    return file_obj


def run_multimodal(prompt_text, image_file, video_file, audio_file):
    """Called by Gradio when the user clicks Submit."""
    if not os.environ.get("GEMINI_API_KEY"):
        return "❌ GEMINI_API_KEY environment variable is not set."

    if not prompt_text and not image_file and not video_file and not audio_file:
        return "⚠️ Please provide at least a text prompt or one file."

    contents = []

    try:
        if image_file is not None:
            contents.append(upload_file(image_file))

        if video_file is not None:
            contents.append(upload_file(video_file))

        if audio_file is not None:
            contents.append(upload_file(audio_file))

        # Text prompt (fallback if empty but files are given)
        contents.append(prompt_text if prompt_text else "Describe the provided content.")

        response = client.models.generate_content(
            model=MODEL,
            contents=contents,
            config=types.GenerateContentConfig(
                temperature=0.4,
                max_output_tokens=1024,
            ),
        )
        return response.text

    except Exception as e:
        return f"❌ Error: {str(e)}"

with gr.Blocks(title="Multimodal AI (Gemini)") as demo:
    gr.Markdown("# 🧠 Multimodal AI Demo\nUpload any combination of **text, image, video, and audio** — Gemini analyzes them together.")

    with gr.Row():
        with gr.Column():
            prompt_input = gr.Textbox(
                label="Text Prompt",
                placeholder="e.g. Describe what's happening across all the files I provided.",
                lines=3,
            )
            image_input = gr.Image(label="Image (optional)", type="filepath")
            video_input = gr.Video(label="Video (optional)")
            audio_input = gr.Audio(label="Audio (optional)", type="filepath")
            submit_btn = gr.Button("Submit", variant="primary")

        with gr.Column():
            output_box = gr.Textbox(label="Gemini's Response", lines=20)

    submit_btn.click(
        fn=run_multimodal,
        inputs=[prompt_input, image_input, video_input, audio_input],
        outputs=output_box,
    )

if __name__ == "__main__":
    demo.launch()