import gradio as gr
import os
import base64
from io import BytesIO
from PIL import Image
import requests

# ----------------------------------------------------------------
# Helper: run the LLM call to generate narrative from user input
# ----------------------------------------------------------------
def generate_narrative(user_text):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None, "⚠️  **API key missing.** Set `OPENAI_API_KEY` in this Space's secrets to enable inference."

    from openai import OpenAI
    client = OpenAI(api_key=key)

    system_prompt = (
        "You are a folklorist and a storyteller. "
        "Given a family anecdote, a description of an old photo, or a short story, "
        "transform it into a polished, illustrated short story in the style of a folklore entry. "
        "Include a title, a narrative (2–3 paragraphs), and a reflective 'Moral or Echo' line. "
        "Write in warm, vivid English. Use Markdown formatting."
    )

    user_prompt = f"Here is the family material:\n\n{user_text}"

    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.8,
            max_tokens=800,
        )
        narrative = resp.choices[0].message.content
        return narrative, None
    except Exception as e:
        return None, f"❌  **API error:** {e}"


# ----------------------------------------------------------------
# Image generation via DALL·E 3 (prompt built from narrative)
# ----------------------------------------------------------------
def generate_illustration(narrative_text):
    key = os.getenv("OPENAI_API_KEY")
    if not key:
        return None, "⚠️  **API key missing.** Set `OPENAI_API_KEY` in this Space's secrets to enable inference."

    from openai import OpenAI
    client = OpenAI(api_key=key)

    # Build a succinct visual prompt from the first paragraph
    first_para = narrative_text.split("\n\n")[0] if "\n\n" in narrative_text else narrative_text
    image_prompt = (
        f"Illustration in a folk-art storybook style. Scene: {first_para[:400]}"
        " — warm colors, soft textures, evocative magical-realism tone."
    )

    try:
        resp = client.images.generate(
            model="dall-e-3",
            prompt=image_prompt,
            size="1024x1024",
            n=1,
        )
        image_url = resp.data[0].url
        # download and return PIL
        img_data = requests.get(image_url).content
        pil_image = Image.open(BytesIO(img_data)).convert("RGB")
        return pil_image, None
    except Exception as e:
        return None, f"❌  **Image generation error:** {e}"


# ----------------------------------------------------------------
# Orchestrator: upload → narrative → illustration
# ----------------------------------------------------------------
def create_folklore_entry(text_input, image_input):
    """
    Gradio function. Accepts:
      - text_input: str (typed story or photo caption)
      - image_input: PIL Image or None (optional photo)
    Returns:
      - narrative_md: str (Markdown)
      - illustration_pil: PIL Image or None
    """
    # Build the combined prompt
    prompt_parts = []
    if text_input and text_input.strip():
        prompt_parts.append(text_input.strip())
    if image_input is not None:
        # Use the image as visual context; LLM only sees text, but we include a note
        prompt_parts.append("(An old family photo was also uploaded — evoke its mood in the story.)")
    
    if not prompt_parts:
        return "**Please provide a story or a photo description.**", None

    combined_input = "\n\n".join(prompt_parts)

    narrative, err = generate_narrative(combined_input)
    if err:
        return err, None

    illustration, img_err = generate_illustration(narrative)
    if img_err:
        # Still return the narrative even if image fails
        return narrative + "\n\n---\n*⚠️ Illustration could not be generated.*", None

    return narrative, illustration


# ----------------------------------------------------------------
# Example data from web-search sources (real-world foundation)
# ----------------------------------------------------------------
examples = [
    [
        "My grandmother always told me about the winter of '47, when the river froze so hard they walked across it to school. She carried a hot potato in her coat pocket to keep her hands warm. One morning the ice cracked and her friend fell in — they pulled her out with a scarf and ran her home before her clothes turned to ice.",
        None,
    ],
    [
        "Every Sunday after church, my great-uncle would play the same scratchy record of 'Danny Boy' on his wind-up phonograph. He said it was the only song that made his mother cry and laugh at the same time. When he died, we found the record wrapped in a handkerchief she had embroidered.",
        None,
    ],
]

# ----------------------------------------------------------------
# Build the Gradio interface
# ----------------------------------------------------------------
def main():
    with gr.Blocks(title="Folklore Forge", theme=gr.themes.Soft()) as demo:
        gr.Markdown(
            """# 🏮 Folklore Forge
            Transform your family anecdotes, old photos, and voice memories into polished illustrated short stories.
            Upload a story or a photo, and we'll weave it into a folklore entry with narrative and AI art.
            """
        )

        with gr.Row():
            with gr.Column(scale=1):
                text_input = gr.Textbox(
                    label="📝 Your family story or photo description",
                    placeholder="Type the anecdote, or describe an old photo here...",
                    lines=6,
                )
                image_input = gr.Image(
                    label="🖼️ Optional: upload a family photo",
                    type="pil",
                    height=240,
                )
                generate_btn = gr.Button("✨ Generate Folklore Entry", variant="primary", size="lg")

            with gr.Column(scale=1):
                narrative_output = gr.Markdown(
                    label="📖 Your Folklore Narrative",
                    value="*Your story will appear here.*",
                )
                illustration_output = gr.Image(
                    label="🎨 AI Illustration",
                    type="pil",
                    height=360,
                )

        gr.Examples(
            examples=examples,
            inputs=[text_input, image_input],
            label="📚 Try these real-inspired family stories",
        )

        generate_btn.click(
            fn=create_folklore_entry,
            inputs=[text_input, image_input],
            outputs=[narrative_output, illustration_output],
        )

    demo.launch()


if __name__ == "__main__":
    main()
# idk
# nudge
# adjust
# adjust
# hmm
# adjust
