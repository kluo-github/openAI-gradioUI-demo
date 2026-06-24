#Creating Designs by Leveraging OpenAI and Gradio UI
#
# This project explores the transformative potential of OpenAI's API
# and Gradio UI in the creative design industry.
#
# The goal is to create a platform that generates bespoke images
# and designs for banners and posters by entering text prompts.
#
# By leveraging the capabilities of OpenAI's gpt-image-1 model,
# this project demonstrates how abstract ideas can be transformed
# into tangible, visually compelling designs.
#
# This platform highlights how generative AI can support creative workflows,
# visual design, marketing content creation, and rapid prototyping.
#
# Essential libraries are imported to support the image generation platform.
# Gradio is used to build the web interface, requests is used to fetch image
# data through HTTP requests, PIL is used for image processing, BytesIO manages
# binary image data streams, and the OpenAI library provides access to the
# OpenAI API. Together, these tools allow text prompts to be transformed into
# AI-generated images.

import io
import base64
import gradio as gr
from PIL import Image
from openai import OpenAI

# Notice how the function now accepts both the prompt and the chosen quality
def generate_image(prompt, quality):
    if not prompt.strip():
        return None
        
    client = OpenAI()
    
    # We pass the quality value directly from the dropdown selection
    response = client.images.generate(
        model="gpt-image-1",
        prompt=prompt,
        quality=quality  # Accepted values: "low", "medium", or "high"
    )
    
    # Extract the base64 payload from the collection
    b64_data = response.data[0].b64_json
    
    # Decode the base64 data directly into an image
    image_bytes = base64.b64decode(b64_data)
    image = Image.open(io.BytesIO(image_bytes))
    return image

# We group the inputs in a list, matching the argument order of generate_image()
demo = gr.Interface(
    fn=generate_image,
    inputs=[
        gr.Textbox(
            label="Text Prompt", 
            placeholder="Describe the image you want to generate"
        ),
        gr.Dropdown(
            choices=["low", "medium", "high"], 
            value="medium", 
            label="Rendering Quality",
            info="Higher quality yields greater fidelity but increases token usage and latency."
        )
    ],
    outputs=gr.Image(label="Generated Image"),
    title="Text to Image Generator",
    description="Enter a prompt and select render quality to generate an image using the OpenAI API."
)

demo.launch(share=True)