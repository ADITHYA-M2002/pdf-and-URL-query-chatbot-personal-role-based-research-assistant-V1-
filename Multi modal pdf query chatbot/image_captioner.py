import os
import google.generativeai as genai
from dotenv import load_dotenv
from PIL import Image
from langchain_google_genai import ChatGoogleGenerativeAI

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


def describe_image(image_path, user_query="Describe this image."):
    # model = genai.GenerativeModel(model_name="gemini-pro-vision")
    # img = Image.open(image_path)
    # response = model.generate_content([user_query, img])
    # return response.text.strip() if response and response.text else "No description available."
    llm = ChatGoogleGenerativeAI(
        model="gemini-pro-vision",
        google_api_key=os.getenv("GOOGLE_API_KEY")
    )

    # Open image
    image = Image.open(image_path)

    # Send image + text prompt to Gemini
    response = llm.invoke([image, user_query])
    return response.content

