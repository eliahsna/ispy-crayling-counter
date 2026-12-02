import streamlit as st
from PIL import Image, ImageDraw
from inference_sdk import InferenceHTTPClient

API_KEY  = st.secrets["ROBOFLOW_API_KEY"]
MODEL_ID = st.secrets["MODEL_ID"]
API_URL  = "https://detect.roboflow.com"   # use the URL from your Deploy page

client = InferenceHTTPClient(api_url=API_URL, api_key=API_KEY)

st.title("I-SPY: Crayling Counter")
st.write("AI-assisted crayling counting for juvenile redclaw crayfish aquaculture. Upload a top-down tank photo.")

conf = st.slider("Confidence cutoff", 0.1, 0.9, 0.4, 0.05)
file = st.file_uploader("Upload a tank photo", type=["jpg", "jpeg", "png"])

if file is not None:
    image = Image.open(file).convert("RGB")
    with st.spinner("Counting..."):
        try:
            result = client.infer(image, model_id=MODEL_ID)
        except Exception as e:
            st.error("Model error: " + str(e))
            st.stop()

    preds = [p for p in result["predictions"] if p["confidence"] >= conf]
    out = image.copy()
    draw = ImageDraw.Draw(out)
    for p in preds:
        x1, y1 = p["x"] - p["width"] / 2, p["y"] - p["height"] / 2
        x2, y2 = p["x"] + p["width"] / 2, p["y"] + p["height"] / 2
        draw.rectangle([x1, y1, x2, y2], outline="lime", width=4)

    st.image(out, caption="Detections")
    st.header(f"Crayling count: {len(preds)}")
