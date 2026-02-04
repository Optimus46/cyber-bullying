import streamlit as st
from ml.predict import predict_text

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="Cyberbullying Detection System",
    layout="centered"
)

# --------------------------------------------------
# UI
# --------------------------------------------------
st.title("Cyberbullying Detection System")

st.write(
    "Enter a message below to check whether it contains cyberbullying content."
)

user_input = st.text_area(
    "Enter a message",
    placeholder="Type your message here..."
)

# --------------------------------------------------
# Prediction
# --------------------------------------------------
if st.button("Analyze"):
    if user_input.strip() == "":
        st.warning("Please enter a message before analyzing.")
    else:
        label, confidence = predict_text(user_input)

        if label == 1:
            st.error(
                f"⚠️ Cyberbullying detected\n\n"
                f"**Confidence:** {confidence:.2f}"
            )
        else:
            st.success(
                f"✅ No cyberbullying detected\n\n"
                f"**Confidence:** {confidence:.2f}"
            )

# --------------------------------------------------
# Footer / disclaimer
# --------------------------------------------------
st.markdown(
    "---\n"
    "**Disclaimer:** This system uses machine learning and may not be "
    "100% accurate. Results should be used for educational purposes only."
)