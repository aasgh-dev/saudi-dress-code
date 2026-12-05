import streamlit as st
from arabic_support import support_arabic_text


support_arabic_text(all=True)

page= st.navigation(
    [
        st.Page("app_pages/dashboard.py", title="Hello", icon="📊"),
        st.Page("app_pages/camera.py", title="Plotting demo", icon="📸"),
        st.Page("app_pages/setting.py", title="Mapping demo", icon="⚙️"),
    ]
)

page.run()
