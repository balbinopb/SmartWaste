import pandas as pd
import streamlit as st

def render_dashboard(history):
    st.markdown('<div class="hero"><div class="eyebrow">Waste intelligence workspace</div><h1>See waste differently.</h1><p>Detect and understand common waste items with your trained computer vision model.</p></div>', unsafe_allow_html=True)
    rows = [r for batch in history for r in batch["detections"]]
    images = len(history)
    categories = len({r["class"] for r in rows})
    c1,c2,c3,c4=st.columns(4)
    for col,label,value,note in [(c1,"Objects detected",len(rows),"Across this session"),(c2,"Categories found",categories,"Of 6 supported classes"),(c3,"Images processed",images,"Current session"),(c4,"Latest detection",history[-1]["timestamp"] if history else "—","Local session time")]:
        col.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
    st.write("")
    left,right=st.columns([1.2,1])
    with left:
        st.markdown('<div class="panel"><div class="section-title">Waste category overview</div>',unsafe_allow_html=True)
        if rows:
            counts=pd.Series([r["class"].replace("_", " ").title() for r in rows]).value_counts()
            st.bar_chart(counts, color="#16835d", height=260)
        else:
            st.info("Your category summary will appear here after the first image is analyzed.")
        st.markdown('</div>',unsafe_allow_html=True)
    with right:
        st.markdown('<div class="panel"><div class="section-title">Recent activity</div>',unsafe_allow_html=True)
        if history:
            df=pd.DataFrame([{"Image":b["filename"],"Detections":len(b["detections"]),"Processed":b["timestamp"]} for b in history[-5:][::-1]])
            st.dataframe(df,hide_index=True,use_container_width=True)
        else:
            st.info("No images processed yet. Start a detection to build your session overview.")
        st.markdown('</div>',unsafe_allow_html=True)
