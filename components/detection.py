from datetime import datetime
from io import BytesIO
import pandas as pd
import streamlit as st
from PIL import Image, UnidentifiedImageError
from utils.model_loader import load_model
from utils.image_processing import run_inference, image_to_png_bytes
from utils.detection_utils import summarize_detections

def render_detection():
    st.markdown('<div class="hero"><div class="eyebrow">Computer vision</div><h1>Waste detection</h1><p>Upload an image to identify supported waste items with the trained YOLOv8 model.</p></div>',unsafe_allow_html=True)
    upload_col,settings_col=st.columns([1.25,.85],gap="large")
    with upload_col, st.container(border=True):
        st.markdown('<div class="section-title">01 &nbsp; Upload an image</div>',unsafe_allow_html=True)
        uploaded=st.file_uploader("Choose a JPG, PNG, or WEBP image",type=["jpg","jpeg","png","webp"],label_visibility="collapsed",help="Supported formats: JPG, JPEG, PNG, and WEBP")
        st.caption("Your image is analyzed in this session and is not added to a shared gallery.")
    with settings_col, st.container(border=True):
        st.markdown('<div class="section-title">02 &nbsp; Detection settings</div>',unsafe_allow_html=True)
        conf=st.slider("Confidence threshold",0.05,0.95,0.25,0.05,help="Predictions below this confidence are filtered out.")
        st.caption("A lower threshold may find more objects, with a higher chance of false detections.")
        run_clicked=st.button("Run detection",type="primary",use_container_width=True,disabled=uploaded is None)
    if not uploaded: 
        st.markdown('<div class="panel"><div class="section-title">Ready when you are</div><div style="color:#718078">Choose an image to preview it here, then run the trained model to see its predictions.</div></div>',unsafe_allow_html=True)
        return
    try:
        raw=uploaded.getvalue()
        original=Image.open(BytesIO(raw)).convert("RGB")
    except (UnidentifiedImageError,OSError,ValueError):
        st.error("This image could not be opened. Try another valid JPG, PNG, or WEBP image.")
        return
    result_key=(uploaded.file_id,conf)
    if run_clicked:
        try:
            with st.spinner("Analyzing image with the trained model…"):
                model=load_model()
                annotated,detections=run_inference(model,original,conf)
            st.session_state.current_result={"key":result_key,"annotated":annotated,"detections":detections,"original":original}
            st.session_state.detections_history.append({"filename":uploaded.name,"timestamp":datetime.now().strftime("%b %d, %H:%M"),"detections":detections})
        except FileNotFoundError as exc: st.error(str(exc)); return
        except Exception as exc: st.error(f"Model inference failed: {exc}"); return
    result=st.session_state.get("current_result")
    if not result or result.get("key")!=result_key:
        st.markdown('<div class="section-title">Image preview</div>',unsafe_allow_html=True)
        preview_col,prompt_col=st.columns(2,gap="large")
        with preview_col:
            st.image(original,use_container_width=True)
        with prompt_col, st.container(border=True):
            st.markdown("### Ready to analyze")
            st.write("Your image is ready. Select **Run detection** to see model predictions and confidence scores.")
            st.caption(f"Confidence threshold: {conf:.0%}")
        return
    detections=result["detections"]
    st.markdown('<div class="section-title">Image comparison</div>',unsafe_allow_html=True)
    original_col,result_col=st.columns(2,gap="large")
    with original_col:
        st.markdown('<div class="panel"><div class="section-title">Original image</div></div>',unsafe_allow_html=True);st.image(original,use_container_width=True)
    with result_col:
        st.markdown('<div class="panel"><div class="section-title">Detection result</div></div>',unsafe_allow_html=True);st.image(result["annotated"],use_container_width=True)
        st.download_button("Download annotated image",image_to_png_bytes(result["annotated"]),file_name="smartwaste_result.png",mime="image/png",use_container_width=True)
    counts,average=summarize_detections(detections)
    a,b,c=st.columns(3)
    for col,label,value,note in [(a,"Objects detected",len(detections),"In this image"),(b,"Categories found",sum(v>0 for v in counts.values()),"Of 6 supported classes"),(c,"Average confidence",f"{average:.1%}" if detections else "—","Across predictions")]:
        col.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">{note}</div></div>',unsafe_allow_html=True)
    st.markdown('<div class="section-title">Prediction details</div>',unsafe_allow_html=True)
    with st.expander("Per category counts",expanded=False):
        st.write(" · ".join(f"**{name.replace('_',' ')}:** {count}" for name,count in counts.items()))
    if detections:
        df=pd.DataFrame([{"Class":d["class"],"Confidence":f'{d["confidence"]:.1%}',"Bounding Box":f'({d["bbox"][0]}, {d["bbox"][1]}, {d["bbox"][2]}, {d["bbox"][3]})'} for d in detections])
        st.dataframe(df,hide_index=True,use_container_width=True)
    else: st.info("No supported waste objects were detected at this confidence threshold. Try a lower threshold or another image.")
