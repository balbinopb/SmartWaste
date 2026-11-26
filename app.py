"""SmartWaste: waste detection powered by a trained YOLOv8 model."""
import streamlit as st

from components.analytics import render_analytics
from components.dashboard import render_dashboard
from components.detection import render_detection
from components.sidebar import render_sidebar
from utils.model_loader import checkpoint_status

st.set_page_config(page_title="SmartWaste | Waste Intelligence", page_icon="🌱", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
:root{color-scheme:light;--green:#13845d;--green-dark:#0d6949;--ink:#18352a;--muted:#64736b;--line:#e5ece7;--surface:#fff;--wash:#f4f8f5;--text-color:#18352a;--background-color:#f6f8f6;--secondary-background-color:#fff;--primary-color:#13845d}
html,body,[class*="css"]{font-family:'DM Sans',sans-serif;color:var(--ink)}
.stApp{background:radial-gradient(ellipse at 80% 0%,#edf7f0 0,transparent 32rem),#f6f8f6}
.stApp,[data-testid="stAppViewContainer"],[data-testid="stMain"]{color:#18352a}
.stMarkdown p,.stMarkdown li,.stMarkdown span,.stMarkdown label,
[data-testid="stWidgetLabel"] p,[data-testid="stCaptionContainer"],
[data-testid="stFileUploader"] label,[data-testid="stSlider"] label,
[data-testid="stRadio"] label,[data-testid="stCheckbox"] label{color:#34483e}
[data-testid="stCaptionContainer"]{color:#64736b!important}
.block-container{max-width:1420px;padding:2.1rem 2.7rem 3.5rem}
h1,h2,h3{font-family:'Manrope',sans-serif!important;letter-spacing:-.04em;color:var(--ink)}
[data-testid="stHeader"]{background:transparent}
[data-testid="stSidebar"]{background:#fff;border-right:1px solid var(--line)}
[data-testid="stSidebar"] .block-container{padding:1.65rem 1.15rem}
.brand{display:flex;align-items:center;gap:.65rem;font:800 1.28rem Manrope,sans-serif;color:var(--ink);padding:.3rem .4rem .45rem}
.brand-mark{width:35px;height:35px;border-radius:12px;display:inline-flex;align-items:center;justify-content:center;background:#e5f4eb;color:var(--green);font:bold 1rem Manrope,sans-serif}
.brand-mark{flex:0 0 35px}.brand>span:last-child{color:var(--ink)}.brand>span:last-child>span{color:var(--green)}
.sidebar-caption{color:#87938c;font-size:.78rem;padding:0 .4rem;margin-bottom:1.7rem}
.sidebar-section-label{font-size:.67rem;letter-spacing:.13em;color:#98a39c;font-weight:700;padding:0 .65rem;margin:0 0 .6rem}
[data-testid="stSidebar"] div.stButton{margin:.18rem 0}
[data-testid="stSidebar"] div.stButton>button{height:2.75rem;justify-content:flex-start;text-align:left;padding-left:1rem;font-size:.88rem}
[data-testid="stSidebar"] div.stButton>button[kind="secondary"]{background:transparent;border-color:transparent;color:#64736b;box-shadow:none}
[data-testid="stSidebar"] div.stButton>button[kind="secondary"]:hover{background:#f0f6f2;border-color:#e8f0ea;color:var(--ink)}
[data-testid="stSidebar"] div.stButton>button[kind="primary"]{background:#e7f4ec;border-color:#dcece1;color:#126846;box-shadow:none}
[data-testid="stSidebar"] div.stButton>button[kind="primary"]:hover{background:#dff0e5;border-color:#d2e8d9;color:#0d6949}
.sidebar-footer{position:fixed;bottom:1.2rem;left:1.45rem;color:#839088;font-size:.75rem;display:flex;align-items:center;gap:.5rem}
.status-dot{display:inline-block;width:7px;height:7px;background:#36a873;border-radius:50%;box-shadow:0 0 0 3px #e1f2e8}
.eyebrow{text-transform:uppercase;letter-spacing:.13em;font-size:.7rem;font-weight:700;color:var(--green)}
.hero{position:relative;overflow:hidden;background:linear-gradient(115deg,#e5f4eb 0%,#f1f7ef 55%,#f8faf5 100%);border:1px solid #dcebe0;border-radius:22px;padding:2.15rem 2.35rem;margin:0 0 1.55rem;box-shadow:0 10px 30px #1b53300a}
.hero:after{content:'';position:absolute;width:230px;height:230px;border:1px solid #b9dac5;border-radius:50%;right:-50px;top:-105px;box-shadow:0 0 0 25px #d4eadc50,0 0 0 55px #d4eadc30}
.hero h1{font-size:2.15rem;margin:.42rem 0 .45rem;position:relative;z-index:1}.hero p{color:#60756a;margin:0;max-width:650px;line-height:1.6;position:relative;z-index:1}
.metric{background:var(--surface);border:1px solid var(--line);border-radius:17px;padding:1.05rem 1.2rem;min-height:122px;box-shadow:0 7px 22px #183a2608;transition:transform .18s ease,box-shadow .18s ease}
.metric:hover{transform:translateY(-2px);box-shadow:0 12px 26px #183a2611}
.metric-label{font-size:.8rem;color:var(--muted);font-weight:600}.metric-value{font:800 1.85rem Manrope,sans-serif;color:var(--ink);margin:.35rem 0 .2rem;overflow-wrap:anywhere}.metric-note{font-size:.74rem;color:#929d96}
.panel{background:white;border:1px solid var(--line);border-radius:17px;padding:1.15rem 1.35rem;box-shadow:0 7px 22px #183a2607;margin:.35rem 0 1rem}
.section-title{font:700 1.05rem Manrope,sans-serif;color:var(--ink);margin:.35rem 0 .75rem}
[data-testid="stFileUploader"] section{border:1px dashed #bdd7c5;border-radius:15px;background:#fbfdfb;padding:.9rem}
[data-testid="stFileUploader"] section:hover{border-color:var(--green);background:#f6fbf7}
[data-testid="stImage"] img{border-radius:14px}
div.stButton>button[kind="primary"]{background:var(--green);border-color:var(--green);border-radius:11px;font-weight:700;min-height:2.85rem;box-shadow:0 5px 13px #13845d24}
div.stButton>button[kind="primary"]:hover{background:var(--green-dark);border-color:var(--green-dark)}
div.stButton>button,.stDownloadButton>button{border-radius:10px;font-weight:600}
[data-testid="stDataFrame"]{border:1px solid var(--line);border-radius:12px;overflow:hidden}
[data-testid="stAlert"]{border-radius:12px}
@media(max-width:850px){.block-container{padding:1.35rem 1.2rem 2.3rem}.hero{padding:1.6rem}.hero h1{font-size:1.8rem}.hero:after{opacity:.45;right:-120px}}
@media(max-width:520px){.block-container{padding:1rem .8rem 1.8rem}.metric{min-height:105px;padding:.85rem}.metric-value{font-size:1.45rem}.hero{border-radius:17px;padding:1.35rem}.hero h1{font-size:1.55rem}}
</style>
""", unsafe_allow_html=True)

if "detections_history" not in st.session_state:
    st.session_state.detections_history = []
page = render_sidebar()
status = checkpoint_status()
if status:
    st.warning(status, icon="⚠️")

if page == "Dashboard":
    render_dashboard(st.session_state.detections_history)
elif page == "Waste Detection":
    render_detection()
elif page == "Analytics":
    render_analytics(st.session_state.detections_history)
else:
    st.markdown('<div class="hero"><div class="eyebrow">About the project</div><h1>Smarter visibility for a cleaner world.</h1><p>SmartWaste applies computer vision to identify common waste items in images and make material awareness easier to explore.</p></div>', unsafe_allow_html=True)
    st.markdown("""
    ### What SmartWaste does
    Upload a photo and a custom-trained YOLOv8n object detector finds supported waste items. Each prediction includes a class, confidence score, and image location. Results are intended for education and demonstration; they depend on image quality and the model's training data.

    ### Why waste detection matters
    Better visibility into waste can support sorting, litter monitoring, and environmental research. Automated detection can help people review images faster, while human judgement remains important for ambiguous or overlapping objects.

    ### Model and dataset
    The application loads `models/best.pt` with Ultralytics YOLO and runs inference at 640 pixels. The model is described as YOLOv8n trained on the TACO (Trash Annotations in Context) dataset. Its six configured categories are `plastic_bottle`, `plastic_bag_wrapper`, `can`, `paper_carton`, `glass`, and `plastic_cup_container`.

    ### Project purpose
    SmartWaste is a computer vision project demonstrating how deep learning and object detection can help identify selected types of waste. Counts and analytics are calculated only from images processed during the current app session.
    """)
