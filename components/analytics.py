import pandas as pd
import streamlit as st
from utils.detection_utils import CLASS_NAMES

def render_analytics(history):
    st.markdown('<div class="hero"><div class="eyebrow">Session insights</div><h1>Detection analytics</h1><p>Explore class distribution and confidence from actual model predictions in this session.</p></div>',unsafe_allow_html=True)
    rows=[r for batch in history for r in batch["detections"]]
    counts=pd.Series([r["class"] for r in rows]).value_counts().reindex(CLASS_NAMES,fill_value=0)
    avg=sum(r["confidence"] for r in rows)/len(rows) if rows else 0
    a,b,c=st.columns(3)
    for col,label,value in [(a,"Total objects",len(rows)),(b,"Average confidence",f"{avg:.1%}" if rows else "—"),(c,"Images analyzed",len(history))]:
        col.markdown(f'<div class="metric"><div class="metric-label">{label}</div><div class="metric-value">{value}</div><div class="metric-note">Current session predictions</div></div>',unsafe_allow_html=True)
    st.write("")
    l,r=st.columns(2)
    with l:
        st.markdown('<div class="panel"><div class="section-title">Objects by class</div>',unsafe_allow_html=True)
        if rows: st.bar_chart(counts[counts>0],color="#16835d",height=310)
        else: st.info("Run detection to see class counts.")
        st.markdown('</div>',unsafe_allow_html=True)
    with r:
        st.markdown('<div class="panel"><div class="section-title">Category distribution</div>',unsafe_allow_html=True)
        if rows:
            chart_data = pd.DataFrame({
                "Class": counts[counts > 0].index,
                "Objects": counts[counts > 0].values,
            })
            chart_spec = {
                "mark": {"type": "arc", "innerRadius": 65, "tooltip": True},
                "encoding": {
                    "theta": {"field": "Objects", "type": "quantitative"},
                    "color": {
                        "field": "Class",
                        "type": "nominal",
                        "scale": {"range": [
                            "#16835d", "#58ad83", "#95c9a8",
                            "#c4dec9", "#87a996", "#d8e7dc",
                        ]},
                    },
                    "tooltip": [
                        {"field": "Class", "type": "nominal"},
                        {"field": "Objects", "type": "quantitative"},
                    ],
                },
            }
            st.vega_lite_chart(
                chart_data, chart_spec, height=310, use_container_width=True
            )
        else:
            st.info("Run detection to see category distribution.")
        st.markdown('</div>',unsafe_allow_html=True)
