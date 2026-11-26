import streamlit as st

def _select_page(page):
    st.session_state.active_page = page

def render_sidebar():
    with st.sidebar:
        st.markdown('<div class="brand"><span class="brand-mark">SW</span><span>Smart<span>Waste</span></span></div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-caption">AI waste intelligence</div>', unsafe_allow_html=True)
        st.markdown('<div class="sidebar-section-label">WORKSPACE</div>', unsafe_allow_html=True)
        pages = ["Dashboard", "Waste Detection", "Analytics", "About"]
        if "active_page" not in st.session_state:
            st.session_state.active_page = "Dashboard"
        for page in pages:
            is_active = st.session_state.active_page == page
            st.button(
                page,
                key=f"nav_{page.lower().replace(' ', '_')}",
                type="primary" if is_active else "secondary",
                use_container_width=True,
                on_click=_select_page,
                args=(page,),
            )
        st.markdown(
            '<div class="sidebar-footer"><span class="status-dot"></span> Model workspace</div>',
            unsafe_allow_html=True,
        )
        return st.session_state.active_page
