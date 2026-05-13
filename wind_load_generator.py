import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import tempfile
import os
import datetime

# --- Try loading FPDF ---
try:
    from fpdf import FPDF
    HAS_FPDF = True
except ImportError:
    HAS_FPDF = False

# --- Page Configuration ---
st.set_page_config(page_title="NSCP 2015 Wind Load Generator", layout="wide")

# ==========================================
# SIDEBAR: PROJECT INFO & PDF EXPORT
# ==========================================
st.sidebar.image("https://upload.wikimedia.org/wikipedia/commons/thumb/d/d4/Blueprint_icon.svg/256px-Blueprint_icon.svg.png", width=60)
st.sidebar.title("Project Details")
project_name = st.sidebar.text_input("Project Name:", "Warehouse Project")
engineer_name = st.sidebar.text_input("Engineer:", "Engr. Dave Trinidad")
calc_date = st.sidebar.date_input("Date:", datetime.date.today())
st.sidebar.markdown("---")

# --- CUSTOM CSS & HEADER ---
header_left, header_right = st.columns([3, 1])

with header_left:
    st.title("NSCP 2015 Wind Load Generator (Directional Procedure)")
    st.write("Generates high-fidelity 2D MWFRS net pressure diagrams for professional design reports.")

with header_right:
    st.markdown(f"""
    <div style="text-align: right; padding-top: 15px;">
        <span style="color: #4DA8DA; font-weight: bold; font-size: 1.1rem;">{engineer_name}</span><br>
        <span style="color: white; font-size: 0.9rem;">Civil Structural Engineer</span><br>
        <a href="https://www.linkedin.com/in/dave-jonathan-f-trinidad-44784223a/" target="_blank" style="color: #4DA8DA; text-decoration: none; font-size: 0.9rem;">LinkedIn Profile</a>
    </div>
    """, unsafe_allow_html=True)
st.markdown("---")

# ==========================================
# BACKEND ENGINEERING MATH
# ==========================================
def get_exposure_constants(exposure):
    if exposure == 'B': return 7.0, 365.76, 0.70
    elif exposure == 'C': return 9.5, 274.32, 0.85
    else: return 11.5, 213.36, 1.03 # D

def calc_kz(z, alpha, zg, kzmin):
    z = max(z, 4.57)
    kz = 2.01 * (z / zg)**(2 / alpha)
    return max(kz, kzmin)

def calc_qz(kz, kzt, kd, V):
    return 0.613 * kz * kzt * kd * (V**2)

def get_wall_cp(L, B):
    ratio = L / B
    if ratio <= 1.0: leeward_cp = -0.5
    elif ratio >= 4.0: leeward_cp = -0.2
    else: leeward_cp = np.interp(ratio, [1.0, 2.0, 4.0], [-0.5, -0.3, -0.2])
    return 0.8, leeward_cp

def get_pitched_roof_cp(theta, h_L_ratio):
    if theta >= 60: return 0.01 * theta, 0.01 * theta, -0.60
    angles = np.array([10, 15, 20, 25, 30, 35, 45, 60], dtype=float)
    lee_angles = np.array([10, 15, 20, 60], dtype=float)
    
    cp1_025 = [-0.7, -0.5, -0.3, -0.2, -0.2,  0.0,  0.4, 0.6]
    cp1_050 = [-0.9, -0.7, -0.4, -0.3, -0.2, -0.2,  0.0, 0.6]
    cp1_100 = [-1.3, -1.0, -0.7, -0.5, -0.3, -0.2,  0.0, 0.6]
    
    cp2_025 = [-0.18, 0.0,  0.2,  0.3,  0.3,  0.4,  0.4, 0.6]
    cp2_050 = [-0.18,-0.18, 0.0,  0.2,  0.2,  0.3,  0.4, 0.6]
    cp2_100 = [-0.18,-0.18,-0.18, 0.0,  0.2,  0.2,  0.3, 0.6]
    
    lee_025 = [-0.3, -0.5, -0.6, -0.6]
    lee_050 = [-0.5, -0.5, -0.6, -0.6]
    lee_100 = [-0.7, -0.6, -0.6, -0.6]
    
    hL_levels = np.array([0.25, 0.50, 1.00], dtype=float)
    
    v1 = np.array([np.interp(theta, angles, cp1_025), np.interp(theta, angles, cp1_050), np.interp(theta, angles, cp1_100)])
    v2 = np.array([np.interp(theta, angles, cp2_025), np.interp(theta, angles, cp2_050), np.interp(theta, angles, cp2_100)])
    v_lee = np.array([np.interp(theta, lee_angles, lee_025), np.interp(theta, lee_angles, lee_050), np.interp(theta, lee_angles, lee_100)])
    
    ww_cp1 = np.interp(h_L_ratio, hL_levels, v1)
    ww_cp2 = np.interp(h_L_ratio, hL_levels, v2)
    lee_val = np.interp(h_L_ratio, hL_levels, v_lee)
    
    return min(ww_cp1, ww_cp2), max(ww_cp1, ww_cp2), lee_val

def get_arched_roof_cp(r):
    leeward_cp = -0.5
    if r < 0.2: windward_cp = -0.9
    elif 0.2 <= r < 0.3: windward_cp = (1.5 * r) - 0.3
    else: windward_cp = (2.75 * r) - 0.7
    return windward_cp, windward_cp, leeward_cp

def get_roof_cp(roof_type, theta, h_L_ratio, r_ratio=0.0):
    if roof_type == "Flat Roof" or (roof_type in ["Gable Roof", "Hip Roof", "Mono slope"] and theta < 1):
        return -0.9, -0.18, -0.5 
    elif roof_type in ["Gable Roof", "Hip Roof", "Mono slope"]:
        return get_pitched_roof_cp(theta, h_L_ratio)
    elif roof_type == "Arched Roof":
        return get_arched_roof_cp(r_ratio) 
    return -0.7, -0.18, -0.5

# ==========================================
# FRONTEND UI & INPUTS
# ==========================================
col1, col2, col3 = st.columns(3)

with col1:
    st.subheader("1. Building Geometry")
    c1, c2 = st.columns(2)
    Lx = c1.number_input("Plan Dim X (m):", value=20.0)
    Ly = c2.number_input("Plan Dim Y (m):", value=30.0)
    
    c3, c4 = st.columns(2)
    h = c3.number_input("Mean Roof Height (m):", value=12.0)
    roof_type = c4.selectbox("Roof Config", ["Flat Roof", "Mono slope", "Gable Roof", "Hip Roof", "Arched Roof"], index=2)
    
    theta = 0.0
    r_ratio = 0.0
    if roof_type in ["Gable Roof", "Hip Roof", "Mono slope"]:
        theta = st.number_input("Roof Angle (degrees):", value=10.0)
    elif roof_type == "Arched Roof":
        c5, c6 = st.columns(2)
        rise = c5.number_input("Roof Rise (m):", min_value=0.1, value=5.0)
        span = c6.number_input("Roof Span (m):", min_value=0.1, value=Lx) 
        r_ratio = rise / span
        st.info(f"Computed ratio (r): **{r_ratio:.3f}**")

with col2:
    st.subheader("2. Wind Parameters")
    c7, c8 = st.columns(2)
    V_kph = c7.number_input("Wind Speed (kph):", value=240.0)
    V_ms = V_kph / 3.6 
    exposure = c8.selectbox("Exposure", ["B", "C", "D"], index=1)
    
    c9, c10 = st.columns(2)
    Kzt = c9.number_input("Kzt Factor:", value=1.0)
    Kd = c10.number_input("Kd Factor:", value=0.85)
    
    enclosure = st.selectbox("Enclosure Classification", ["Enclosed (±0.18)", "Partially Enclosed (±0.55)"], index=0)
    gcpi_mag = 0.18 if "Enclosed" in enclosure and "Partially" not in enclosure else 0.55

with col3:
    st.subheader("3. Uniform Loads")
    convert_loads = st.toggle("Convert Pressures to Line Loads?", value=True)
    
    if convert_loads:
        c11, c12 = st.columns(2)
        trib_int_col = c11.number_input("Int Col Spacing (m):", value=6.0)
        trib_ext_col = c12.number_input("Ext Col Spacing (m):", value=6.0)
        
        c13, c14 = st.columns(2)
        trib_rafter = c13.number_input("Main Rafter Spacing (m):", value=6.0)
        if roof_type == "Hip Roof":
            trib_hip_rafter = c14.number_input("Hip End Rafter (m):", value=6.0)
        else:
            trib_hip_rafter = 0
    else:
        st.write("*(Toggle switch on to calculate structural member line loads.)*")
        trib_int_col, trib_ext_col, trib_rafter, trib_hip_rafter = 0, 0, 0, 0

st.markdown("---")

# ==========================================
# EXECUTE CALCULATIONS
# ==========================================
G = 0.85 
alpha, zg, kzmin = get_exposure_constants(exposure)

kh = calc_kz(h, alpha, zg, kzmin)
qh = calc_qz(kh, Kzt, Kd, V_ms)
q_max = calc_qz(calc_kz(h, alpha, zg, kzmin), Kzt, Kd, V_ms)

# --- X DIRECTION ---
L_x_dir, B_x_dir = Lx, Ly
cp_w_x, cp_l_x = get_wall_cp(L_x_dir, B_x_dir)
cp_rw_x_neg, cp_rw_x_pos, cp_rl_x = get_roof_cp(roof_type, theta, h/L_x_dir, r_ratio)

x_w_pos_gcpi = ((q_max * G * cp_w_x) - (qh * gcpi_mag))/1000
x_w_neg_gcpi = ((q_max * G * cp_w_x) - (qh * -gcpi_mag))/1000
x_l_pos_gcpi = ((qh * G * cp_l_x) - (qh * gcpi_mag))/1000
x_l_neg_gcpi = ((qh * G * cp_l_x) - (qh * -gcpi_mag))/1000
x_rw_negCp_posGcpi = ((qh * G * cp_rw_x_neg) - (qh * gcpi_mag))/1000 
x_rw_negCp_negGcpi = ((qh * G * cp_rw_x_neg) - (qh * -gcpi_mag))/1000 
x_rl_posGcpi = ((qh * G * cp_rl_x) - (qh * gcpi_mag))/1000
x_rl_negGcpi = ((qh * G * cp_rl_x) - (qh * -gcpi_mag))/1000
x_rw_posCp_posGcpi = ((qh * G * cp_rw_x_pos) - (qh * gcpi_mag))/1000 
x_rw_posCp_negGcpi = ((qh * G * cp_rw_x_pos) - (qh * -gcpi_mag))/1000 

# --- Y DIRECTION ---
L_y_dir, B_y_dir = Ly, Lx
cp_w_y, cp_l_y = get_wall_cp(L_y_dir, B_y_dir)

if roof_type == "Hip Roof":
    cp_rw_y_neg, cp_rw_y_pos, cp_rl_y = get_roof_cp("Hip Roof", theta, h/L_y_dir, r_ratio)
    y_plot_type = "Hip Roof"
else:
    cp_rw_y_neg, cp_rw_y_pos, cp_rl_y = -0.90, -0.18, -0.50 
    y_plot_type = "Flat Roof"

y_w_pos_gcpi = ((q_max * G * cp_w_y) - (qh * gcpi_mag))/1000
y_w_neg_gcpi = ((q_max * G * cp_w_y) - (qh * -gcpi_mag))/1000
y_l_pos_gcpi = ((qh * G * cp_l_y) - (qh * gcpi_mag))/1000
y_l_neg_gcpi = ((qh * G * cp_l_y) - (qh * -gcpi_mag))/1000
y_rw_negCp_posGcpi = ((qh * G * cp_rw_y_neg) - (qh * gcpi_mag))/1000
y_rw_negCp_negGcpi = ((qh * G * cp_rw_y_neg) - (qh * -gcpi_mag))/1000
y_rl_posGcpi = ((qh * G * cp_rl_y) - (qh * gcpi_mag))/1000
y_rl_negGcpi = ((qh * G * cp_rl_y) - (qh * -gcpi_mag))/1000
y_rw_posCp_posGcpi = ((qh * G * cp_rw_y_pos) - (qh * gcpi_mag))/1000
y_rw_posCp_negGcpi = ((qh * G * cp_rw_y_pos) - (qh * -gcpi_mag))/1000


# ==========================================
# OUTPUTS & DETAILED TABLES
# ==========================================
st.subheader("Governing Parameters")
st.markdown(f"""
<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 10px;">
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">Kh (at Roof Height h)</span><br><span style="font-size: 1.3rem; font-weight: bold; color: #4DA8DA;">{kh:.3f}</span></div>
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">Velocity Pressure (qh)</span><br><span style="font-size: 1.3rem; font-weight: bold; color: #4DA8DA;">{qh:.1f} N/m²</span></div>
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">Kd Factor</span><br><span style="font-size: 1.3rem; font-weight: bold; color: #4DA8DA;">{Kd}</span></div>
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">GCpi Applied</span><br><span style="font-size: 1.3rem; font-weight: bold; color: #4DA8DA;">±{gcpi_mag}</span></div>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

st.subheader("Computed Pressure Coefficients (Cp)")
st.markdown(f"""
<div style="display: grid; grid-template-columns: repeat(4, 1fr); gap: 10px; margin-bottom: 10px;">
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">Windward Wall (All Dirs)</span><br><span style="font-size: 1.2rem; font-weight: bold; color: #4DA8DA;">{cp_w_x:.2f}</span></div>
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">Leeward Wall (X/Y-Dir)</span><br><span style="font-size: 1.2rem; font-weight: bold; color: #4DA8DA;">{cp_l_x:.2f} / {cp_l_y:.2f}</span></div>
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">WW Roof Cp (X-Dir)</span><br><span style="font-size: 1.2rem; font-weight: bold; color: #4DA8DA;">{cp_rw_x_neg:.2f} / +{cp_rw_x_pos:.2f}</span></div>
    <div><span style="font-size: 0.85rem; color: #c0c6d3;">WW Roof Cp (Y-Dir)</span><br><span style="font-size: 1.2rem; font-weight: bold; color: #4DA8DA;">{cp_rw_y_neg:.2f} / +{cp_rw_y_pos:.2f}</span></div>
</div>
""", unsafe_allow_html=True)
st.markdown("---")

# --- GENERATE DETAILED PRESSURE TABLES ---
elevations = [0.0, 4.5, 6.0, 7.5, h]

def build_pressure_table(cp_w, cp_l, cp_rw_neg, cp_rw_pos, cp_rl):
    table_data = []
    for z in elevations:
        if z <= h:
            kz = calc_kz(z, alpha, zg, kzmin)
            qz = calc_qz(kz, Kzt, Kd, V_ms)
            p1 = (qz * G * cp_w) - (qh * gcpi_mag)
            p2 = (qz * G * cp_w) - (qh * -gcpi_mag)
            table_data.append(["Windward Wall", f"{z:.2f}", round(qz, 2), G, round(cp_w, 3), round(qh, 2), f"±{gcpi_mag}", round(p1, 2), round(p2, 2)])
    
    p1, p2 = (qh * G * cp_l) - (qh * gcpi_mag), (qh * G * cp_l) - (qh * -gcpi_mag)
    table_data.append(["Leeward Wall", "uniform", round(qh, 2), G, round(cp_l, 3), round(qh, 2), f"±{gcpi_mag}", round(p1, 2), round(p2, 2)])
    p1, p2 = (qh * G * -0.70) - (qh * gcpi_mag), (qh * G * -0.70) - (qh * -gcpi_mag)
    table_data.append(["Side Wall", "uniform", round(qh, 2), G, -0.70, round(qh, 2), f"±{gcpi_mag}", round(p1, 2), round(p2, 2)])
    p1, p2 = (qh * G * cp_rw_neg) - (qh * gcpi_mag), (qh * G * cp_rw_neg) - (qh * -gcpi_mag)
    table_data.append(["WW Roof (Lower Bnd)", "uniform", round(qh, 2), G, round(cp_rw_neg, 3), round(qh, 2), f"±{gcpi_mag}", round(p1, 2), round(p2, 2)])
    p1, p2 = (qh * G * cp_rw_pos) - (qh * gcpi_mag), (qh * G * cp_rw_pos) - (qh * -gcpi_mag)
    table_data.append(["WW Roof (Upper Bnd)", "uniform", round(qh, 2), G, round(cp_rw_pos, 3), round(qh, 2), f"±{gcpi_mag}", round(p1, 2), round(p2, 2)])
    p1, p2 = (qh * G * cp_rl) - (qh * gcpi_mag), (qh * G * cp_rl) - (qh * -gcpi_mag)
    table_data.append(["Leeward Roof", "uniform", round(qh, 2), G, round(cp_rl, 3), round(qh, 2), f"±{gcpi_mag}", round(p1, 2), round(p2, 2)])

    cols = ["Surface", "z (m)", "q (N/m²)", "G", "Cp", "qi (N/m²)", "GCpi", "P1 (+GCpi) (Pa)", "P2 (-GCpi) (Pa)"]
    return pd.DataFrame(table_data, columns=cols)

df_x_detail = build_pressure_table(cp_w_x, cp_l_x, cp_rw_x_neg, cp_rw_x_pos, cp_rl_x)
df_y_detail = build_pressure_table(cp_w_y, cp_l_y, cp_rw_y_neg, cp_rw_y_pos, cp_rl_y)

st.subheader("Tabulated Pressures (Matched to Manual Calculations in Pa)")
tab_col1, tab_col2 = st.columns([1, 1])
with tab_col1:
    st.markdown("**X-Direction (Normal to Ridge)**")
    st.dataframe(df_x_detail, use_container_width=False)
with tab_col2:
    st.markdown("**Y-Direction (Parallel to Ridge)**")
    st.dataframe(df_y_detail, use_container_width=False)
st.markdown("---")

df_udl = None
fig_leg = None

if convert_loads:
    st.subheader("Converted Uniform Line Loads by Case (kN/m)")
    
    def build_udl_table(dir_label, cp_w, cp_l, cp_rw_neg, cp_rw_pos, cp_rl, is_y_dir=False):
        w_in_max = ((q_max * G * cp_w) - (qh * -gcpi_mag)) / 1000
        w_in_min = ((q_max * G * cp_w) - (qh * gcpi_mag)) / 1000
        l_suction = abs(((qh * G * cp_l) - (qh * gcpi_mag)) / 1000)
        rw_suction = abs(((qh * G * cp_rw_neg) - (qh * gcpi_mag)) / 1000)
        rw_downward = abs(((qh * G * cp_rw_pos) - (qh * -gcpi_mag)) / 1000)
        rl_suction = abs(((qh * G * cp_rl) - (qh * gcpi_mag)) / 1000)
        
        data = [
            {"Zone / Load Case": f"{dir_label} Windward Wall (Max Inward)", "Max Press. (kPa)": round(w_in_max, 2), "Ext Col (kN/m)": round(w_in_max * trib_ext_col, 2), "Int Col (kN/m)": round(w_in_max * trib_int_col, 2), "Rafter (kN/m)": "-"},
            {"Zone / Load Case": f"{dir_label} Windward Wall (Min Inward)", "Max Press. (kPa)": round(w_in_min, 2), "Ext Col (kN/m)": round(w_in_min * trib_ext_col, 2), "Int Col (kN/m)": round(w_in_min * trib_int_col, 2), "Rafter (kN/m)": "-"},
            {"Zone / Load Case": f"{dir_label} Leeward Wall (Max Suction)",  "Max Press. (kPa)": round(l_suction, 2), "Ext Col (kN/m)": round(l_suction * trib_ext_col, 2), "Int Col (kN/m)": round(l_suction * trib_int_col, 2), "Rafter (kN/m)": "-"},
            {"Zone / Load Case": f"{dir_label} WW Roof Max Suction", "Max Press. (kPa)": round(rw_suction, 2), "Ext Col (kN/m)": "-", "Int Col (kN/m)": "-", "Rafter (kN/m)": round(rw_suction * trib_rafter, 2)},
            {"Zone / Load Case": f"{dir_label} WW Roof Max Downward", "Max Press. (kPa)": round(rw_downward, 2), "Ext Col (kN/m)": "-", "Int Col (kN/m)": "-", "Rafter (kN/m)": round(rw_downward * trib_rafter, 2)},
            {"Zone / Load Case": f"{dir_label} LW Roof Max Suction",  "Max Press. (kPa)": round(rl_suction, 2), "Ext Col (kN/m)": "-", "Int Col (kN/m)": "-", "Rafter (kN/m)": round(rl_suction * trib_rafter, 2)},
        ]
        if is_y_dir and roof_type == "Hip Roof":
            data.append({"Zone / Load Case": "Y-Dir Hip End Rafter Suction", "Max Press. (kPa)": round(rw_suction, 2), "Ext Col (kN/m)": "-", "Int Col (kN/m)": "-", "Rafter (kN/m)": round(rw_suction * trib_hip_rafter, 2)})
        return data

    udl_data_all = build_udl_table("X-Dir", cp_w_x, cp_l_x, cp_rw_x_neg, cp_rw_x_pos, cp_rl_x)
    udl_data_all.extend(build_udl_table("Y-Dir", cp_w_y, cp_l_y, cp_rw_y_neg, cp_rw_y_pos, cp_rl_y, is_y_dir=True))
    df_udl = pd.DataFrame(udl_data_all)
    
    udl_col, diag_col = st.columns([2.5, 1])
    with udl_col:
        st.dataframe(df_udl, use_container_width=True)
        
    with diag_col:
        fig_leg, ax_leg = plt.subplots(figsize=(4, 3))
        fig_leg.patch.set_facecolor('#0A192F')
        ax_leg.set_facecolor('#0A192F')
        ax_leg.axis('off')
        
        ax_leg.plot([0, 0, 5, 10, 10], [0, 5, 7.5, 5, 0], color='#666666', lw=2)
        ax_leg.plot([-1, 11], [0, 0], color='#4DA8DA', lw=1.5) 
        ax_leg.arrow(-1.5, 2.5, 1.5, 0, head_width=0.4, head_length=0.4, fc='cyan', ec='cyan', lw=1.5)
        ax_leg.text(-2.0, 2.5, "Inward (+)", color='cyan', ha='right', va='center', fontsize=9, fontweight='bold')
        ax_leg.arrow(10, 2.5, 1.5, 0, head_width=0.4, head_length=0.4, fc='orange', ec='orange', lw=1.5)
        ax_leg.text(12.0, 2.5, "Suction (-)", color='orange', ha='left', va='center', fontsize=9, fontweight='bold')
        ax_leg.arrow(2.5, 6.25, -0.6, 1.2, head_width=0.4, head_length=0.4, fc='orange', ec='orange', lw=1.5)
        ax_leg.text(1.5, 7.6, "Max Suction (-)", color='orange', ha='right', va='bottom', fontsize=9, fontweight='bold')
        ax_leg.arrow(1.5, 8.5, 0.6, -1.2, head_width=0.4, head_length=0.4, fc='cyan', ec='cyan', lw=1.5)
        ax_leg.text(2.3, 8.8, "Max Downward (+)", color='cyan', ha='left', va='bottom', fontsize=9, fontweight='bold')
        ax_leg.arrow(7.5, 6.25, 0.6, 1.2, head_width=0.4, head_length=0.4, fc='orange', ec='orange', lw=1.5)
        ax_leg.text(8.5, 7.6, "Max Suction (-)", color='orange', ha='left', va='bottom', fontsize=9, fontweight='bold')

        ax_leg.set_xlim(-4.5, 14.5)
        ax_leg.set_ylim(-1, 10.5)
        ax_leg.set_title("Load Direction Guide", color='white', fontsize=11, fontweight='bold', pad=5)
        st.pyplot(fig_leg)

    st.markdown("---")

# ==========================================
# HIGH-FIDELITY 2D PLOTTING ENGINE 
# ==========================================
def draw_pressure_envelope(ax, x1, y1, x2, y2, pressure, color, text_offset=1.5):
    dx, dy = x2 - x1, y2 - y1
    length = np.hypot(dx, dy)
    if length == 0: return [ (x1, y1) ], [ (x2, y2) ]
    
    nx, ny = -dy / length, dx / length
    mag = 1.0 + (abs(pressure) * 0.5) 
    
    structure_line = []
    envelope_line = []
    
    t_vals = np.linspace(0, 1, 4) if abs(pressure) < 3 else np.linspace(0, 1, 5) 
    for t in t_vals:
        px, py = x1 + t * dx, y1 + t * dy
        ex, ey = px + nx * mag, py + ny * mag
        structure_line.append((px, py))
        envelope_line.append((ex, ey))
        
        if pressure > 0:
            ax.arrow(ex, ey, -nx * mag, -ny * mag, head_width=0.4, head_length=0.4, fc=color, ec=color, lw=1.5, zorder=5)
        else:
            ax.arrow(px, py, nx * mag, ny * mag, head_width=0.4, head_length=0.4, fc=color, ec=color, lw=1.5, zorder=5)
    
    mid_x, mid_y = x1 + 0.5 * dx, y1 + 0.5 * dy
    text_x, text_y = mid_x + nx * (mag + text_offset), mid_y + ny * (mag + text_offset)
    ax.text(text_x, text_y, f"{pressure:.2f}", color=color, ha='center', va='center', fontweight='bold', zorder=10)
    
    return structure_line, envelope_line

def plot_professional_frame(ax, L_frame, h_frame, r_type, theta_frame, r_ratio_frame, p_wind, p_lee, p_r_wind, p_r_lee, title):
    ax.set_facecolor('#0A192F')
    ax.set_aspect('equal', adjustable='box') 
    
    ax.plot([-0.2*L_frame, 1.2*L_frame], [0, 0], color='#4DA8DA', lw=2, zorder=1)
    
    structure_color = '#666666'
    lw_structure = 2.5
    max_y_limit = h_frame + 5
    dH = (L_frame / 2) * np.tan(np.radians(theta_frame)) if theta_frame > 0 else 0
    Y_eave_low = h_frame - dH
    Y_eave_high = h_frame + dH
    rise_arched = L_frame * r_ratio_frame

    if r_type in ["Gable Roof", "Hip Roof"] and theta_frame > 0:
        windward_wall = [(0, 0), (0, h_frame)]
        roof_windward = [(0, h_frame), (L_frame/2, Y_eave_high)]
        roof_leeward = [(L_frame/2, Y_eave_high), (L_frame, h_frame)]
        leeward_wall = [(L_frame, h_frame), (L_frame, 0)]
        max_y_limit = Y_eave_high + 5
    elif r_type == "Mono slope" and theta_frame > 0:
        windward_wall = [(0, 0), (0, Y_eave_low)]
        roof_windward = [(0, Y_eave_low), (L_frame, Y_eave_high)]
        leeward_wall = [(L_frame, Y_eave_high), (L_frame, 0)]
        max_y_limit = Y_eave_high + 5
    elif r_type == "Arched Roof":
        windward_wall = [(0, 0), (0, h_frame)]
        roof_windward = [(0, h_frame), (L_frame/2, h_frame+rise_arched)]
        roof_leeward = [(L_frame/2, h_frame+rise_arched), (L_frame, h_frame)]
        leeward_wall = [(L_frame, h_frame), (L_frame, 0)]
        max_y_limit = h_frame + rise_arched + 5
    else: 
        windward_wall = [(0, 0), (0, h_frame)]
        roof_windward = [(0, h_frame), (L_frame/2, h_frame)]
        roof_leeward = [(L_frame/2, h_frame), (L_frame, h_frame)]
        leeward_wall = [(L_frame, h_frame), (L_frame, 0)]

    if r_type == "Arched Roof":
        x_arc = np.linspace(0, L_frame, 50)
        y_arc = h_frame + 4 * rise_arched * (x_arc/L_frame) * (1 - x_arc/L_frame)
        ax.plot(x_arc, y_arc, color=structure_color, lw=lw_structure, zorder=2)
        ax.plot([windward_wall[0][0], windward_wall[1][0]], [windward_wall[0][1], windward_wall[1][1]], color=structure_color, lw=lw_structure, zorder=2)
        ax.plot([leeward_wall[0][0], leeward_wall[1][0]], [leeward_wall[0][1], leeward_wall[1][1]], color=structure_color, lw=lw_structure, zorder=2)
    else:
        for seg in [windward_wall, roof_windward, leeward_wall]:
            ax.plot([seg[0][0], seg[1][0]], [seg[0][1], seg[1][1]], color=structure_color, lw=lw_structure, zorder=2)
        if r_type in ["Gable Roof", "Hip Roof", "Flat Roof"]:
             ax.plot([roof_leeward[0][0], roof_leeward[1][0]], [roof_leeward[0][1], roof_leeward[1][1]], color=structure_color, lw=lw_structure, zorder=2)

    t_off = 1.0 
    p_w_mag = abs(p_wind)
    t_off_w = t_off if p_w_mag < 3 else t_off + (p_w_mag * 0.05)

    draw_pressure_envelope(ax, windward_wall[0][0], windward_wall[0][1], windward_wall[1][0], windward_wall[1][1], p_wind, 'cyan' if p_wind > 0 else 'orange', t_off_w)
    draw_pressure_envelope(ax, leeward_wall[0][0], leeward_wall[0][1], leeward_wall[1][0], leeward_wall[1][1], p_lee, 'orange', t_off)

    if r_type == "Mono slope":
        draw_pressure_envelope(ax, roof_windward[0][0], roof_windward[0][1], roof_windward[1][0], roof_windward[1][1], p_r_wind, 'cyan' if p_r_wind > 0 else 'orange', t_off)
    else:
        draw_pressure_envelope(ax, roof_windward[0][0], roof_windward[0][1], roof_windward[1][0], roof_windward[1][1], p_r_wind, 'cyan' if p_r_wind > 0 else 'orange', t_off)
        draw_pressure_envelope(ax, roof_leeward[0][0], roof_leeward[0][1], roof_leeward[1][0], roof_leeward[1][1], p_r_lee, 'orange', t_off)

    ax.set_title(title, color='white', pad=25, fontweight='bold', fontsize=12)
    ax.axis('off')
    ax.set_xlim(-0.3*L_frame, 1.3*L_frame)
    ax.set_ylim(-2, max_y_limit)

st.subheader("Governing 2D Pressure Profiles (kN/m²)")
plot_mode = st.radio(
    "Select Roof Pressure Coefficient for Load Cases:",
    ["Evaluate with Negative Cp (Governs MWFRS Uplift & Overturning)", 
     "Evaluate with Positive Cp (Governs Downward/Inward Forces)"],
    horizontal=True
)

def create_profile_figure(mode):
    fig, axs = plt.subplots(2, 2, figsize=(14, 10))
    fig.patch.set_facecolor('#0A192F')
    
    if mode == "Negative":
        plot_professional_frame(axs[0,0], Lx, h, roof_type, theta, r_ratio, x_w_pos_gcpi, x_l_pos_gcpi, x_rw_negCp_posGcpi, x_rl_posGcpi, f"Wind X-Dir (Load Case 1)\nNeg. WW Roof Cp & +{gcpi_mag} GCpi")
        plot_professional_frame(axs[0,1], Lx, h, roof_type, theta, r_ratio, x_w_neg_gcpi, x_l_neg_gcpi, x_rw_negCp_negGcpi, x_rl_negGcpi, f"Wind X-Dir (Load Case 2)\nNeg. WW Roof Cp & -{gcpi_mag} GCpi")
        plot_professional_frame(axs[1,0], Ly, h, y_plot_type, theta, 0, y_w_pos_gcpi, y_l_pos_gcpi, y_rw_negCp_posGcpi, y_rl_posGcpi, f"Wind Y-Dir (Load Case 1)\nNeg. WW Roof Cp & +{gcpi_mag} GCpi")
        plot_professional_frame(axs[1,1], Ly, h, y_plot_type, theta, 0, y_w_neg_gcpi, y_l_neg_gcpi, y_rw_negCp_negGcpi, y_rl_negGcpi, f"Wind Y-Dir (Load Case 2)\nNeg. WW Roof Cp & -{gcpi_mag} GCpi")
    else:
        plot_professional_frame(axs[0,0], Lx, h, roof_type, theta, r_ratio, x_w_pos_gcpi, x_l_pos_gcpi, x_rw_posCp_posGcpi, x_rl_posGcpi, f"Wind X-Dir (Load Case 3)\nPos. WW Roof Cp & +{gcpi_mag} GCpi")
        plot_professional_frame(axs[0,1], Lx, h, roof_type, theta, r_ratio, x_w_neg_gcpi, x_l_neg_gcpi, x_rw_posCp_negGcpi, x_rl_negGcpi, f"Wind X-Dir (Load Case 4)\nPos. WW Roof Cp & -{gcpi_mag} GCpi")
        plot_professional_frame(axs[1,0], Ly, h, y_plot_type, theta, 0, y_w_pos_gcpi, y_l_pos_gcpi, y_rw_posCp_posGcpi, y_rl_posGcpi, f"Wind Y-Dir (Load Case 3)\nPos. WW Roof Cp & +{gcpi_mag} GCpi")
        plot_professional_frame(axs[1,1], Ly, h, y_plot_type, theta, 0, y_w_neg_gcpi, y_l_neg_gcpi, y_rw_posCp_negGcpi, y_rl_negGcpi, f"Wind Y-Dir (Load Case 4)\nPos. WW Roof Cp & -{gcpi_mag} GCpi")

    plt.tight_layout()
    return fig

fig_neg = create_profile_figure("Negative")
fig_pos = create_profile_figure("Positive")

if "Negative" in plot_mode:
    st.pyplot(fig_neg)
else:
    st.pyplot(fig_pos)


# ==========================================
# PDF GENERATION (FPDF)
# ==========================================
def safe_text(txt):
    """Clean specific characters so FPDF Latin-1 encoding doesn't crash."""
    return str(txt).replace("²", "2").replace("±", "+/-")

def generate_pdf_bytes():
    if not HAS_FPDF: return None

    class PDFReport(FPDF):
        def __init__(self):
            super().__init__(orientation='P', unit='mm', format='A4')
            self.set_auto_page_break(auto=True, margin=15)
            
        def header(self):
            self.rect(5, 5, 200, 287) # A4 Border
            self.set_font('Arial', 'B', 14)
            self.cell(0, 8, 'NSCP 2015 WIND LOAD CALCULATIONS REPORT', 0, 1, 'C')
            self.set_font('Arial', '', 10)
            date_str = calc_date.strftime('%B %d, %Y')
            self.cell(0, 6, f"Project: {project_name}  |  Engineer: {engineer_name}  |  Date: {date_str}", 0, 1, 'C')
            self.line(10, 24, 200, 24)
            self.ln(5)
            
        def footer(self):
            self.set_y(-15)
            self.set_font('Arial', 'I', 8)
            self.cell(0, 10, f'Page {self.page_no()}', 0, 0, 'C')

    pdf = PDFReport()
    pdf.add_page()
    
    # 1. Geometry & Parameters
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "1. Building Geometry & Wind Parameters", 0, 1)
    pdf.set_font("Arial", "", 9)
    
    p_w = 95
    pdf.cell(p_w, 5, f"Plan Dimension X: {Lx} m", 0, 0)
    pdf.cell(p_w, 5, f"Basic Wind Speed (V): {V_kph} kph", 0, 1)
    pdf.cell(p_w, 5, f"Plan Dimension Y: {Ly} m", 0, 0)
    pdf.cell(p_w, 5, f"Exposure Category: {exposure}", 0, 1)
    pdf.cell(p_w, 5, f"Mean Roof Height (h): {h} m", 0, 0)
    pdf.cell(p_w, 5, f"Enclosure: {enclosure}", 0, 1)
    pdf.cell(p_w, 5, f"Roof Config: {roof_type} ({theta} deg)", 0, 0)
    pdf.cell(p_w, 5, f"Topographic Factor (Kzt): {Kzt}", 0, 1)
    pdf.cell(p_w, 5, f"Kh: {kh:.3f}", 0, 0)
    pdf.cell(p_w, 5, f"Directionality Factor (Kd): {Kd}", 0, 1)
    pdf.cell(p_w, 5, f"Velocity Pressure (qh): {qh:.2f} N/m2", 0, 0)
    pdf.cell(p_w, 5, f"Internal Pressure (GCpi): +/-{gcpi_mag}", 0, 1)
    pdf.ln(5)
    
    # 2. Computed Cp
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "2. Computed Pressure Coefficients (Cp)", 0, 1)
    pdf.set_font("Arial", "", 9)
    pdf.cell(p_w, 5, f"Windward Wall: {cp_w_x:.2f}", 0, 0)
    pdf.cell(p_w, 5, f"Leeward Wall (X/Y): {cp_l_x:.2f} / {cp_l_y:.2f}", 0, 1)
    pdf.cell(p_w, 5, f"Side Wall: -0.70", 0, 0)
    pdf.cell(p_w, 5, f"Windward Roof (X): {cp_rw_x_neg:.2f} / +{cp_rw_x_pos:.2f}", 0, 1)
    pdf.cell(p_w, 5, f"Leeward Roof (X): {cp_rl_x:.2f}", 0, 0)
    pdf.cell(p_w, 5, f"Windward Roof (Y): {cp_rw_y_neg:.2f} / +{cp_rw_y_pos:.2f}", 0, 1)
    pdf.cell(p_w, 5, "", 0, 0)
    pdf.cell(p_w, 5, f"Leeward Roof (Y): {cp_rl_y:.2f}", 0, 1)
    pdf.ln(5)

    def draw_pdf_table(df, widths, title):
        pdf.set_font("Arial", "B", 10)
        pdf.cell(0, 8, title, 0, 1)
        pdf.set_font("Arial", "B", 8)
        for col, w in zip(df.columns, widths):
            pdf.cell(w, 6, safe_text(col), 1, 0, 'C')
        pdf.ln()
        pdf.set_font("Arial", "", 8)
        for _, row in df.iterrows():
            for item, w in zip(row, widths):
                pdf.cell(w, 6, safe_text(item), 1, 0, 'C')
            pdf.ln()
        pdf.ln(5)

    if convert_loads and df_udl is not None:
        draw_pdf_table(df_udl, [60, 30, 30, 30, 35], "Converted Uniform Line Loads (kN/m)")
        
    pdf.add_page()
    widths_detail = [40, 15, 18, 10, 15, 18, 15, 29, 29]
    draw_pdf_table(df_x_detail, widths_detail, "Detailed Pressures - X-Direction (Normal to Ridge)")
    draw_pdf_table(df_y_detail, widths_detail, "Detailed Pressures - Y-Direction (Parallel to Ridge)")
    
    # 3. Diagrams (BOTH Negative and Positive Cases are appended)
    tmp_dir = tempfile.mkdtemp()

    # Create Legend Image first
    if fig_leg is not None:
        fig_leg_path = os.path.join(tmp_dir, "legend.png")
        fig_leg.savefig(fig_leg_path, format="png", bbox_inches="tight", dpi=150)
    
    # Render Negative Case Diagrams Page
    pdf.add_page()
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "Governing 2D Pressure Profiles - Evaluated with Negative Cp", 0, 1)
    
    if fig_leg is not None:
        pdf.image(fig_leg_path, x=55, w=100) # Centered legend
        pdf.ln(2)
        
    fig_neg_path = os.path.join(tmp_dir, "profiles_neg.png")
    fig_neg.savefig(fig_neg_path, format="png", bbox_inches="tight", dpi=150)
    pdf.image(fig_neg_path, x=10, w=190)

    # Render Positive Case Diagrams Page
    pdf.add_page()
    pdf.set_font("Arial", "B", 11)
    pdf.cell(0, 8, "Governing 2D Pressure Profiles - Evaluated with Positive Cp", 0, 1)
    
    if fig_leg is not None:
        pdf.image(fig_leg_path, x=55, w=100)
        pdf.ln(2)
        
    fig_pos_path = os.path.join(tmp_dir, "profiles_pos.png")
    fig_pos.savefig(fig_pos_path, format="png", bbox_inches="tight", dpi=150)
    pdf.image(fig_pos_path, x=10, w=190)
    
    # Output the PDF
    tmp_pdf = os.path.join(tmp_dir, "report.pdf")
    pdf.output(tmp_pdf)
    with open(tmp_pdf, "rb") as f:
        pdf_bytes = f.read()
    return pdf_bytes

# Generate and display download button in Sidebar
st.sidebar.subheader("Generate Report")
if HAS_FPDF:
    pdf_data = generate_pdf_bytes()
    safe_filename = f"Wind_Load_Report_{project_name.replace(' ', '_')}.pdf"
    st.sidebar.download_button(
        label="📄 Download A4 PDF Report",
        data=pdf_data,
        file_name=safe_filename,
        mime="application/pdf"
    )
else:
    st.sidebar.error("⚠️ FPDF library not found. Please install it by running:\n`pip install fpdf`")