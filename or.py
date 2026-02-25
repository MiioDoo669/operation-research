import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import linprog
from itertools import combinations

st.set_page_config(page_title="Accurate OR Solver", layout="wide")
st.title("Luu Pyin - OR Solver & Visualizer")

st.sidebar.header("Settings")
obj_type = st.sidebar.selectbox("Goal", ["Maximize Z", "Minimize Z"])
num_vars = st.sidebar.number_input("Variables", 1, 5, 2)
num_cons = st.sidebar.number_input("Constraints", 1, 10, 3)

# --- Objective ---
st.subheader("1. Objective Function")
c_coeffs = []
cols = st.columns(num_vars)
for i in range(num_vars):
    c_coeffs.append(cols[i].number_input(f"x{i+1}", value=1.0, key=f"c{i}"))

c_final = [-x for x in c_coeffs] if obj_type == "Maximize Z" else c_coeffs

# --- Constraints ---
st.subheader("2. Constraints (Select Type per Row)")
A_ub, b_ub = [], []
A_eq, b_eq = [], []
raw_constraints = [] 

for i in range(num_cons):
    row = st.columns(num_vars + 2)
    coeffs = []
    for j in range(num_vars):
        coeffs.append(row[j].number_input(f"C{i+1}:x{j+1}", value=1.0, key=f"a{i}{j}"))
    
    con_type = row[num_vars].selectbox("", ["<=", ">=", "="], key=f"type{i}")
    rhs = row[num_vars+1].number_input(f"RHS {i+1}", value=10.0, key=f"b{i}")
    
    raw_constraints.append({'coeffs': coeffs, 'type': con_type, 'rhs': rhs})
    
    if con_type == "<=":
        A_ub.append(coeffs)
        b_ub.append(rhs)
    elif con_type == ">=":
        A_ub.append([-x for x in coeffs])
        b_ub.append(-rhs)
    else:
        A_eq.append(coeffs)
        b_eq.append(rhs)

# --- Solve & Plot ---
if st.button("Calculate Exact Solution"):
    res = linprog(
        c=c_final, 
        A_ub=A_ub if A_ub else None, 
        b_ub=b_ub if b_ub else None,
        A_eq=A_eq if A_eq else None,
        b_eq=b_eq if b_eq else None,
        method='revised simplex'
    )
    
    if res.success:
        st.success("Optimal Solution Found!")
        final_z = -res.fun if obj_type == "Maximize Z" else res.fun
        
        col_res1, col_res2 = st.columns([1, 3])
        col_res1.metric("Optimal Z", f"{final_z:.4f}")
        
        res_cols = st.columns(num_vars)
        for idx, val in enumerate(res.x):
            res_cols[idx].metric(f"x{idx+1}", f"{val:.4f}")

        # --- Corner Points Analysis & Graphing (Only for 2 Variables) ---
        if num_vars == 2:
            st.divider()
            
            # Intersection Points  Non-negativity constraints 
            all_lines = raw_constraints.copy()
            all_lines.append({'coeffs': [1, 0], 'type': '>=', 'rhs': 0})
            all_lines.append({'coeffs': [0, 1], 'type': '>=', 'rhs': 0})
            
            corners = []
            for c1, c2 in combinations(all_lines, 2):
                matrix_a = np.array([c1['coeffs'], c2['coeffs']])
                matrix_b = np.array([c1['rhs'], c2['rhs']])
                try:
                    point = np.linalg.solve(matrix_a, matrix_b)
                    
                    # feasible
                    is_feasible = True
                    for check in all_lines:
                        val = np.dot(check['coeffs'], point)
                        if check['type'] == '<=' and val > check['rhs'] + 1e-7: is_feasible = False
                        if check['type'] == '>=' and val < check['rhs'] - 1e-7: is_feasible = False
                        if check['type'] == '=' and not np.isclose(val, check['rhs']): is_feasible = False
                    
                    if is_feasible and all(point >= -1e-7):
                        corners.append(tuple(np.round(point, 4)))
                except np.linalg.LinAlgError:
                    continue
            
            unique_corners = list(set(corners))

            # --- Corner Points Table ---
            st.subheader(" Feasible Corner Points & Z-Values")
            corner_list = []
            for p in unique_corners:
                z_at_p = c_coeffs[0]*p[0] + c_coeffs[1]*p[1]
                corner_list.append({"Point (x1, x2)": p, "Z Value": round(z_at_p, 4)})
            
            st.table(corner_list)

            # --- Graphing ---
            st.subheader("Feasible Region Graph")
            
            
            fig, ax = plt.subplots(figsize=(10, 8))
            max_val = max([max(p) for p in unique_corners] + [10]) * 1.3
            x_vals = np.linspace(0, max_val, 400)
            
            for i, con in enumerate(raw_constraints):
                a1, a2 = con['coeffs']
                b = con['rhs']
                if a2 != 0:
                    y_p = (b - a1 * x_vals) / a2
                    ax.plot(x_vals, y_p, label=f"C{i+1}", alpha=0.8)
                else:
                    ax.axvline(x=b/a1, label=f"C{i+1}", alpha=0.8)

            # Shading Feasible Region
            d = np.linspace(0, max_val, 400)
            x1_m, x2_m = np.meshgrid(d, d)
            region = (x1_m >= 0) & (x2_m >= 0)
            for con in raw_constraints:
                a1, a2 = con['coeffs']
                b = con['rhs']
                if con['type'] == "<=": region &= (a1*x1_m + a2*x2_m <= b)
                elif con['type'] == ">=": region &= (a1*x1_m + a2*x2_m >= b)
                else: region &= (np.abs(a1*x1_m + a2*x2_m - b) < 0.1)

            ax.imshow(region.astype(int), extent=(0, max_val, 0, max_val), 
                      origin="lower", cmap="Greys", alpha=0.2)

            # Plot Corner Points
            for p in unique_corners:
                ax.plot(p[0], p[1], 'ko', markersize=4)
                ax.text(p[0], p[1], f" {p}", fontsize=9, verticalalignment='bottom')

            # Optimal Point
            ax.plot(res.x[0], res.x[1], 'ro', markersize=12, label=f"Optimal ({res.x[0]:.2f}, {res.x[1]:.2f})")
            
            ax.set_xlim(0, max_val)
            ax.set_ylim(0, max_val)
            ax.set_xlabel('x1')
            ax.set_ylabel('x2')
            ax.legend()
            ax.grid(True, linestyle='--', alpha=0.5)
            st.pyplot(fig)
            
    else:
        st.error(f"Error: {res.message}")