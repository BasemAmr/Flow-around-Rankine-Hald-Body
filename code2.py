import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as patches

def calculate_half_body_flow():
    # ==========================================
    # 1. Define Flow Parameters
    # ==========================================
    U = 10.0       # Uniform freestream velocity (m/s)
    b = 1.0        # Distance from source to stagnation point (m)
    rho = 1.225    # Fluid density (kg/m^3)
    P0 = 101325.0  # Freestream static pressure (Pa)

    # Source Strength (m) derived from b
    # m = 2 * pi * U * b
    m_strength = 2 * np.pi * U * b
    
    # Stream function value for the body surface
    psi_body = m_strength / 2.0
    
    # Asymptotic half-thickness (y at x -> infinity)
    # y_inf = m / (2 * U) = (2 * pi * U * b) / (2 * U) = pi * b
    y_asymp = np.pi * b

    print(f"Flow Parameters:")
    print(f"  U = {U} m/s")
    print(f"  b = {b} m")
    print(f"  Asymptotic Half-Thickness (y_inf) = {y_asymp:.4f} m")

    # ==========================================
    # 2. Surface Calculations
    # ==========================================
    # Define theta range for top half (0 to pi)
    # We use a dense grid near 0 to capture the downstream behavior well
    theta_surface = np.linspace(0.005, np.pi - 0.005, 1000)
    
    # Radius r for the body surface: r = b(pi - theta)/sin(theta)
    r_surface = b * (np.pi - theta_surface) / np.sin(theta_surface)
    
    # Cartesian coordinates
    x_surface = r_surface * np.cos(theta_surface)
    y_surface = r_surface * np.sin(theta_surface)
    
    # --- Calculate Normals for Pressure Loading Plot ---
    # Calculate gradients (tangent components)
    dx = np.gradient(x_surface)
    dy = np.gradient(y_surface)
    alpha = np.arctan2(dy, dx) # Tangent angle
    beta = alpha + np.pi / 2   # Normal angle (outward)

    # --- Aerodynamic Calculations ---
    # Velocity squared on surface: V^2 = U^2 * (1 + 2(b/r)cos(theta) + (b/r)^2)
    term_br = b / r_surface
    V2_surface = U**2 * (1 + 2 * term_br * np.cos(theta_surface) + term_br**2)
    
    # Pressure: Bernoulli P + 0.5*rho*V^2 = P0 + 0.5*rho*U^2
    P_surface = P0 + 0.5 * rho * (U**2 - V2_surface)
    
    # Cp = 1 - (V/U)^2
    Cp_surface = 1 - (V2_surface / U**2)

    # Create DataFrame
    df_surface = pd.DataFrame({
        'theta': theta_surface,
        'x': x_surface,
        'y': y_surface,
        'Cp': Cp_surface,
        'Pressure': P_surface,
        'normal_x': np.cos(beta),
        'normal_y': np.sin(beta)
    })
    
    # Filter for plotting range
    limit_x = 80 * b
    df_plot = df_surface[df_surface['x'] < limit_x].copy()

    # --- Calculate "Pressure Skin" Coordinates ---
    # Scale factor for visualization
    scale_factor = 1.5 * b 
    
    df_plot['x_cp_skin'] = df_plot['x'] + df_plot['Cp'] * scale_factor * df_plot['normal_x']
    df_plot['y_cp_skin'] = df_plot['y'] + df_plot['Cp'] * scale_factor * df_plot['normal_y']

    # ==========================================
    # 3. Flow Field Mesh (Streamlines)
    # ==========================================
    x_range = np.linspace(-2 * b, limit_x, 400)
    y_range = np.linspace(-3 * b, 4 * b, 300) # Extended Y for thickness visualization
    X, Y = np.meshgrid(x_range, y_range)
    
    R = np.sqrt(X**2 + Y**2)
    Theta = np.arctan2(Y, X)
    R[R < 0.05 * b] = np.nan
    
    Psi = U * Y + (m_strength / (2 * np.pi)) * Theta

    # ==========================================
    # 4. Figure 1: General Flow & Data Analysis
    # ==========================================
    fig1 = plt.figure(figsize=(12, 10))
    gs1 = fig1.add_gridspec(2, 2)
    
    # Streamlines
    ax1 = fig1.add_subplot(gs1[0, :])
    ax1.contour(X, Y, Psi, levels=50, colors='blue', linewidths=0.5, alpha=0.3)
    ax1.contour(X, Y, Psi, levels=[-psi_body, psi_body], colors='k', linewidths=2.0)
    ax1.fill_between(df_plot['x'], df_plot['y'], -df_plot['y'], color='#dddddd')
    ax1.set_title(f'Figure 1: Rankine Half-Body Streamlines ($U={U}$ m/s)', fontsize=14)
    ax1.set_aspect('equal')
    ax1.set_xlim(-2 * b, 20 * b)
    ax1.set_ylim(-3 * b, 5 * b)

    # Pressure P
    ax2 = fig1.add_subplot(gs1[1, 0])
    ax2.plot(df_plot['x'], df_plot['Pressure'], 'g-', linewidth=2)
    ax2.set_title('Pressure Distribution', fontsize=12)
    ax2.set_xlabel('x (m)')
    ax2.set_ylabel('Pressure (Pa)')
    ax2.grid(True)

    # Cp
    ax3 = fig1.add_subplot(gs1[1, 1])
    ax3.plot(df_plot['x'], df_plot['Cp'], 'm-', linewidth=2)
    ax3.set_title('Pressure Coefficient ($C_p$)', fontsize=12)
    ax3.set_xlabel('x (m)')
    ax3.set_ylabel('$C_p$')
    ax3.grid(True)
    
    plt.tight_layout()
    print("Figure 1 generated.")

    # ==========================================
    # 5. Figure 2: Detailed Pressure Loading Diagram
    # ==========================================
    fig2, ax_load = plt.subplots(figsize=(14, 10))
    
    # A. Draw Body & Asymptotic Limit
    ax_load.plot(df_plot['x'], df_plot['y'], 'k-', linewidth=3, label='Body Surface')
    ax_load.fill_between(df_plot['x'], df_plot['y'], 0, color='#f0f0f0') # Only filling top half for clarity
    
    # Asymptotic line y = pi * b
    ax_load.axhline(y_asymp, color='black', linestyle='-.', linewidth=1.5, alpha=0.7)
    ax_load.text(5*b, y_asymp + 0.1*b, f'Asymptotic Limit: $y = \pi b = {y_asymp:.2f}$ m', fontsize=10)

    # B. Draw Pressure Skin (Excess vs Deficit)
    
    # Region 1: Excess Pressure (Compression, Cp > 0)
    mask_pos = df_plot['Cp'] >= 0
    if np.any(mask_pos):
        x_poly = np.concatenate([df_plot.loc[mask_pos, 'x'], df_plot.loc[mask_pos, 'x_cp_skin'][::-1]])
        y_poly = np.concatenate([df_plot.loc[mask_pos, 'y'], df_plot.loc[mask_pos, 'y_cp_skin'][::-1]])
        ax_load.fill(x_poly, y_poly, color='#ff6666', alpha=0.7, label='Excess Pressure ($C_p > 0$)')

    # Region 2: Deficit Pressure (Suction, Cp < 0)
    mask_neg = df_plot['Cp'] < 0
    if np.any(mask_neg):
        x_poly = np.concatenate([df_plot.loc[mask_neg, 'x'], df_plot.loc[mask_neg, 'x_cp_skin'][::-1]])
        y_poly = np.concatenate([df_plot.loc[mask_neg, 'y'], df_plot.loc[mask_neg, 'y_cp_skin'][::-1]])
        ax_load.fill(x_poly, y_poly, color='#6666ff', alpha=0.7, label='Pressure Deficit ($C_p < 0$)')

    # Ribs for visualization
    step = 15
    for i in range(0, len(df_plot), step):
        if df_plot.iloc[i]['x'] > limit_x: continue
        x1, y1 = df_plot.iloc[i]['x'], df_plot.iloc[i]['y']
        x2, y2 = df_plot.iloc[i]['x_cp_skin'], df_plot.iloc[i]['y_cp_skin']
        color = 'red' if df_plot.iloc[i]['Cp'] >= 0 else 'blue'
        ax_load.plot([x1, x2], [y1, y2], color=color, linewidth=0.5, alpha=0.4)

    # C. Physics Explanations & Equations
    
    # Stagnation Point
    ax_load.annotate('Stagnation Point\n$V=0, C_p=1$\nMax Excess Pressure', 
                     xy=(-b, 0), xytext=(-b-1.5, 1.0),
                     arrowprops=dict(facecolor='black', shrink=0.05))

    # Suction Peak
    min_cp_idx = df_plot['Cp'].idxmin()
    min_cp_x = df_plot.loc[min_cp_idx, 'x']
    min_cp_y = df_plot.loc[min_cp_idx, 'y']
    ax_load.annotate('Max Suction (Velocity Peak)\n$V > U_{\infty}, C_p < 0$',
                     xy=(min_cp_x, min_cp_y), xytext=(min_cp_x, min_cp_y + 1.5),
                     arrowprops=dict(facecolor='blue', shrink=0.05))

    # Downstream Recovery
    ax_load.annotate('Downstream Recovery\nSurface straightens ($\theta \\to 0$)\n$V \\to U_{\infty}, C_p \\to 0$',
                     xy=(5*b, 3*b), xytext=(3*b, 4.5*b),
                     arrowprops=dict(facecolor='green', shrink=0.05))

    # Equations Text Box
    eq_text = (
        r"$\bf{Physics\ Equations:}$" + "\n"
        r"1. Bernoulli: $P + \frac{1}{2}\rho V^2 = P_{\infty} + \frac{1}{2}\rho U_{\infty}^2$" + "\n"
        r"2. Coefficient: $C_p = \frac{P - P_{\infty}}{q_{\infty}} = 1 - \left(\frac{V}{U_{\infty}}\right)^2$" + "\n"
        r"3. Asymptotic Width: $y(x \to \infty) = \pi b$"
    )
    props = dict(boxstyle='round', facecolor='wheat', alpha=0.3)
    ax_load.text(-1.5*b, 3.5*b, eq_text, fontsize=11, bbox=props)

    # Axes setup
    ax_load.set_title('Figure 2: Detailed Pressure Loading Diagram (Top Surface)\nVisualizing Excess vs Deficit Pressure Normal to Surface', fontsize=14, fontweight='bold')
    ax_load.set_xlabel('x (m)')
    ax_load.set_ylabel('y (m)')
    ax_load.set_aspect('equal')
    ax_load.set_xlim(-2.5 * b, 7 * b)
    ax_load.set_ylim(-0.5 * b, 5.5 * b)
    ax_load.legend(loc='lower right')
    ax_load.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()
    print("Figure 2 generated with detailed physics explanation.")

if __name__ == "__main__":
    calculate_half_body_flow()