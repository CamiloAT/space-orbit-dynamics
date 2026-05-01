"""
SIMULADOR FÍSICO DE N-CUERPOS: SOL, TIERRA, LUNA E IMPACTOS DE ASTEROIDES
==========================================================================
- Formulación de N-cuerpos como un sistema de EDOs de primer orden acopladas.
- Integrador numérico matemático RK4 (Runge-Kutta de 4to orden) implementado manualmente.
- Monitorización gráfica en vivo del error de conservación de la energía mecánica total.
- Visualización 2D inmersiva: iluminación estelar, atmósferas, y rastros orbitales.
- Interfaz interactiva: sliders para modificar velocidades planetarias y tiempo computacional (dt).
- Eventos dinámicos: inyección manual de asteroides externos con velocidades hiperbólicas realistas.
- Motor de detección de colisiones mediante hitbox con generación algorítmica de explosiones.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle
from matplotlib.lines import Line2D
import matplotlib.patheffects as pe
from matplotlib.widgets import Slider, Button

# ─────────────────────────────────────────────
#  CONSTANTES FÍSICAS (Sistema de unidades: UA, años, masas solar)
# ─────────────────────────────────────────────
G        = 4 * np.pi**2   # UA³ / (M_sol · año²)
M_SOL    = 1.0            # masas solares
M_TIERRA = 3.003e-6       # masas solares
M_LUNA   = 3.694e-8       # masas solares

# Distancias características
UA = 1.0                  # 1 Unidad Astronómica
D_LUNA = 2.57e-3          # UA ≈ 384,400 km

# Excentricidades reales
ECC_TIERRA = 0.0167       # órbita terrestre
ECC_LUNA   = 0.0549       # órbita lunar

# Velocidades base en perihelio / perigeo
V_TIERRA_BASE = np.sqrt(G * M_SOL  * (1 + ECC_TIERRA) / (UA     * (1 - ECC_TIERRA)))
V_LUNA_BASE   = np.sqrt(G * M_TIERRA * (1 + ECC_LUNA)  / (D_LUNA * (1 - ECC_LUNA)))

# Escalado puramente visual para la Luna (se aplica sólo al dibujar, no a la física)
VISUAL_SCALE_LUNA = 20.0

# Multiplicadores interactivos
mult_v_tierra = 1.0
mult_v_luna = 1.0

# ─────────────────────────────────────────────
#  ESTADO INICIAL  [posiciones (3×2), velocidades (3×2)]
#  Orden inicial de los cuerpos fijos: [Sol, Tierra, Luna]
#  - La Tierra inicializa en su perihelio (x = a*(1-e), y=0)
#  - La Luna inicializa en su perigeo relativo a la Tierra
# ─────────────────────────────────────────────
def condiciones_iniciales():
    """
    Genera y devuelve las matrices de estado (posiciones y velocidades) 
    para los primeros 3 cuerpos principales (Sol, Tierra, Luna) utilizando 
    velocidades precalculadas basadas en órbitas reales.
    """
    r = np.zeros((3, 2))
    v = np.zeros((3, 2))

    # Sol en el origen (0,0). Aproximación de cuerpo central estacionario debido 
    # a su inmensa masa en relación al resto del sistema.
    r[0] = [0.0, 0.0]
    v[0] = [0.0, 0.0]

    # Tierra en perihelio (punto más cercano al Sol)
    r_T = UA * (1 - ECC_TIERRA)
    r[1] = [r_T, 0.0]
    # Se le aplica la magnitud vel base en el eje Y corregida por el slider interactivo
    v[1] = [0.0, V_TIERRA_BASE * mult_v_tierra]

    # Luna en perigeo relativo a la Tierra (posición de mayor cercanía a la Tierra)
    r_L = D_LUNA * (1 - ECC_LUNA)
    r[2] = [r[1][0] + r_L, r[1][1]]
    # Su velocidad se compone de la vel tangencial de la Tierra + vel lunar propia
    v[2] = [v[1][0], v[1][1] + V_LUNA_BASE * mult_v_luna]

    return r, v

# ─────────────────────────────────────────────
#  FÍSICA: Aceleraciones gravitacionales
#  Cálculo de la Gravedad de Newton vectorial
# ─────────────────────────────────────────────
MASAS = np.array([M_SOL, M_TIERRA, M_LUNA])
# Softening (suavizado): un término mínimo introducido para prevenir
# divisiones por 0 o fuerzas que tiendan a infinito durante una colisión cercana
SOFTENING = 1e-8   

def aceleraciones(r):
    """
    Calcula el vector de aceleración para N cuerpos debido a la atracción
    gravitatoria mutua. Se itera todas las combinaciones de pares de cuerpos.
    
    Parámetros:
        r (ndarray): Vector (N, 2) conteniendo coordenadas X e Y de cada cuerpo.
        
    Retorna:
        a (ndarray): Vector (N, 2) de las aceleraciones correspondientes.
    """
    N = r.shape[0]
    a = np.zeros_like(r)
    for i in range(N):
        for j in range(N):
            if i == j:
                continue
            dr = r[j] - r[i]
            dist2 = np.dot(dr, dr) + SOFTENING**2
            dist3 = dist2**1.5
            a[i] += G * MASAS[j] * dr / dist3
    return a

# ─────────────────────────────────────────────
#  INTEGRADOR RK4 MANUAL
# ─────────────────────────────────────────────
def derivadas(r, v):
    """Devuelve (dr/dt, dv/dt) = (v, a(r))"""
    return v.copy(), aceleraciones(r)

def rk4_paso(r, v, dt):
    """Un paso de integración RK4."""
    # k1
    dr1, dv1 = derivadas(r, v)
    # k2
    dr2, dv2 = derivadas(r + 0.5*dt*dr1, v + 0.5*dt*dv1)
    # k3
    dr3, dv3 = derivadas(r + 0.5*dt*dr2, v + 0.5*dt*dv2)
    # k4
    dr4, dv4 = derivadas(r + dt*dr3, v + dt*dv3)

    r_new = r + (dt/6.0) * (dr1 + 2*dr2 + 2*dr3 + dr4)
    v_new = v + (dt/6.0) * (dv1 + 2*dv2 + 2*dv3 + dv4)
    return r_new, v_new

# ─────────────────────────────────────────────
#  ENERGÍA MECÁNICA TOTAL
#  Verificación de la ley de conservación
# ─────────────────────────────────────────────
def energia_total(r, v):
    """
    Calcula la suma de la Energía Cinética (Ec) y la Energía Potencial Gravitatoria (Ep).
    Esta métrica es esencial para evaluar microscópicamente la deriva térmica y el 
    margen de error/precisión del integrador RK4 a lo largo del tiempo de simulación.
    """
    N = r.shape[0]
    # Sumatoria de Energía Cinética = 1/2 * m * v²
    Ec = 0.5 * np.sum(MASAS[:, None] * v**2)
    # Sumatoria de Energía Potencial Gravitatoria por cada par (-G * m1 * m2 / r)
    Ep = 0.0
    for i in range(N):
        for j in range(i+1, N):
            dr = r[j] - r[i]
            dist = np.sqrt(np.dot(dr, dr) + SOFTENING**2)
            Ep -= G * MASAS[i] * MASAS[j] / dist
    return Ec + Ep

# ─────────────────────────────────────────────
#  VISUALIZACIÓN Y ANIMACIÓN
# ─────────────────────────────────────────────
def crear_estrellas(n=350, seed=42):
    rng = np.random.default_rng(seed)
    x = rng.uniform(-1.8, 1.8, n)
    y = rng.uniform(-1.8, 1.8, n)
    s = rng.uniform(0.3, 2.5, n)
    a = rng.uniform(0.3, 1.0, n)
    return x, y, s, a

def main():
    global mult_v_tierra, mult_v_luna

    # ── Parámetros de Simulación en Tiempo Real ──
    dt = 0.0003
    decimacion = 6
    n_frames = 10000

    r_actual, v_actual = condiciones_iniciales()
    E0_actual = energia_total(r_actual, v_actual)

    # Listas vivas para la memoria
    MAX_COLA = 700
    COLA_LUNA  = 300
    pos_T_list = []
    pos_L_list = []
    t_list = []
    E_list = []
    
    asteroides_circles = []
    asteroides_lines = []
    asteroides_labels = []
    asteroides_colas = []
    explosiones = []
    
    tiempo_actual = 0.0

    # ── FIGURA ──
    fig = plt.figure(figsize=(13, 8), facecolor='#03020a')
    fig.subplots_adjust(left=0.02, right=0.72, top=0.95, bottom=0.2) # espació abajo para sliders

    ax_space = fig.add_axes([0.02, 0.25, 0.67, 0.70])
    ax_energy = fig.add_axes([0.74, 0.60, 0.24, 0.35])
    ax_info   = fig.add_axes([0.74, 0.23, 0.24, 0.35])

    # ── Fondo espacial ──
    ax_space.set_facecolor('#03020a')
    ax_space.set_xlim(-1.7, 1.7)
    ax_space.set_ylim(-1.7, 1.7)
    ax_space.set_aspect('equal')
    ax_space.axis('off')

    # Estrellas (estáticas)
    sx, sy, ss, sa = crear_estrellas(350)
    ax_space.scatter(sx, sy, s=ss, c='white', alpha=sa, zorder=0, linewidths=0)

    # Título
    ax_space.set_title('SISTEMA SOL · TIERRA · LUNA', color='#c8d8f0',
                        fontsize=13, fontweight='bold', pad=8,
                        fontfamily='monospace')

    # ── Objetos gráficos ──
    # Trayectoria Tierra (línea)
    linea_tierra, = ax_space.plot([], [], '-', color='#4a9eff', lw=0.8,
                                   alpha=0.5, zorder=2)
    # Trayectoria Luna (línea)
    linea_luna, = ax_space.plot([], [], '-', color='#aaaacc', lw=0.5,
                                 alpha=0.4, zorder=2)

    # Sol
    sol_circle = Circle((0, 0), 0.07, color='#FFD700', zorder=5)
    sol_glow   = Circle((0, 0), 0.11, color='#FF8C00', alpha=0.18, zorder=4)
    ax_space.add_patch(sol_glow)
    ax_space.add_patch(sol_circle)
    # Brillo interior del sol
    sol_inner  = Circle((0, 0), 0.04, color='#FFFACD', alpha=0.7, zorder=6)
    ax_space.add_patch(sol_inner)

    # Tierra
    tierra_circle = Circle((0, 0), 0.022, color='#2a7fff', zorder=7)
    tierra_atm    = Circle((0, 0), 0.030, color='#5aafff', alpha=0.18, zorder=6)
    ax_space.add_patch(tierra_atm)
    ax_space.add_patch(tierra_circle)

    # Luna
    luna_circle = Circle((0, 0), 0.008, color='#cccccc', zorder=8)
    ax_space.add_patch(luna_circle)

    # Textos de etiquetas
    lbl_sol    = ax_space.text(0, -0.12, 'Sol', color='#FFD700',
                                fontsize=7, ha='center', va='top',
                                fontfamily='monospace', zorder=9)
    lbl_tierra = ax_space.text(0, 0, 'Tierra', color='#4a9eff',
                                fontsize=6, ha='left', va='bottom',
                                fontfamily='monospace', zorder=9)
    lbl_luna   = ax_space.text(0, 0, 'Luna', color='#cccccc',
                                fontsize=5, ha='left', va='bottom',
                                fontfamily='monospace', zorder=9)

    # ── Panel de energía ──
    ax_energy.set_facecolor('#0a0a18')
    ax_energy.tick_params(colors='#8899bb', labelsize=7)
    for sp in ax_energy.spines.values():
        sp.set_color('#223355')
    ax_energy.set_title('Error de Energía', color='#8899bb',
                         fontsize=8, fontfamily='monospace')
    ax_energy.set_xlabel('Tiempo (años)', color='#8899bb', fontsize=7)
    ax_energy.set_ylabel('ΔE/E₀', color='#8899bb', fontsize=7)
    linea_energia, = ax_energy.plot([], [], '-', color='#ff6b6b', lw=1)
    ax_energy.set_xlim(0, 1.05)
    ax_energy.set_ylim(0, 1e-5)

    # ── Panel de info ──
    ax_info.set_facecolor('#0a0a18')
    ax_info.axis('off')
    for sp in ax_info.spines.values():
        sp.set_color('#223355')

    info_col1 = [
        "PARÁMETROS FÍSICOS",
        "──────────────────",
        f"G = 4π² UA³/(M☉·año²)",
        f"M☉ = 1.0 M☉",
        f"M⊕ = 3.003×10⁻⁶ M☉",
        f"M☽ = 3.694×10⁻⁸ M☉",
        "",
        "INTEGRADOR",
        "──────────────────",
        "Método: RK4 manual",
        "dt = 3×10⁻⁴ años",
    ]
    
    info_col2 = [
        "ÓRBITAS",
        "──────────────────",
        f"a⊕ = 1.0 UA",
        f"e⊕ = 0.0167",
        f"a☽ = 2.57×10⁻³ UA",
        f"e☽ = 0.0549",
    ]

    for i, line in enumerate(info_col1):
        color = '#c8d8f0' if not line.startswith('─') else '#334466'
        style = 'bold' if line in ("PARÁMETROS FÍSICOS","INTEGRADOR") else 'normal'
        ax_info.text(0.03, 0.85 - i*0.055, line, transform=ax_info.transAxes,
                     color=color, fontsize=6.5, fontfamily='monospace',
                     fontweight=style, va='top')

    for i, line in enumerate(info_col2):
        color = '#c8d8f0' if not line.startswith('─') else '#334466'
        style = 'bold' if line == "ÓRBITAS" else 'normal'
        ax_info.text(0.55, 0.85 - i*0.055, line, transform=ax_info.transAxes,
                     color=color, fontsize=6.5, fontfamily='monospace',
                     fontweight=style, va='top')

    # Texto dinámico: tiempo y error
    txt_tiempo = ax_info.text(0.50, 0.16,
                               "t = 0.000 años", transform=ax_info.transAxes,
                               color='#ffdd88', fontsize=7, fontfamily='monospace',
                               ha='center', va='top')
    txt_error  = ax_info.text(0.50, 0.08,
                               "ΔE/E₀ = 0.000e+00", transform=ax_info.transAxes,
                               color='#ff9988', fontsize=7, fontfamily='monospace',
                               ha='center', va='top')

    # ── SLIDERS Y BOTÓN ──
    axcolor = 'lightgoldenrodyellow'
    ax_vel_tierra = plt.axes([0.22, 0.14, 0.45, 0.03], facecolor=axcolor)
    ax_vel_luna   = plt.axes([0.22, 0.09, 0.45, 0.03], facecolor=axcolor)
    ax_tiempo     = plt.axes([0.22, 0.04, 0.45, 0.03], facecolor=axcolor)
    
    ax_btn_reiniciar = plt.axes([0.72, 0.11, 0.22, 0.04])
    ax_btn_estables  = plt.axes([0.72, 0.04, 0.22, 0.04])
    ax_btn_asteroide = plt.axes([0.72, 0.18, 0.22, 0.04])

    slider_vt = Slider(ax_vel_tierra, 'Velocidad de Tierra', 0.1, 3.0, valinit=1.0)
    slider_vl = Slider(ax_vel_luna, 'Velocidad de Luna', 0.1, 3.0, valinit=1.0)
    slider_dt = Slider(ax_tiempo, 'Paso de Tiempo (dt)', 0.00005, 0.001, valinit=0.0003, valfmt='%0.5f')

    # Cambiar el color de los textos de los sliders para que se vean en el fondo oscuro
    for s in [slider_vt, slider_vl, slider_dt]:
        s.label.set_color('#c8d8f0')  # Color claro para el nombre
        s.valtext.set_color('#c8d8f0') # Color claro para el número

    btn_reiniciar = Button(ax_btn_reiniciar, 'Aplicar Cambios', color=axcolor, hovercolor='0.975')
    btn_estables  = Button(ax_btn_estables, 'Condiciones Estables', color='#88ff88', hovercolor='#ccffcc')
    btn_asteroide = Button(ax_btn_asteroide, 'Añadir Asteroide', color='#ffaa88', hovercolor='#ffccaa')

    def anadir_asteroide(event):
        global MASAS
        nonlocal r_actual, v_actual, E0_actual
        
        # Generar posición aleatoria (lejos, para que se vea entrar)
        ang = np.random.uniform(0, 2 * np.pi)
        dist = np.random.uniform(1.2, 1.8)
        pos = np.array([dist * np.cos(ang), dist * np.sin(ang)])
        
        # Generar velocidad alta para que entre, se desvíe un poco y salir (trayectoria hiperbólica)
        v_mag = np.random.uniform(12.0, 18.0)
        # Ángulo hacia el interior del sistema (con un leve desvío para que no siempre choque con el sol)
        v_ang = ang + np.pi + np.random.uniform(-0.5, 0.5)
        vel = np.array([v_mag * np.cos(v_ang), v_mag * np.sin(v_ang)])
        
        # Añadir al estado
        r_actual = np.vstack([r_actual, pos])
        v_actual = np.vstack([v_actual, vel])
        
        # Actualizar masas (1% de la luna)
        m_ast = 0.01 * M_LUNA
        MASAS = np.append(MASAS, m_ast)
        
        # Crear elementos visuales
        c = Circle(pos, 0.01, color='#ffaa88', zorder=7)
        ax_space.add_patch(c)
        asteroides_circles.append(c)
        
        l, = ax_space.plot([], [], '-', color='#ffaa88', lw=0.6, alpha=0.6, zorder=2)
        asteroides_lines.append(l)
        
        lbl = ax_space.text(pos[0], pos[1], 'Ast.', color='#ffaa88', fontsize=5, fontfamily='monospace', zorder=9)
        asteroides_labels.append(lbl)
        
        asteroides_colas.append([])
        
        # Recalcular energía para evitar un salto artificial en la gráfica de error
        E0_actual = energia_total(r_actual, v_actual)

    btn_asteroide.on_clicked(anadir_asteroide)

    def reiniciar(event):
        global MASAS
        nonlocal r_actual, v_actual, E0_actual, tiempo_actual, pos_T_list, pos_L_list, t_list, E_list, dt
        global mult_v_tierra, mult_v_luna
        mult_v_tierra = slider_vt.val
        mult_v_luna = slider_vl.val
        dt = slider_dt.val
        
        r_actual, v_actual = condiciones_iniciales()
        MASAS = np.array([M_SOL, M_TIERRA, M_LUNA])
        E0_actual = energia_total(r_actual, v_actual)
        tiempo_actual = 0.0
        
        pos_T_list.clear() # Limpiar arrays locales
        pos_L_list.clear()
        t_list.clear()
        E_list.clear()
        
        for c in asteroides_circles: c.remove()
        for l in asteroides_lines: l.remove()
        for lbl in asteroides_labels: lbl.remove()
        for exp in explosiones:
            for el in exp['elements']: el['patch'].remove()
            for l in exp['lineas']: l['line'].remove()
        explosiones.clear()
        asteroides_circles.clear()
        asteroides_lines.clear()
        asteroides_labels.clear()
        asteroides_colas.clear()
        
        ax_energy.set_xlim(0, 1.05)
        ax_energy.set_ylim(0, 1e-5)

    def set_estables(event):
        slider_vt.set_val(1.0)
        slider_vl.set_val(1.0)
        slider_dt.set_val(0.0003)
        reiniciar(event)

    btn_reiniciar.on_clicked(reiniciar)
    btn_estables.on_clicked(set_estables)

    # ── FUNCIÓN DE ANIMACIÓN ──
    def init():
        linea_tierra.set_data([], [])
        linea_luna.set_data([], [])
        linea_energia.set_data([], [])
        return (linea_tierra, linea_luna, tierra_circle, tierra_atm,
                luna_circle, linea_energia, txt_tiempo, txt_error,
                lbl_tierra, lbl_luna)

    def actualizar(frame):
        nonlocal r_actual, v_actual, tiempo_actual, dt, E0_actual

        # Leer en vivo la velocidad desde los sliders si lo deseamos (para fluidez temporal real)
        dt = slider_dt.val

        for _ in range(decimacion):
            r_actual, v_actual = rk4_paso(r_actual, v_actual, dt)
            tiempo_actual += dt

        E_val = energia_total(r_actual, v_actual)
        e_rel = np.abs((E_val - E0_actual) / np.abs(E0_actual))

        pos_T_list.append(r_actual[1].copy())
        pos_L_list.append(r_actual[2].copy())
        t_list.append(tiempo_actual)
        E_list.append(e_rel)

        if len(pos_T_list) > MAX_COLA:
            pos_T_list.pop(0)
            pos_L_list.pop(0)
            t_list.pop(0)
            E_list.pop(0)

        # Posiciones actuales (físicas)
        p_sol    = r_actual[0]
        p_tierra = r_actual[1]
        p_luna_fisica = r_actual[2]

        # Posición visual (exagerada respecto a la tierra para verse en la simulación global)
        p_luna = p_tierra + (p_luna_fisica - p_tierra) * VISUAL_SCALE_LUNA

        # Actualizar círculos
        tierra_circle.center = p_tierra
        tierra_atm.center    = p_tierra
        luna_circle.center   = p_luna

        # Actualizar sol
        sol_circle.center = p_sol
        sol_glow.center   = p_sol
        sol_inner.center  = p_sol

        # Trayectoria Tierra (cola)
        pos_T_arr = np.array(pos_T_list)
        if len(pos_T_arr) > 0:
            linea_tierra.set_data(pos_T_arr[:, 0], pos_T_arr[:, 1])

        # Trayectoria Luna (cola visual)
        if len(pos_T_list) > 0:
            start_idx = max(0, len(pos_T_list) - COLA_LUNA)
            T_cola = np.array(pos_T_list[start_idx:])
            L_cola_fisica = np.array(pos_L_list[start_idx:])
            L_cola_visual = T_cola + (L_cola_fisica - T_cola) * VISUAL_SCALE_LUNA
            linea_luna.set_data(L_cola_visual[:, 0], L_cola_visual[:, 1])

        # Actualizar asteroides y colisiones
        radios_colision = {0: 0.08, 1: 0.025, 2: 0.012} # Radios aproximados físicos/visuales aumentados para impacto
        
        for i in range(len(asteroides_circles)):
            idx = 3 + i
            if MASAS[idx] == 0.0:
                continue
                
            p_ast = r_actual[idx]
            
            # Detectar colisión
            colisión = False
            for t_idx, radio in radios_colision.items():
                if np.linalg.norm(p_ast - r_actual[t_idx]) < radio:
                    colisión = True
                    break
                    
            if colisión:
                # 1. Crear efectos visuales
                onda = Circle((p_ast[0], p_ast[1]), 0.01, color='#ffaa33', fill=False, lw=2, alpha=1.0, zorder=10)
                ax_space.add_patch(onda)
                centro = Circle((p_ast[0], p_ast[1]), 0.005, color='#ffffff', fill=True, alpha=1.0, zorder=11)
                ax_space.add_patch(centro)
                
                lineas = []
                for ang in np.linspace(0, 2*np.pi, 8, endpoint=False):
                    l, = ax_space.plot([p_ast[0], p_ast[0]], [p_ast[1], p_ast[1]], color='#ffdd55', lw=1.5, alpha=1.0, zorder=10)
                    lineas.append({'line': l, 'ang': ang})
                    
                explosiones.append({
                    'pos': p_ast.copy(),
                    'elements': [{'patch': onda, 'type': 'onda'}, {'patch': centro, 'type': 'centro'}],
                    'lineas': lineas,
                    'age': 0, 'max_age': 25
                })
                
                # 2. Desactivar el asteroide (física)
                MASAS[idx] = 0.0
                r_actual[idx] = np.array([99999.0, 99999.0])
                v_actual[idx] = np.array([0.0, 0.0])
                
                # 3. Ocultar visuales
                asteroides_circles[i].set_visible(False)
                asteroides_lines[i].set_visible(False)
                asteroides_labels[i].set_visible(False)
                
                # 4. Ajustar referencia de energía para gráfica
                E0_actual = energia_total(r_actual, v_actual)
                continue
                
            # Si no colisiona, se dibuja normalmente
            asteroides_circles[i].center = (p_ast[0], p_ast[1])
            asteroides_labels[i].set_position((p_ast[0] + 0.015, p_ast[1] + 0.015))
            
            asteroides_colas[i].append(p_ast.copy())
            if len(asteroides_colas[i]) > MAX_COLA:
                asteroides_colas[i].pop(0)
            
            cola_arr = np.array(asteroides_colas[i])
            if len(cola_arr) > 0:
                asteroides_lines[i].set_data(cola_arr[:, 0], cola_arr[:, 1])

        # Animar explosiones
        for exp in explosiones[:]:
            exp['age'] += 1
            if exp['age'] > exp['max_age']:
                for el in exp['elements']: el['patch'].remove()
                for l in exp['lineas']: l['line'].remove()
                explosiones.remove(exp)
            else:
                prog = exp['age'] / exp['max_age']
                inv_prog = 1.0 - prog
                for el in exp['elements']:
                    if el['type'] == 'onda':
                        el['patch'].set_radius(0.01 + prog * 0.15)
                        el['patch'].set_alpha(inv_prog)
                    elif el['type'] == 'centro':
                        el['patch'].set_radius(0.005 + prog * 0.04)
                        el['patch'].set_alpha(max(0, inv_prog - 0.2))
                p = exp['pos']
                for l in exp['lineas']:
                    a = l['ang']
                    d_min = 0.01 + prog * 0.05
                    d_max = 0.02 + prog * 0.15
                    l['line'].set_data([p[0]+d_min*np.cos(a), p[0]+d_max*np.cos(a)], 
                                       [p[1]+d_min*np.sin(a), p[1]+d_max*np.sin(a)])
                    l['line'].set_alpha(inv_prog)

        # Etiquetas
        lbl_tierra.set_position((p_tierra[0] + 0.03, p_tierra[1] + 0.03))
        lbl_luna.set_position((p_luna[0] + 0.015, p_luna[1] + 0.015))

        # Panel de energía
        if tiempo_actual > ax_energy.get_xlim()[1]:
            ax_energy.set_xlim(0, tiempo_actual + 1.0)
        
        max_e = max(E_list) if E_list else 1e-5
        if max_e > ax_energy.get_ylim()[1]:
            ax_energy.set_ylim(0, max_e * 1.5)
            
        linea_energia.set_data(t_list, E_list)

        # Textos
        txt_tiempo.set_text(f"t = {tiempo_actual:.3f} años")
        txt_error.set_text(f"ΔE/E₀ = {e_rel:.2e}")

        return (linea_tierra, linea_luna, tierra_circle, tierra_atm,
                luna_circle, sol_circle, sol_glow, sol_inner,
                linea_energia, txt_tiempo, txt_error, lbl_tierra, lbl_luna)

    # ── EJECUTAR ANIMACIÓN ──
    # Usamos blit=False ahora porque si cambian los limites de energía necesitamos blit completo 
    # o podríamos configurar axes manualmente.
    ani = animation.FuncAnimation(
        fig, actualizar,
        frames=n_frames,
        init_func=init,
        interval=35,
        blit=False
    )

    print("Iniciando animación... (cierra la ventana para terminar)")

    plt.show()

if __name__ == '__main__':
    main()