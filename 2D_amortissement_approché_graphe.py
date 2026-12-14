# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 14:58:15 2026

@author: adele
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# =============================================================================
# Constantes 
# =============================================================================

# Tambour
R = 0.25              # Rayon du tambour (25 cm)
c = 150.0             # Célérité des ondes sur la membrane (m/s)
gamma = 65.0          # Amortissement fort pour observer le retour au repos (s^-1)


# Maillage spatial carré [-R, R] x [-R, R]
N = 120               # Nombre de points sur une longueur (grille 120x120)
x = np.linspace(-R, R, N)
y = np.linspace(-R, R, N)
dx = (2.0 * R) / (N - 1)  # Environ = 0.005
X, Y = np.meshgrid(x, y)    
# Fait de x, y qui sont des tableaux 1D, des tableaux 2D X et Y 


# Discrétisation temporelle 
# Condition CFL en 2D : r <= 1 / sqrt(2) (~0.707)
r = 1/np.sqrt(2)
dt = r * dx / c
duree = 0.06          # Durée simulée (60 ms)
Nt = int(duree / dt)




# =============================================================================
# Condition initiale : impact de baguette (gaussienne 2D)
# =============================================================================
x0, y0 = 0.08, 0.04   # Point d'impact décentré
h = 0.005             # Enfoncement initial (5 mm)
largeur = 0.025       # Rayon de l'impact de la baguette

z_passe = -h * np.exp(-((X - x0)**2 + (Y - y0)**2) / (2.0 * largeur**2))

# Conditions initiales et mise à 0.0 des points hors du tambour

def appliquer_contour(z, valeur_exterieur=0.0):
    resultat = z.copy()
    resultat[X**2 + Y**2 >= R**2] = valeur_exterieur
    return resultat


# Premier pas de temps (vitesse initiale nulle)
z_present = np.zeros((N, N))
z_present[1:-1, 1:-1] = z_passe[1:-1, 1:-1] + 0.5 * (r**2) * (
    z_passe[2:, 1:-1] + z_passe[:-2, 1:-1]+ z_passe[1:-1, 2:] + z_passe[1:-1, :-2]
    - 4.0 * z_passe[1:-1, 1:-1])

z_passe = appliquer_contour(z_passe, 0.0)
z_present = appliquer_contour(z_present, 0.0)

z_futur = np.zeros((N, N))
c1 = 1.0 / (1.0 + gamma * dt)
c2 = 1.0 - gamma * dt
r2 = r**2

# =============================================================================
# 3. Calcul de la propagation 2D
# =============================================================================
pas_sauvegarde = 5
historique_z = []
historique_t = []

for n in range(2, Nt):
    if n % pas_sauvegarde == 0:
        # 2. Pour l'affichage (on met np.nan à l'extérieur)
        etat_affiche = appliquer_contour(z_present, np.nan)
        historique_z.append(etat_affiche)
        historique_t.append(n * dt)

    # Schéma FDTD 2D vectorisé
    z_futur[1:-1, 1:-1] = c1 * (
        2.0 * z_present[1:-1, 1:-1]
        - c2 * z_passe[1:-1, 1:-1]
        + r2 * (
            z_present[2:, 1:-1] + z_present[:-2, 1:-1]
            + z_present[1:-1, 2:] + z_present[1:-1, :-2]
            - 4.0 * z_present[1:-1, 1:-1]
        )
    )
    
    # Condition aux limites : bord circulaire fixe à 0
    z_futur = appliquer_contour(z_futur, 0.0)
    z_passe[:] = z_present
    z_present[:] = z_futur

# =============================================================================
# 4. Animation vue de dessus (carte de couleurs)
# =============================================================================
fig, ax = plt.subplots(figsize=(7, 6))

im = ax.imshow(
    historique_z[0],
    extent=[-R, R, -R, R],
    origin='lower',
    cmap='RdBu_r',
    vmin=-0.35 * h,
    vmax=0.35 * h,
    animated=True
)
plt.colorbar(im, ax=ax, label='Déplacement vertical z (m)')

# Dessin du cerclage métallique du tambour
cercle = plt.Circle((0, 0), R, color='black', fill=False, linewidth=3)
ax.add_patch(cercle)
ax.plot(x0, y0, 'ko', markersize=4, label='Impact baguette')

ax.set_xlabel('x (m)')
ax.set_ylabel('y (m)')
ax.legend(loc='upper right')
title_text = ax.set_title('', fontweight='bold')

def animate(i):
    im.set_array(historique_z[i])
    title_text.set_text(
        f'Tambour 2D amorti (t = {historique_t[i]*1000:.1f} ms | γ = {gamma} s⁻¹)'
    )
    return im, title_text

anim = animation.FuncAnimation(
    fig, animate, frames=len(historique_z), interval=30, blit=True
)

plt.tight_layout()
plt.show()