# -*- coding: utf-8 -*-
"""
Created on Tue Oct 13 11:01:12 2026

@author: adele
"""

import numpy as np
import matplotlib.pyplot as plt 
import matplotlib.animation as animation


# =============================================================================
# Constantes 
# =============================================================================

# Corde
L = 1.0      #Longueur de la corde (1 mètre)
f = 220.0       #fréquence de la note 220 Hz
T = 1 / f
c = 2.0 * L * f    #Célérité de l'onde c = 2 * L * f1 (440 m/s)
h = 0.01            #hauteur du pincement initial en m
x0 = 0.3 * L        # Emplacement du pincement

# Amortissement
gamma = 70       # Coefficient d'amortissement (dissipation du son dans l'air)

# Maillage spatial 
Nx = 200                
x = np.linspace(0, L, Nx)  # maillage
dx = L / (Nx - 1)         

r = 1.0            #nombre de Courant (stabilite optimale c'est 1.0 askip)

# Discrétisation temporelle 
dt = r * dx / c            # Pas de temps impose par la condition CFL (Courant–Friedrichs–Lewy)
N_periodes = 6             # Nombre de vibrations complètes à afficher
Nt = int(N_periodes * T / dt)


# ==============================================================================
# Condition initiale (forme de triangle)
# ==============================================================================

# Profil initial de la corde à t = 0 (forme de triangle avec un pic en x0)

# y_passe est la position de la corde au temps t-1 pour tout instant t 
# Ici on écrit y_passe à l'instant t = 0 

y_passe = np.zeros(Nx)     

for i in range(Nx):
    if x[i] <= x0:
        y_passe[i] = (h / x0) * x[i]         # Montée
    else:
        y_passe[i] = (h / (L - x0)) * (L - x[i])  # Descente


# Ici y_present est l'état de la corde à l'instant t = 1*dt 
y_present = np.zeros(Nx)
# Conditions aux limites imposes y[0] = y[L] = 0

# La formule est : y_i = 1/2 * r**2 * (y_i+1 - 2 * y_i + y_i+1) avce tous les y à t = n = 0

y_present[1:-1] = y_passe[1 :-1] + 1/2*r**2 * (y_passe[2:] - 2*y_passe[1:-1] + y_passe[:-2])


# Coefficients précalculés pour simplifier le calcul de l'amortissement
c1 = 1.0 / (1.0 + gamma * dt)
c2 = 1.0 - gamma * dt

# Initialisation de y_futur
y_futur = np.zeros(Nx)

# =============================================================================
# Corps du programme
# =============================================================================

y = [None] * Nt
y[0] = y_passe.copy()    # .copy() indispensable pour figer l'instant n
y[1] = y_present.copy()  # sinon y[0] contient y_passe et se met à jour au fur et à mesure que y_passe se met à jour.

for n in range(2, Nt):
    y_futur[1:-1] = c1 * (
        2 * y_present[1:-1]
        - c2 * y_passe[1:-1]
        + (r**2) * (y_present[2:] - 2 * y_present[1:-1] + y_present[:-2]))
    
    y_futur[0] = 0.0
    y_futur[-1] = 0.0

    y_passe[:] = y_present[:]
    y_present[:] = y_futur[:]

    y[n] = y_futur.copy()  # .copy() indispensable pour figer l'instant n

# =============================================================================
# Animation
# =============================================================================

fig, ax = plt.subplots(figsize=(10, 5))
line, = ax.plot([], [], linewidth=2.5, label='Corde y(x,t)')
ax.set_xlim(0, L)
ax.set_ylim(-1.3 * h, 1.3 * h)
ax.set_xlabel('Position sur la corde x (m)', fontsize=11)
ax.set_ylabel('Déplacement y(x,t) (m)', fontsize=11)
title_text = ax.set_title('', fontsize=12, fontweight='bold')
ax.axhline(0, color='black', linestyle=':', alpha=0.5)
ax.plot(x0, h, 'ro', label='Point de pincement initial (x0, h)')
ax.legend(loc='upper right')

pas_affichage = 10     # Affiche 1 image tous les 10 pas de temps pour accélérer l'animation

# En effet, avec Nt = 2000, afficher 2000 images à 60 images par secondes prendrait plus de 30 secondes 
# Donc, on ne retient que temps_images = [0,10,20,30,40,50,...]

temps_images = range(0, Nt, pas_affichage)   # En secondes 

def animate(i):
    # i est l'emplacement de la photo dans la liste y 
    
    idt = int(i * dt)  # Temps en secondes de l'image 
    line.set_data(x, y[i])
    title_text.set_text(
        f'Vibration de la corde pincée (t = {idt*1000:.2f} ms | t = {idt/T:.2f} T)')
    return line, title_text

fps = 60   # Images par secondes 

# interval est la pause entre deux images en millisecondes 


anim = animation.FuncAnimation(
    fig, animate, frames=temps_images, interval=1000 / fps, blit=True)

# Enregistrement en GIF (fonctionne nativement sans FFmpeg)
nom_fichier = f"1D_graphe_approche_r_{r}_fps_{fps}.gif"
anim.save(nom_fichier, writer="pillow", fps=fps)
print("Fichier sauvergardé")

plt.show()
    

