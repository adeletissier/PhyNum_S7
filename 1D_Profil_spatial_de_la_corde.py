# -*- coding: utf-8 -*-
"""
Created on Sun Nov 29 22:29:58 2026

@author: adele
"""

import numpy as np
import matplotlib.pyplot as plt

# =============================================================================
#  Constantes
# =============================================================================
L = 1.0
f1 = 220.0
T1 = 1.0 / f1
c = 2.0 * L * f1
h = 0.01   # en m 
x0 = 0.3 * L

Nx = 120
x = np.linspace(0, L, Nx)
dx = L / (Nx - 1)

# =============================================================================
#  Simulation FDTD 
# =============================================================================
def simuler_corde(r, n_periodes):
    """
    

    Parameters
    ----------
    r : Nombre de Courant 
    
    n_periodes : Nombre de periodes durant lequel on réalise la simulation

    Returns
    -------
    y_present : Tableau comportant le profil spatial de la corde à la fin 
        de n_periodes.
    temps : le tableau des temps auquel on prend des mesures pour amp_max
        c'est-à-dire Nt fois, tous les dt. 
    amp_max : amplitude maximal du signal pour chaque temps t du tableau temps.

    """
    
    dt = r * dx / c
    Nt = int(n_periodes * T1 / dt)
    
    
    # Profil initial est un profil triangulaire de hauteur h et avec le pic en x0
    y_passe = np.zeros(Nx)     
    for i in range(Nx):              # car     y_passe[0] = y_passe[-1] = 0.0   
        if x[i] <= x0:
            y_passe[i] = (h / x0) * x[i]         # Montée
        else:
            y_passe[i] = (h / (L - x0)) * (L - x[i])  # Descente    
        
        
    y_present = np.zeros(Nx)
    y_present[1:-1] = y_passe[1:-1] + 0.5 * (r**2) * (
        y_passe[2:] - 2.0 * y_passe[1:-1] + y_passe[:-2])
        
        
    y_futur = np.zeros(Nx)
    
    amp_max = np.zeros(Nt)
    amp_max[0] = np.max(np.abs(y_passe))
    amp_max[1] = np.max(np.abs(y_present))
    
    for n in range(2, Nt):
        y_futur[1:-1] = (2.0 * y_present[1:-1] - y_passe[1:-1]
            + r**2 * (y_present[2:] - 2.0 * y_present[1:-1] + y_present[:-2]))
        
        y_passe[:] = y_present
        y_present[:] = y_futur
        
        amp_max[n] = np.max(np.abs(y_present))
        
        """# Sécurité anti-overflow pour éviter NaN avant la fin
        if amp_max[n] > 1e6:
            amp_max[n:] = np.nan
            break"""
            
    temps = np.arange(Nt) * dt
    return y_present, temps, amp_max

# =============================================================================
# Comparaison r = 1.0 (limite stable) et r > 1.0 (instable)
# =============================================================================
"""fig, axes = plt.subplots(3, 1, figsize=(10, 11))


periodes = [0.5, 0.8, 7] 

for n in range(3) : 
    #n est le numero du graphe qu'on construit
    n_per = periodes[n]

    for i in range(9) :
        y, t, amp =  simuler_stabilite(r=1.0 + 0.001 * i, n_periodes=n_per)
    
        axes[n].plot(x, y, linewidth = 1.2, label=f'r = {1.0 + 0.001*i}')
    
    
    axes[n].set_title(f'Profil spatial de la corde après {n_per} périodes')
    axes[n].set_xlabel(' x (m)')
    axes[n].set_ylabel(' y (m)')
    axes[n].grid()
    axes[n].legend()



plt.tight_layout()
plt.show()"""

# =============================================================================
# Comparaison r < 1.0 (stable) 
# =============================================================================
plt.figure(figsize=(10, 5))

n_per = 20

for i in range(1,11) :
    y, t, amp =  simuler_corde(r=0.01 * i, n_periodes=n_per)

    plt.plot(x, y*10**(-2), linewidth = 1.2, label=f'r = {0.01*i}')


plt.title(f'Profil spatial de la corde après {n_per} périodes')
plt.xlabel(' x (m)')
plt.ylabel(' y (m)')
plt.grid()
plt.legend()



plt.tight_layout()
plt.show()





