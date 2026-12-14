# -*- coding: utf-8 -*-
"""
Created on Mon Nov 30 13:46:56 2026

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
#  Simulation FDTD  ATTENTION SANS AMORTISSEMENT 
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
    return temps, amp_max

# =============================================================================
# 3. Tracé avec plt.semilogy (r = 1.0 vs r = 1.008)
# =============================================================================
n_per = 1.1

plt.figure(figsize=(10, 5))

for i in range(9) :
    t, amp =  simuler_corde(r=1.0 + 0.001 * i, n_periodes=n_per)
    
    plt.semilogy(t / T1, amp, linewidth=2, label=f'r = {1.0 + 0.001*i}')


plt.axhline(h, color='gray', linestyle=':', label='Amplitude initiale h')

plt.title('Croissance exponentielle de l\'amplitude maximale', fontweight='bold')
plt.xlabel('Temps normalisé (t / T1)')
plt.ylabel('Amplitude max |y| (m) [échelle log]')
plt.grid(True, which='both', alpha=0.3)
plt.legend()

plt.tight_layout()
plt.show()