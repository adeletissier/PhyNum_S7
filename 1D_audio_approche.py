# -*- coding: utf-8 -*-
"""
Created on Thu Nov 26 11:28:13 2026

@author: adele
"""

import numpy as np
from scipy.io import wavfile


# =============================================================================
# Constantes 
# =============================================================================

# Corde
L = 1.0      #Longueur de la corde (1 mètre)
f1 = 220.0       #fréquence de la note 220 Hz
T1 = 1 / f1
c = 2.0 * L * f1    #Célérité de l'onde c = 2 * L * f1 (440 m/s)
h = 0.01            #hauteur du pincement initial en m
x0 = 0.3 * L        # Emplacement du pincement

# Amortissement
gamma = 3       # Coefficient d'amortissement (dissipation du son dans l'air)

# Maillage spatial 
Nx = 200                
x = np.linspace(0, L, Nx)  # maillage
dx = L / (Nx - 1)         

r = 1.0              #nombre de Courant (stabilite optimale askip)

# Discrétisation temporelle (paramètre en lien avec la physique du problème 
dt = r * dx / c            # Pas de temps impose par la condition CFL (Courant–Friedrichs–Lewy)


# Paramètres audio et d'échantillonage 
fs = 44100          # Fréquence d'échantillonnage cd (44 100 Hz)
dt_enchantillonage = 1 / fs       # Pas ou temps entre deux échantillons audio (~0.0000226 s)
N_periodes = 6             # Nombre de vibrations complètes à afficher
Nt = int(N_periodes * T1 / dt_enchantillonage)
duree = Nt / fs         # Durée du fichier (en secondes)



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
#Conditions aux limites imposes y[0] = y[L] = 0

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
y[0] = y_passe.copy()
y[1] = y_present.copy()

for n in range(2, Nt):
    y_futur[1:-1] = c1 * (
        2 * y_present[1:-1]
        - c2 * y_passe[1:-1]
        + (r**2) * (y_present[2:] - 2 * y_present[1:-1] + y_present[:-2])
    )
    y_futur[0] = 0.0
    y_futur[-1] = 0.0

    y_passe[:] = y_present[:]
    y_present[:] = y_futur[:]

    y[n] = y_futur.copy()  # .copy() indispensable pour figer l'instant n




# =============================================================================
# Formation du signal audio 
# =============================================================================


# Emplacement du capteur placé à 80% de la corde
idx_micro = int(0.8 * (Nx - 1))

# Tableau avec les différentes valeurs de y(x,t) - 1D ici 
signal_audio = np.zeros(Nt)


for i in range(Nt) :
    
    signal_audio[i] = y[i][idx_micro]   # On ne demande que la valeur en le point où il y a le capteur


# On normalise le signal pour pas qu'il y est saturation (on ramène les valeurs entre -1 et 1)
maxi = np.max(np.abs(signal_audio))
if maxi > 0:
    signal_normalise = signal_audio / maxi
    
else:
    signal_normalise = signal_audio

# Conversion au format entier 16-bits (askip ce qu'il faut pour le format WAV)
donnees = np.int16(signal_normalise * 32767 * 0.95)

# Cette ligne adapte l'onde mathématique flottante [-1, 1] en un signal entier [-31128, 31128] 
# parfait pour être gravé ou lu dans un fichier .wav sans saturation




nom_fichier = "son_corde_pincee_ammortie_approchee_v1.wav"
wavfile.write(nom_fichier, fs, donnees)



print(f"Fichier audio : {nom_fichier}")
print(f"Corde : {L}m | Note : {f1}Hz | Fréquence d'échantillonnage : {fs} Hz")