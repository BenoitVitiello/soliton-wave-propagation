"""Paramètres de la fibre, impulsions et méthode de Fourier à pas fractionné."""

import numpy as np
from scipy.fftpack import fft, ifft, fftshift, ifftshift, fftfreq


def Freq_temporelle(time):
    return fftshift(fftfreq(len(time), d=time[1] - time[0]))


def Phase(pulse):
    phi = np.unwrap(np.angle(pulse))  # Récupère la phase continue du signal
    phi = (
        phi - phi[int(len(phi) / 2)]
    )  # Centre la phase autour de 0 au milieu du signal
    return phi


def Chirp(time, pulse):
    phi = Phase(pulse)  # Calcul de la phase continue centrée
    dphi = np.diff(phi, prepend=phi[0] - (phi[1] - phi[0]))
    # Derivee de la phase par differences finies
    dt = np.diff(time, prepend=time[0] - (time[1] - time[0]))
    # Derivee du temps par differences finies
    return -1.0 / (2 * np.pi) * dphi / dt
    # Chirp = - 1/(2pi) * d(phi)/dt Frequence instantanee = derivee de phase / temps


class Configuration_Simulation:
    def __init__(self, N, dt):
        self.nb_de_points = N
        # Nbre total de points échantillonnes dans le domaine temporel
        self.pas_temp = dt
        # Pas d’echantillonnage temporel (dt)
        t = np.arange(N) * dt
        self.t = t - np.mean(t)
        self.tmin = self.t[0]
        # Temps minimal (negatif)
        self.tmax = self.t[-1]  # Temps maximal (positif)
        self.f = Freq_temporelle(self.t)
        # Calcule l’axe frequentiel associe au vecteur temporel centre
        self.fmin = self.f[0]  # Frequence minimale
        self.fmax = self.f[-1]  # Frequence maximale
        self.pas_freq = (
            self.f[1] - self.f[0]
        )  # Pas d’echantillonnage frequentiel (delta f) NB : constant si dt est constant

    def afficher_config(self):
        print("Parametres de la configuration :")
        print(f"Nombre de points = {self.nb_de_points}")
        print(f"Temps de depart, tmin = {self.tmin * 1e12}ps")
        print(f"Temps d'arret, tmax = {self.tmax * 1e12}ps")
        print(f"Resolution temporelle, dt = {self.pas_temp * 1e12}ps")
        print("\n")
        print(f"Frequence de depart = {self.fmin / 1e12}THz")
        print(f"Frequence d'arret = {self.fmax / 1e12}THz")
        print(f"Resolution frequentielle = {self.pas_freq / 1e6}MHz")


def Puissance(amplitude):
    return np.abs(amplitude) ** 2


def Energie(time_or_frequency, amplitude):
    # Integrale de la puissance par methode des trapezes
    return np.trapezoid(Puissance(amplitude), time_or_frequency)


def Impulsion_Gaussienne(t, amplitude, duree, offset, chirp, ordre):
    assert 1 <= ordre
    return (
        amplitude
        * np.exp(
            -(1 + 1j * chirp) / 2 * ((t - offset) / (duree)) ** (2 * np.floor(ordre))
        )
        * (1 + 0j)
    )


def Impulsion_sech(temps, amplitude, duree, decalage, chirp):
    return (
        amplitude
        / np.cosh((temps - decalage) / duree)
        * np.exp(-(1j * chirp) / 2 * ((temps - decalage) / duree) ** 2)
        * (1 + 0j)
    )


# Renvoie le spectre complexe d'une impulsion temporelle
def Spectre_depuis_Impulsion(temps, amplitude_impulsion):
    energie_impulsion = Energie(temps, amplitude_impulsion)
    # Energie dans le domaine temporel
    frequence = Freq_temporelle(temps)
    # Calcule l'axe fréquentiel centré correspondant
    dt = temps[1] - temps[0]  # Pas temporel
    # Applique la FFT centree et normalise par le pas temporel (conservation de l'énergie)
    amplitude_spectre = fftshift(fft(amplitude_impulsion)) * dt
    energie_spectre = Energie(frequence, amplitude_spectre)
    # Calcule l'energie dans le domaine de Fourier
    # Verifie la conservation de l'énergie
    erreur = np.abs((energie_impulsion / energie_spectre - 1))
    if erreur > 1e-3:
        print(f"Erreur énergétique dans Spectre_depuis_Impulsion : {erreur:.2e}")
    return amplitude_spectre


# Renvoie l'axe temporel associe à un axe frequentiel donné
def Temps_depuis_Frequences(frequence):
    # fftfreq donne l'axe temporel associe a un axe de frequence, fftshift centre l'axe autour de 0
    return fftshift(fftfreq(len(frequence), d=frequence[1] - frequence[0]))


# Reconstruit une impulsion temporelle a partir de son spectre complexe
def Impulsion_depuis_Spectre(frequence, amplitude_spectre):
    energie_spectre = Energie(frequence, amplitude_spectre)
    # Calcule l'energie dans le domaine fréquentiel
    temps = Temps_depuis_Frequences(frequence)
    # Calcule l'axe temporel associe (centre)
    dt = temps[1] - temps[0]
    # Pas temporel utilisé pour la normalisation

    # Applique la transformee de Fourier inverse (ifft) en réordonnant le spectre via ifftshift, puis renormalise l'impulsion
    impulsion = ifft(ifftshift(amplitude_spectre)) / dt
    energie_impulsion = Energie(temps, impulsion)
    # Energie (domaine temporel)

    # Conservation de l'énergie
    erreur = np.abs((energie_impulsion / energie_spectre - 1))
    if erreur > 1e-3:
        print(f"Erreur energetique dans Impulsion_depuis_Spectre : {erreur:.2e}")
    return impulsion


# Genere un spectre gaussien a partir d'une impulsion gaussienne temporelle
def Spectre_Gaussien(frequence, amplitude, largeur_spectrale):
    temps = Temps_depuis_Frequences(frequence)
    # Recupere l'axe temporel associe a l'axe frequentiel
    largeur_temporelle = 1 / largeur_spectrale
    impulsion_gaussienne = Impulsion_Gaussienne(
        temps, amplitude, largeur_temporelle, 0, 0, 1
    )
    return Spectre_depuis_Impulsion(temps, impulsion_gaussienne)


# Classe contenant les parametres de la fibre optique
class Param_Fibre:
    def __init__(self, npas, longueur, gamma, beta2, alpha_dB_par_m):
        self.npas = npas
        # Nombre de pas
        self.ntraces = self.npas + 1
        # Nbre total d'etats calcules (incluant l'entree)
        self.longueur = longueur
        # Longueur totale de la fibre [m]
        self.dz = longueur / npas
        # Pas elementaire [m]
        self.positions_z = np.linspace(
            0, longueur, self.ntraces
        )  # Positions le long de la fibre [m]
        self.gamma = gamma
        # Coefficient de non-linearite [1/W/m]
        self.beta2 = beta2
        # Coefficient de dispersion [s²/m]
        self.alpha_dB_par_m = alpha_dB_par_m
        # Attenuation en dB/m
        self.alpha_Np_par_m = alpha_dB_par_m * np.log(10) / 10
        # Conversion en Np/m (plus pratique pour les calculs)


# Methode Split-Step Fourier
def SSFM(fibre, sim, impulsion):
    impulsion = np.array(impulsion, dtype=complex, copy=True)
    # Initialisation des matrices : chaque ligne stocke l'impulsion a un pas de propagation z donne.
    matrice_impulsions = np.zeros((fibre.npas + 1, sim.nb_de_points), dtype=complex)
    matrice_spectres = np.copy(matrice_impulsions)
    # Matrice parallele pour stocker les spectres correspondants

    # Etat initial de l’impulsion (z = 0)
    matrice_impulsions[0, :] = impulsion
    matrice_spectres[0, :] = Spectre_depuis_Impulsion(sim.t, impulsion)

    # Terme lineaire : effet de dispersion + pertes lineaires dans le domaine fréquentiel
    effet_dispersion_et_perte = np.exp(
        (1j * fibre.beta2 / 2 * (2 * np.pi * sim.f) ** 2 - fibre.alpha_Np_par_m / 2)
        * fibre.dz
    )

    # Terme non lineaire : effet Kerr dans le domaine temporel (phase dependante de la puissance)
    effet_nonlineaire = 1j * fibre.gamma * fibre.dz

    # Propagation le long de la fibre
    for n in range(fibre.npas):
        # Application de l'effet non lineaire : phase instantanee proportionnelle a la puissance
        impulsion *= np.exp(effet_nonlineaire * Puissance(impulsion))
        # Passage au domaine frequentiel pour appliquer l’effet de dispersion + pertes
        spectre = Spectre_depuis_Impulsion(sim.t, impulsion) * effet_dispersion_et_perte
        # Retour dans le domaine temporel
        impulsion = Impulsion_depuis_Spectre(sim.f, spectre)
        # Stockage des resultats
        matrice_impulsions[n + 1, :] = impulsion
        matrice_spectres[n + 1, :] = spectre
    return matrice_impulsions, matrice_spectres
