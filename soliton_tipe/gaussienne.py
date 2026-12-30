"""Exemples et tests de l’annexe sur l’impulsion gaussienne."""

import matplotlib.pyplot as plt
import numpy as np
from scipy.fftpack import fftfreq

from .core import (
    Chirp,
    Energie,
    Impulsion_depuis_Spectre,
    Impulsion_Gaussienne,
    Param_Fibre,
    Puissance,
    Spectre_depuis_Impulsion,
    Spectre_Gaussien,
    SSFM,
)
from .figures import Graphiques, Tracer_spectre, enregistrer


def simulation_gaussienne(Configuration_Simu, dossier):
    t = Configuration_Simu.t
    f_mal = fftfreq(len(t), d=t[1] - t[0])
    f = Configuration_Simu.f
    plt.figure()
    plt.plot(f_mal, label="Frequence mal ordonnee (f_bad)")
    plt.plot(f, label="Frequence centree (f)")
    plt.legend()
    plt.xlabel("Indice")
    plt.ylabel("Fréquence [Hz]")
    plt.title("Comparaison des vecteurs de frequence")
    plt.grid(True)
    enregistrer(dossier, "frequences")

    # Initialisation d'une impulsion gaussienne
    amplitude = 1  # Amplitude du champ [sqrt(W)]
    duree = 2**7 * Configuration_Simu.pas_temp  # [s]
    offset = 0  # decalage temporel [s]
    chirp = 1  # facteur de chirp
    ordre = 1  # ordre gaussien

    # Génération de l'impulsion avec chirp
    test_Impulsion_chirp = Impulsion_Gaussienne(
        Configuration_Simu.t, amplitude, duree, offset, chirp, ordre
    )

    # Calcul du chirp instantane
    chirp_inst = Chirp(Configuration_Simu.t, test_Impulsion_chirp)

    # Création du subplot puissance + chirp
    fig, axs = plt.subplots(2, 1, figsize=(8, 6), sharex=True)

    # Plot de la puissance
    axs[0].plot(
        Configuration_Simu.t * 1e12,
        Puissance(test_Impulsion_chirp) * 1e9,
        label="Puissance (en nW)",
    )
    axs[0].set_ylabel("Puissance [nW]")
    axs[0].set_title("Profil temporel de l'impulsion gaussienne avec chirp")
    axs[0].grid(True)
    axs[0].legend()

    # Plot du chirp
    axs[1].plot(
        Configuration_Simu.t * 1e12,
        chirp_inst / 1e9,
        color="orange",
        label="Chirp instantane",
    )
    axs[1].set_xlabel("Temps [ps]")
    axs[1].set_ylabel("Frequence instantanee [GHz]")
    axs[0].set_xlim([-493, 493])
    axs[1].grid(True)
    axs[1].legend()
    plt.tight_layout()
    enregistrer(dossier, "impulsion-chirp")

    # Calcul des spectres
    spectre_test = Spectre_depuis_Impulsion(Configuration_Simu.t, test_Impulsion_chirp)
    spectre_gaussien = Spectre_Gaussien(Configuration_Simu.f, amplitude, 1 / duree)

    # Tracé du spectre
    plt.figure()
    plt.title("Spectre de l'impulsion initiale")
    plt.plot(
        Configuration_Simu.f / 1e12,
        Puissance(spectre_test) * 1e12,
        label="Spectre de l'impulsion test",
    )
    plt.plot(
        Configuration_Simu.f / 1e12,
        Puissance(spectre_gaussien) * 1e12,
        label="Spectre gaussien genere",
    )
    plt.axis([-2 / duree / 1e12, 2 / duree / 1e12, 0, 1.1e-9])
    plt.xlabel("Frequence [THz]")
    plt.ylabel("Densite spectrale d'energie [J/THz]")
    plt.legend()
    plt.grid(True)
    enregistrer(dossier, "spectre-initial")

    # Definition des parametres physiques de la fibre
    longueur_fibre = 1e3  # Longueur de la fibre [m]
    nb_pas = 2**8  # Nombre de pas de propagation
    gamma = 10e-2  # Parametre de non-linearite [1/W/m]
    beta2 = 1000e3 * 1e-30  # Dispersion en s^2/m
    alpha_dB_par_m = 0.2e-3  # Attenuation en dB/m (Approx 0.2 dB/km à 1550 nm)

    fibre = Param_Fibre(nb_pas, longueur_fibre, gamma, beta2, alpha_dB_par_m)
    matrice_impulsions, matrice_spectres = SSFM(
        fibre, Configuration_Simu, test_Impulsion_chirp
    )
    testPulse0 = np.copy(matrice_impulsions[0, :])
    Graphiques(
        matrice_impulsions,
        fibre,
        Configuration_Simu,
        600,
        -30,
        chirpPlotRange=(-20, 20),
        dossier=dossier,
    )
    Tracer_spectre(
        matrice_spectres, fibre, Configuration_Simu, 200, -30, dossier=dossier
    )
    del matrice_impulsions, matrice_spectres

    # Fibre contenant uniquement des pertes
    fibre_perte = Param_Fibre(fibre.npas, fibre.longueur, 0, 0, fibre.alpha_dB_par_m)

    # Calcul theorique de l'effet des pertes : atténuation exponentielle de l'amplitude
    impulsion_finale_theorique = np.copy(testPulse0) * np.exp(
        -fibre.alpha_Np_par_m / 2 * fibre.longueur
    )

    # Simulation numerique de la propagation dans la fibre a pertes uniquement (méthode SSFM)
    matrice_impulsions, matrice_spectres = SSFM(
        fibre_perte, Configuration_Simu, test_Impulsion_chirp
    )

    impulsion_finale_SSFM = matrice_impulsions[-1, :]

    # Tracé comparatif des impulsions initiale, finale theorique et finale numérique
    plt.figure()
    plt.title("Impulsion initiale et finale, effet des pertes uniquement")
    plt.plot(
        Configuration_Simu.t * 1e12, Puissance(testPulse0), label="Impulsion initiale"
    )
    plt.plot(
        Configuration_Simu.t * 1e12,
        Puissance(impulsion_finale_theorique),
        label="Impulsion finale (theorie)",
    )
    plt.plot(
        Configuration_Simu.t * 1e12,
        Puissance(impulsion_finale_SSFM),
        label="Impulsion finale (SSFM)",
    )
    plt.axis([-duree * 5 * 1e12, duree * 5 * 1e12, 0, 1.05 * amplitude**2])
    plt.xlabel("Temps [ps]")
    plt.ylabel("Puissance [W]")
    plt.legend()
    plt.grid(True)
    enregistrer(dossier, "pertes")

    # Evaluation de l'erreur 1 : energie de la difference entre les deux signaux
    erreur_diff_energie = Energie(
        Configuration_Simu.t, impulsion_finale_SSFM - impulsion_finale_theorique
    ) / Energie(Configuration_Simu.t, impulsion_finale_theorique)
    print(f"Erreur relative (difference des signaux) : {erreur_diff_energie:.2e}")

    # Evaluation de l'erreur 2 : comparaison directe des energies totales
    erreur_diff_totale = (
        Energie(Configuration_Simu.t, impulsion_finale_SSFM)
        - Energie(Configuration_Simu.t, impulsion_finale_theorique)
    ) / Energie(Configuration_Simu.t, impulsion_finale_theorique)
    print(f"Erreur relative (difference d'energie totale) : {erreur_diff_totale:.2e}")

    del matrice_impulsions, matrice_spectres, impulsion_finale_SSFM

    # Definir une fibre contenant uniquement de la dispersion
    fibre_dispersion_seule = Param_Fibre(fibre.npas, fibre.longueur, 0, fibre.beta2, 0)

    # Calcul theorique de l'effet de la dispersion uniquement dans le domaine frequentiel
    facteur_dispersion = np.exp(
        1j
        * fibre_dispersion_seule.beta2
        / 2
        * (2 * np.pi * Configuration_Simu.f) ** 2
        * fibre_dispersion_seule.longueur
    )
    spectre_modifié = (
        Spectre_depuis_Impulsion(Configuration_Simu.t, test_Impulsion_chirp)
        * facteur_dispersion
    )
    impulsion_finale_theorique = Impulsion_depuis_Spectre(
        Configuration_Simu.f, spectre_modifié
    )

    # Calcul numerique de l'effet de la dispersion uniquement via la méthode SSFM
    matrice_impulsions_dispersion, _ = SSFM(
        fibre_dispersion_seule, Configuration_Simu, test_Impulsion_chirp
    )
    impulsion_finale_SSFM = matrice_impulsions_dispersion[-1, :]

    # Comparaison des resultats : impulsion initiale, finale theorique, finale SSFM
    plt.figure()
    plt.title("Impulsion initiale et finale – Dispersion uniquement")
    plt.plot(
        Configuration_Simu.t * 1e12, Puissance(testPulse0), label="Impulsion initiale"
    )
    plt.plot(
        Configuration_Simu.t * 1e12,
        Puissance(impulsion_finale_theorique),
        label="Impulsion finale (théorie)",
    )
    plt.plot(
        Configuration_Simu.t * 1e12,
        Puissance(impulsion_finale_SSFM),
        label="Impulsion finale (SSFM)",
    )
    plt.axis([-duree * 5 * 1e12, duree * 5 * 1e12, 0, 1.05 * amplitude**2])
    plt.xlabel("Temps [ps]")
    plt.ylabel("Puissance [W]")
    plt.legend()
    plt.grid(True)
    enregistrer(dossier, "dispersion")

    # Quantification de l'erreur : energie de la difference entre simulation et théorie
    erreur_dispersion_1 = Energie(
        Configuration_Simu.t, impulsion_finale_SSFM - impulsion_finale_theorique
    ) / Energie(Configuration_Simu.t, impulsion_finale_theorique)
    print(f"Erreur relative (différence des signaux) : {erreur_dispersion_1:.2e}")

    del matrice_impulsions_dispersion, _, impulsion_finale_SSFM

    # Fibre avec uniquement la non-linearite
    fibre_nonlineaire_seule = Param_Fibre(fibre.npas, fibre.longueur, fibre.gamma, 0, 0)

    # Solution exacte de l'effet Kerr seul a partir de l'entree initiale
    impulsion_initiale_nl = np.copy(test_Impulsion_chirp)
    impulsion_finale_theorique = impulsion_initiale_nl * np.exp(
        1j * fibre.gamma * Puissance(impulsion_initiale_nl) * fibre.longueur
    )

    # Calcul numerique de l'effet Kerr uniquement via la methode SSFM
    matrice_impulsions_nl, _ = SSFM(
        fibre_nonlineaire_seule, Configuration_Simu, impulsion_initiale_nl
    )
    impulsion_finale_SSFM = matrice_impulsions_nl[-1, :]
    # Comparaison des resultats : impulsion initiale, finale théorique, finale SSFM
    plt.figure()
    plt.title("Impulsion initiale et finale – Effet Kerr uniquement")
    plt.plot(
        Configuration_Simu.t * 1e12,
        Puissance(impulsion_initiale_nl),
        label="Impulsion initiale",
    )
    plt.plot(
        Configuration_Simu.t * 1e12,
        Puissance(impulsion_finale_theorique),
        label="Impulsion finale (théorie)",
    )
    plt.plot(
        Configuration_Simu.t * 1e12,
        Puissance(impulsion_finale_SSFM),
        label="Impulsion finale (SSFM)",
    )
    plt.axis([-duree * 5 * 1e12, duree * 5 * 1e12, 0, 1.05 * amplitude**2])
    plt.xlabel("Temps [ps]")
    plt.ylabel("Puissance [W]")
    plt.legend()
    plt.grid(True)
    enregistrer(dossier, "kerr")

    # Erreur sur le champ complexe : carre de son erreur relative L2
    erreur_nonlineaire_1 = Energie(
        Configuration_Simu.t, impulsion_finale_SSFM - impulsion_finale_theorique
    ) / Energie(Configuration_Simu.t, impulsion_finale_theorique)
    print(f"Erreur relative L2 au carre (champ complexe) : {erreur_nonlineaire_1:.2e}")
