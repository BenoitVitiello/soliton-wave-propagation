"""Tracés de l’annexe du TIPE, exportés en PNG."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib import cm
import numpy as np

from .core import Chirp, Puissance


def enregistrer(dossier, nom):
    dossier = Path(dossier)
    dossier.mkdir(parents=True, exist_ok=True)
    plt.savefig(dossier / f"{nom}.png", dpi=200, bbox_inches="tight")
    plt.close()


def fenetre(sim, nrange):
    milieu = sim.nb_de_points // 2
    return slice(milieu - nrange, milieu + nrange)


# Fonction pour tracer l'impulsion initiale et finale
def Impulsion_initiale_finale(matrice, fibre, sim, nrange, **kwargs):
    t = sim.t[fenetre(sim, nrange)] * 1e12
    plt.figure()
    plt.title("Impulsion initiale et finale")
    plt.plot(t, Puissance(matrice[0, fenetre(sim, nrange)]), label="Impulsion initiale")
    plt.plot(t, Puissance(matrice[-1, fenetre(sim, nrange)]), label="Impulsion finale")
    plt.xlabel("Temps [ps]")
    plt.ylabel("Puissance [W]")
    plt.legend()
    enregistrer(kwargs.get("dossier", "outputs"), "impulsion")


# Fonction pour afficher l'evolution de l'impulsion en 2D (dB)
def Evolution_impulsion_2d(matrice, fibre, sim, nrange, seuil_dB, **kwargs):
    fig, ax = plt.subplots()
    ax.set_title("Évolution de l'impulsion (échelle logarithmique)")
    t = sim.t[fenetre(sim, nrange)] * 1e12
    z = fibre.positions_z
    T, Z = np.meshgrid(t, z)
    P = Puissance(matrice[:, fenetre(sim, nrange)])
    P /= np.max(P)
    P[P < 1e-100] = 1e-100
    P = 10 * np.log10(P)
    P[P < seuil_dB] = seuil_dB
    surf = ax.contourf(T, Z, P, levels=40)
    ax.set_xlabel("Temps [ps]")
    ax.set_ylabel("Distance [m]")
    fig.colorbar(surf, ax=ax)
    enregistrer(kwargs.get("dossier", "outputs"), "evolution-2d")


# Fonction pour afficher l'evolution de l'impulsion en 3D (dB)
def Evolution_impulsion_3d(matrice, fibre, sim, nrange, seuil_dB, **kwargs):
    fig, ax = plt.subplots(figsize=(10, 7), subplot_kw={"projection": "3d"})
    plt.title("Évolution de l'impulsion (en dB, 3D)")
    t = sim.t[fenetre(sim, nrange)] * 1e12
    z = fibre.positions_z
    T_surf, Z_surf = np.meshgrid(t, z)
    P = Puissance(matrice[:, fenetre(sim, nrange)])
    P /= np.max(P)
    P[P < 1e-100] = 1e-100
    P = 10 * np.log10(P)
    P[P < seuil_dB] = seuil_dB
    surf = ax.plot_surface(
        T_surf, Z_surf, P, cmap=cm.viridis, linewidth=0, antialiased=False
    )
    ax.set_xlabel("Temps [ps]")
    ax.set_ylabel("Distance [m]")
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    enregistrer(kwargs.get("dossier", "outputs"), "evolution-3d")


# Fonction pour afficher le chirp de l'impulsion en 2D
def Chirp_2d(matrice, fibre, sim, nrange, **kwargs):
    fig, ax = plt.subplots()
    ax.set_title("Évolution du chirp de l'impulsion")
    t = sim.t[fenetre(sim, nrange)] * 1e12
    z = fibre.positions_z
    T, Z = np.meshgrid(t, z)
    Cmatrix = np.ones((len(z), len(t)))

    for i in range(fibre.ntraces):
        Cmatrix[i, :] = Chirp(t / 1e12, matrice[i, fenetre(sim, nrange)]) / 1e9

    for cle, valeur in kwargs.items():
        if cle.lower() == "chirpplotrange" and isinstance(valeur, tuple):
            Cmatrix[Cmatrix < valeur[0]] = valeur[0]
            Cmatrix[Cmatrix > valeur[1]] = valeur[1]

    surf = ax.contourf(T, Z, Cmatrix, levels=40, cmap="RdBu")
    ax.set_xlabel("Temps [ps]")
    ax.set_ylabel("Distance [m]")
    fig.colorbar(surf, ax=ax).set_label("Chirp [GHz]")
    enregistrer(kwargs.get("dossier", "outputs"), "chirp")


# Fonction principale pour tout afficher sur les impulsions
def Graphiques(matrice, fibre, sim, nrange, seuil_dB, **kwargs):

    Impulsion_initiale_finale(matrice, fibre, sim, nrange, **kwargs)
    Chirp_2d(matrice, fibre, sim, nrange, **kwargs)
    Evolution_impulsion_2d(matrice, fibre, sim, nrange, seuil_dB, **kwargs)
    Evolution_impulsion_3d(matrice, fibre, sim, nrange, seuil_dB, **kwargs)


# Fonction pour tracer le spectre initial et final
def tracerSpectreInitialEtFinal(matrice, fibre, sim, nrange, **kwargs):
    f = sim.f[fenetre(sim, nrange)] / 1e9
    plt.figure()
    plt.title("Spectre initial et final")
    plt.plot(
        f, Puissance(matrice[0, fenetre(sim, nrange)]) * 1e9, label="Spectre initial"
    )
    plt.plot(
        f, Puissance(matrice[-1, fenetre(sim, nrange)]) * 1e9, label="Spectre final"
    )
    plt.xlabel("Fréquence [GHz]")
    plt.ylabel("Densité spectrale d’énergie [J/GHz]")
    plt.legend()
    enregistrer(kwargs.get("dossier", "outputs"), "spectre")


# Fonction pour afficher l'evolution du spectre (2D)
def tracerEvolutionSpectre2D(matrice, fibre, sim, nrange, seuil_dB, **kwargs):
    fig, ax = plt.subplots()
    ax.set_title("Évolution du spectre (en dB)")
    f = sim.f[fenetre(sim, nrange)] / 1e9
    z = fibre.positions_z
    F, Z = np.meshgrid(f, z)
    P = Puissance(matrice[:, fenetre(sim, nrange)])
    P /= np.max(P)
    P[P < 1e-100] = 1e-100
    P = 10 * np.log10(P)
    P[P < seuil_dB] = seuil_dB
    surf = ax.contourf(F, Z, P, levels=40)
    ax.set_xlabel("Fréquence [GHz]")
    ax.set_ylabel("Distance [m]")
    fig.colorbar(surf, ax=ax)
    enregistrer(kwargs.get("dossier", "outputs"), "spectre-2d")


# Fonction pour afficher l'evolution du spectre (3D)
def tracerEvolutionSpectre3D(matrice, fibre, sim, nrange, seuil_dB, **kwargs):
    fig, ax = plt.subplots(figsize=(10, 7), subplot_kw={"projection": "3d"})
    plt.title("Évolution du spectre (en dB, 3D)")
    f = sim.f[fenetre(sim, nrange)] / 1e9
    z = fibre.positions_z
    F_surf, Z_surf = np.meshgrid(f, z)
    P = Puissance(matrice[:, fenetre(sim, nrange)])
    P /= np.max(P)
    P[P < 1e-100] = 1e-100
    P = 10 * np.log10(P)
    P[P < seuil_dB] = seuil_dB
    surf = ax.plot_surface(
        F_surf, Z_surf, P, cmap=cm.viridis, linewidth=0, antialiased=False
    )
    ax.set_xlabel("Fréquence [GHz]")
    ax.set_ylabel("Distance [m]")
    fig.colorbar(surf, ax=ax, shrink=0.5, aspect=5)
    enregistrer(kwargs.get("dossier", "outputs"), "spectre-3d")


# Fonction principale pour tout afficher sur les spectres
def Tracer_spectre(matrice, fibre, sim, nrange, seuil_dB, **kwargs):

    tracerSpectreInitialEtFinal(matrice, fibre, sim, nrange, **kwargs)
    tracerEvolutionSpectre2D(matrice, fibre, sim, nrange, seuil_dB, **kwargs)
    tracerEvolutionSpectre3D(matrice, fibre, sim, nrange, seuil_dB, **kwargs)
