"""Propagation d’un soliton fondamental dans une fibre optique."""

import argparse
from pathlib import Path

import matplotlib
import numpy as np

from soliton_tipe.core import (
    Configuration_Simulation,
    Param_Fibre,
    Impulsion_sech,
    SSFM,
)
from soliton_tipe.figures import Graphiques, Tracer_spectre


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=Path("outputs"), help="Dossier des tracés"
    )
    parser.add_argument(
        "--full",
        action="store_true",
        help="Ajouter les spectres et les essais sur l’impulsion gaussienne",
    )
    args = parser.parse_args()
    matplotlib.use("Agg")

    # Paramètres d’échantillonnage de l’annexe
    N = 2**15
    dt = 0.1e-12
    Configuration_Simu = Configuration_Simulation(N, dt)
    Configuration_Simu.afficher_config()

    decalage_test = 0
    duree_test = 2**7 * Configuration_Simu.pas_temp  # durée de l'impulsion

    nombre_de_pas_z = 2**10
    gamma_test = 10e-3  # Non-linearite en 1/W/m
    beta2_test = -100e-27  # Dispersion en s^2/m. Attention bien negatif.
    attenuation_dB_par_m = 0.0  # Atténuation négligée

    longueur_caracteristique = np.pi / 2 * duree_test**2 / np.abs(beta2_test)
    longueur_fibre = 1.5 * longueur_caracteristique
    fibre_test = Param_Fibre(
        nombre_de_pas_z, longueur_fibre, gamma_test, beta2_test, attenuation_dB_par_m
    )

    ordre_soliton = 1
    amplitude_caracteristique = np.sqrt(np.abs(beta2_test) / gamma_test / duree_test**2)
    amplitude_test = amplitude_caracteristique * ordre_soliton
    impulsion_sech_echantillonnee = Impulsion_sech(
        Configuration_Simu.t, amplitude_test, duree_test, decalage_test, 0
    )
    champ_temporel_sech, champ_spectral_sech = SSFM(
        fibre_test, Configuration_Simu, impulsion_sech_echantillonnee
    )
    plage_affichage = 400
    seuil_dB = -30

    # Figures 18 à 21 du rapport
    Graphiques(
        champ_temporel_sech,
        fibre_test,
        Configuration_Simu,
        plage_affichage,
        seuil_dB,
        chirpPlotRange=(-30, 30),
        dossier=args.output,
    )
    print(f"Propagation du soliton sur {longueur_fibre / 1e3:.3f} km")

    if args.full:
        from soliton_tipe.gaussienne import simulation_gaussienne

        Tracer_spectre(
            champ_spectral_sech,
            fibre_test,
            Configuration_Simu,
            plage_affichage,
            seuil_dB,
            dossier=args.output,
        )
        del champ_temporel_sech, champ_spectral_sech
        simulation_gaussienne(Configuration_Simu, args.output / "gaussienne")
    print(f"Tracés enregistrés dans {args.output.resolve()}")


if __name__ == "__main__":
    main()
