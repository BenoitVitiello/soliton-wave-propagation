"""Vérifications du simulateur de l'annexe en unités normalisées."""

import unittest

import numpy as np

from soliton_tipe.core import (
    Chirp,
    Configuration_Simulation,
    Energie,
    Impulsion_depuis_Spectre,
    Impulsion_Gaussienne,
    Impulsion_sech,
    Param_Fibre,
    Puissance,
    Spectre_depuis_Impulsion,
    SSFM,
)


class TestAnnexe(unittest.TestCase):
    def setUp(self):
        self.sim = Configuration_Simulation(512, 1 / 16)
        self.t = self.sim.t
        self.entree = Impulsion_Gaussienne(self.t, 1, 1, 0, 0, 1)

    def test_grille_centree(self):
        np.testing.assert_allclose(self.t, -self.t[::-1])
        np.testing.assert_allclose(np.diff(self.t), 1 / 16)
        np.testing.assert_allclose(np.diff(self.sim.f), 1 / 32)

    def test_fourier_et_energie_de_la_gaussienne(self):
        spectre = Spectre_depuis_Impulsion(self.t, self.entree)
        retour = Impulsion_depuis_Spectre(self.sim.f, spectre)
        np.testing.assert_allclose(retour, self.entree, atol=1e-12)
        self.assertAlmostEqual(Energie(self.t, self.entree), np.sqrt(np.pi), places=11)
        self.assertAlmostEqual(Energie(self.sim.f, spectre), np.sqrt(np.pi), places=11)

    def test_signe_du_chirp(self):
        signal = np.exp(-2j * np.pi * 0.25 * self.t)
        np.testing.assert_allclose(Chirp(self.t, signal)[1:-1], 0.25, atol=1e-12)

    def test_pertes_seules(self):
        fibre = Param_Fibre(8, 2, 0, 0, 1.5)
        champs, _ = SSFM(fibre, self.sim, self.entree)
        # Sur 2 m, les pertes de 1,5 dB/m réduisent la puissance de 3 dB.
        attendu = Puissance(self.entree) * 10 ** (-3 / 10)
        np.testing.assert_allclose(Puissance(champs[-1]), attendu, atol=1e-12)

    def test_dispersion_seule(self):
        fibre = Param_Fibre(8, 1, 0, 1, 0)
        champs, _ = SSFM(fibre, self.sim, self.entree)
        attendu = np.exp(-self.t**2 / 2) / np.sqrt(2)
        np.testing.assert_allclose(Puissance(champs[-1]), attendu, atol=1e-12)

    def test_effet_kerr_et_entree_inchangee(self):
        fibre = Param_Fibre(8, 2, 0.5, 0, 0)
        initial = self.entree.copy()
        champs, _ = SSFM(fibre, self.sim, self.entree)
        np.testing.assert_array_equal(self.entree, initial)
        attendu = initial * np.exp(1j * Puissance(initial))
        np.testing.assert_allclose(champs[-1], attendu, atol=1e-12)

    def test_forme_du_soliton_fondamental(self):
        entree = Impulsion_sech(self.t, 1, 1, 0, 0)
        fibre = Param_Fibre(256, 3 * np.pi / 4, 1, -1, 0)
        champs, _ = SSFM(fibre, self.sim, entree)
        profil = 1 / np.cosh(self.t) ** 2
        ecarts = np.linalg.norm(Puissance(champs) - profil, axis=1)
        self.assertLess(ecarts.max() / np.linalg.norm(profil), 0.003)


if __name__ == "__main__":
    unittest.main()
