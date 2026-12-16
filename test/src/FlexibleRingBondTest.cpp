/*******************************************************************************
Bond-length distributions of a ring molecule grown with FlexibleBonds.

A bond joining a ring atom to a substituent (or to another ring) can be grown
from either end, by different growth components (DC*Cycle from the ring,
DC*Hedron from the side chain). All of them must sample its length; if one
places it at b0 instead, detailed balance is broken and the length collapses
onto b0.

The molecule is two linked six-membered rings, one with a methyl and one with
an ethyl group, without nonbonded or torsion energy, so every flexible bond has
the exact distribution p(l) ~ l^2 exp(-beta Kb (l - b0)^2). Intra-swap and
regrowth are run separately. Ring bonds must keep their length.
*******************************************************************************/

#include "EnsemblePreprocessor.h"

#if ENSEMBLE == NVT

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <gtest/gtest.h>
#include <string>
#include <unistd.h>
#include <utility>
#include <vector>

#include "Simulation.h"

namespace {

const int N_MOL = 64, N_ATOM = 15;
const double BOX = 80.0, B0 = 1.54, KB = 3000.0, TEMP = 300.0;

typedef std::vector<std::vector<int>> Terms;

// 0-5 and 6-11 rings (joined 0-6), 12 methyl on 3, 13-14 ethyl on 9
std::vector<std::pair<int, int>> Bonds() {
  std::vector<std::pair<int, int>> b;
  for (int r = 0; r < 12; r += 6)
    for (int k = 0; k < 6; ++k)
      b.push_back(std::make_pair(r + k, r + (k + 1) % 6));
  b.push_back(std::make_pair(0, 6));
  b.push_back(std::make_pair(3, 12));
  b.push_back(std::make_pair(9, 13));
  b.push_back(std::make_pair(13, 14));
  return b;
}

void WriteTerms(FILE *f, const char *tag, const Terms &terms, int perLine) {
  fprintf(f, "\n%8d !%s\n", (int)terms.size() * N_MOL, tag);
  int n = 0;
  for (int m = 0; m < N_MOL; ++m)
    for (const std::vector<int> &t : terms)
      for (int a : t) {
        fprintf(f, "%8d", m * N_ATOM + a + 1);
        if (++n % perLine == 0)
          fprintf(f, "\n");
      }
  fprintf(f, "\n");
}

void WriteInput(const char *moves) {
  // planar geometry, all bonds B0 and all angles 120 degrees
  double x[N_ATOM], y[N_ATOM];
  for (int k = 0; k < 6; ++k) {
    x[k] = B0 * cos(k * M_PI / 3.0);
    y[k] = B0 * sin(k * M_PI / 3.0);
    x[6 + k] = 3.0 * B0 - x[k];
    y[6 + k] = y[k];
  }
  x[12] = -2.0 * B0;
  x[13] = 5.0 * B0;
  x[14] = 5.5 * B0;
  y[12] = y[13] = 0.0;
  y[14] = B0 * sqrt(0.75);

  std::vector<std::vector<int>> nb(N_ATOM);
  Terms bonds, angles, dihs;
  for (const std::pair<int, int> &b : Bonds()) {
    nb[b.first].push_back(b.second);
    nb[b.second].push_back(b.first);
    bonds.push_back({b.first, b.second});
  }
  for (int j = 0; j < N_ATOM; ++j)
    for (size_t p = 0; p < nb[j].size(); ++p)
      for (size_t q = p + 1; q < nb[j].size(); ++q)
        angles.push_back({nb[j][p], j, nb[j][q]});
  for (const std::pair<int, int> &b : Bonds())
    for (int i : nb[b.first])
      for (int l : nb[b.second])
        if (i != b.second && l != b.first)
          dihs.push_back({i, b.first, b.second, l});

  FILE *f = fopen("ring.psf", "w");
  fprintf(f, "PSF\n\n       1 !NTITLE\n REMARKS ring test\n\n%8d !NATOM\n",
          N_MOL * N_ATOM);
  for (int m = 0; m < N_MOL; ++m)
    for (int a = 0; a < N_ATOM; ++a)
      fprintf(f, "%8d A    %-4d BIP  C%-3X CT   %10.6f    %10.4f           0\n",
              m * N_ATOM + a + 1, m + 1, a + 1, 0.0, 14.0266);
  WriteTerms(f, "NBOND: bonds", bonds, 8);
  WriteTerms(f, "NTHETA: angles", angles, 9);
  WriteTerms(f, "NPHI: dihedrals", dihs, 8);
  fprintf(f, "\n       0 !NIMPHI: impropers\n\n\n       0 !NDON: donors\n\n\n"
             "       0 !NACC: acceptors\n\n\n       0 !NNB\n\n");
  fclose(f);

  f = fopen("ring.pdb", "w");
  fprintf(f, "CRYST1%9.3f%9.3f%9.3f  90.00  90.00  90.00 P 1           1\n",
          BOX, BOX, BOX);
  for (int m = 0; m < N_MOL; ++m)
    for (int a = 0; a < N_ATOM; ++a)
      fprintf(f,
              "ATOM  %5d C%-3X BIP A%4d    %8.3f%8.3f%8.3f  0.00  0.00"
              "           C\n",
              m * N_ATOM + a + 1, a + 1, m + 1, 20.0 * (m % 4) + 5.0 + x[a],
              20.0 * (m / 4 % 4) + 5.0 + y[a], 20.0 * (m / 16) + 5.0);
  fprintf(f, "END\n");
  fclose(f);

  f = fopen("ring.inp", "w");
  fprintf(f,
          "* ring test\nBONDS\nCT CT %g %g\nANGLES\nCT CT CT 20000.0 120.0\n"
          "DIHEDRALS\nCT CT CT CT 0.0 2 180.0\nNONBONDED_MIE\n"
          "CT 0.0 3.5 12.0 0.0 3.5 12.0\nEND\n",
          KB, B0);
  fclose(f);

  f = fopen("in.conf", "w");
  fprintf(f,
          "Restart False\nCheckpoint False\nPRNG INTSEED\nRandom_Seed 7\n"
          "ParaTypeMie True\nParameters ring.inp\nCoordinates 0 ring.pdb\n"
          "Structure 0 ring.psf\nTemperature %g\nPotential VDW\nLRC False\n"
          "IPC False\nRcut 10.0\nRcutLow 0.0\nExclude 1-4\nEwald False\n"
          "ElectroStatic False\n1-4scaling 0.0\nPressureCalc False 1000\n"
          "RunSteps 500000\nEqSteps 1000\nAdjSteps 1000\n"
          "DisFreq 0.0\nRotFreq 0.0\n%s"
          "CellBasisVector1 0 %g 0 0\nCellBasisVector2 0 0 %g 0\n"
          "CellBasisVector3 0 0 0 %g\nCBMC_First 2\nCBMC_Nth 4\nCBMC_Ang 4\n"
          "CBMC_Dih 4\nFlexibleBonds True\nOutputName ring\n"
          "RestartFreq False 1000\nCheckpointFreq False 1000\n"
          "CoordinatesFreq True 1000\nDCDFreq False 1000\n"
          "ConsoleFreq True 100000\nBlockAverageFreq False 1000\n"
          "OutEnergy True True\nOutPressure False False\n"
          "OutMolNum False False\nOutDensity False False\n"
          "OutSurfaceTension False False\n",
          TEMP, moves, BOX, BOX, BOX);
  fclose(f);
}

// All frames of the trajectory, as x, y, z of each atom
std::vector<double> ReadTrajectory(const char *name) {
  std::vector<double> r;
  std::ifstream in(name);
  std::string line;
  while (std::getline(in, line))
    if (line.compare(0, 4, "ATOM") == 0)
      for (int k = 0; k < 3; ++k)
        r.push_back(std::atof(line.substr(30 + 8 * k, 8).c_str()));
  return r;
}

void CheckBondLengths(const char *moves) {
  char *origDir = getcwd(NULL, 0);
  char dir[] = "/tmp/gomc_flex_ring_XXXXXX";
  ASSERT_NE(mkdtemp(dir), (char *)NULL);
  ASSERT_EQ(chdir(dir), 0);
  WriteInput(moves);
  {
    Simulation sim("in.conf");
    sim.RunSimulation();
  }
  std::vector<double> r = ReadTrajectory("ring_BOX_0.pdb");
  EXPECT_EQ(chdir(origDir), 0);
  free(origDir);
  if (system((std::string("rm -rf ") + dir).c_str())) {
  }

  const size_t perFrame = 3 * N_MOL * N_ATOM;
  ASSERT_EQ(r.size() % perFrame, 0u);
  const size_t nFrame = r.size() / perFrame;
  ASSERT_GT(nFrame, 400u);
  const size_t first = nFrame / 20; // skip the initial, all-B0 frames

  // exact mean and variance
  double z = 0.0, m1 = 0.0, m2 = 0.0;
  for (double l = 0.0005; l < 5.0; l += 0.001) {
    double w = l * l * exp(-KB * (l - B0) * (l - B0) / TEMP);
    z += w;
    m1 += w * l;
    m2 += w * l * l;
  }
  m1 /= z;
  const double var = m2 / z - m1 * m1;

  const std::vector<std::pair<int, int>> bonds = Bonds();
  for (size_t b = 0; b < bonds.size(); ++b) {
    SCOPED_TRACE("bond " + std::to_string(bonds[b].first) + "-" +
                 std::to_string(bonds[b].second));
    // the molecules are independent: errors from the spread of their averages
    double s1 = 0.0, s2 = 0.0, v1 = 0.0, v2 = 0.0, maxDev = 0.0;
    for (int m = 0; m < N_MOL; ++m) {
      double mean = 0.0, sq = 0.0;
      for (size_t t = first; t < nFrame; ++t) {
        const double *p = &r[t * perFrame + 3 * m * N_ATOM];
        double d2 = 0.0;
        for (int k = 0; k < 3; ++k) {
          double d = p[3 * bonds[b].first + k] - p[3 * bonds[b].second + k];
          d -= BOX * std::round(d / BOX);
          d2 += d * d;
        }
        double l = sqrt(d2);
        mean += l;
        sq += (l - m1) * (l - m1);
        maxDev = std::max(maxDev, std::fabs(l - B0));
      }
      mean /= nFrame - first;
      sq /= nFrame - first;
      s1 += mean;
      s2 += mean * mean;
      v1 += sq;
      v2 += sq * sq;
    }
    s1 /= N_MOL;
    v1 /= N_MOL;
    if (b < 12) {
      // ring bonds are not sampled (tolerance: PDB rounding)
      EXPECT_LT(maxDev, 0.005);
      continue;
    }
    const double errMean = sqrt((s2 / N_MOL - s1 * s1) / (N_MOL - 1));
    const double errVar = sqrt((v2 / N_MOL - v1 * v1) / (N_MOL - 1));
    // a bond stuck at b0 has no spread: do not let the error bar hide it
    EXPECT_LT(errMean, 0.01);
    EXPECT_NEAR(s1, m1, 5.0 * errMean);
    EXPECT_NEAR(v1, var, 5.0 * errVar);
  }
}

TEST(FlexibleRingBondTest, IntraSwap) {
  CheckBondLengths("IntraSwapFreq 1.0\nRegrowthFreq 0.0\n");
}

TEST(FlexibleRingBondTest, Regrowth) {
  CheckBondLengths("IntraSwapFreq 0.0\nRegrowthFreq 1.0\n");
}

} // namespace

#endif /*ENSEMBLE == NVT*/
